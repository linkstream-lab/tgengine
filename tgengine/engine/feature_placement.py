"""CUDA memory and host-transfer policy for indexed CLI training."""

import inspect

import torch


def training_reserve(model, model_cfg, config, width, override):
    if override is not None:
        return int(override * 2**30)
    device = torch.device(config.device)
    if device.type != "cuda":
        return 0
    spec = model.gather_spec.neighbors
    slots = config.batch_size * len(spec.for_nodes) * spec.k * (1 + spec.k2)
    parameters = inspect.signature(type(model)).bind_partial(**model_cfg)
    parameters.apply_defaults()
    options = parameters.arguments
    hidden = options.get("d_model", width)
    layers = next(
        (
            options[key]
            for key in ("n_layers", "num_layers", "n_gru_layers")
            if key in options
        ),
        1,
    )
    # Budget decoded feature copies, per-layer saved activations, gradients and Adam moments.
    workspace = slots * (12 * width + 96 * hidden * layers)
    optimizer = sum(
        p.numel() * p.element_size() * 3 for p in model.parameters() if p.requires_grad
    )
    return max(
        torch.cuda.get_device_properties(device).total_memory // 4,
        512 * 2**20 + workspace + optimizer,
    )


def auto_host_transfer(graph, batches, spec, pool):
    from tgengine.core import kernels

    row_bytes = graph.table[3].size(1) * graph.table[3].element_size()
    if (
        not kernels.HAS_TRITON
        or pool is None
        or not len(batches)
        or not spec.include_edge_feat
        or spec.k2
        or not 0 < spec.k <= 1024
    ):
        return "dense"
    if len(spec.for_nodes) * batches.size * spec.k * row_bytes < 2**20:
        return "dense"
    src, dst, times, _ = graph.table
    rng = torch.Generator(device=graph.device).manual_seed(0)
    slots = distinct = 0
    probes = sorted({len(batches) * i // 10 for i in (1, 5, 9)})
    for idx in probes:
        start = batches.start + idx * batches.size
        stop = min(start + batches.size, batches.end)
        endpoints = {"src": src[start:stop], "dst": dst[start:stop]}
        if "neg" in spec.for_nodes:
            endpoints["neg"] = pool[
                torch.randint(
                    len(pool), (stop - start,), generator=rng, device=graph.device
                )
            ]
        queries = torch.cat([endpoints[name] for name in spec.for_nodes])
        rows, _, mask = kernels.indexed_recent(
            graph._offsets,
            graph.rows,
            times,
            graph.counts,
            queries,
            times[start:stop].repeat(len(spec.for_nodes)),
            spec.k,
        )
        slots += rows.numel()
        distinct += rows[mask].unique().numel()
    saved = slots - distinct
    if saved >= 0.25 * slots and saved * row_bytes >= len(probes) * 2**20:
        return "unique"
    return "dense"

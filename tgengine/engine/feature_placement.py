"""CUDA memory and host-transfer policy for indexed CLI training."""

import inspect

import torch

from .prefetch_schedule import BinarySchedule


class HostCacheTrial:
    def __init__(self, budget, reserve):
        self.budget = budget
        self.reserve = reserve
        self.decisions = []
        self.region = None
        self.schedule = None

    def begin(self, graph, region):
        if region != self.region:
            if not graph.host_feature_cache_bytes:
                graph.configure_host_feature_cache(self.budget, training_reserve_bytes=self.reserve)
            self.region = region
            self.schedule = BinarySchedule() if graph.host_feature_cache_bytes else None
        if self.schedule is not None:
            graph._host_cache_enabled = self.schedule.candidate
        return self.schedule

    def finish(self, graph):
        trial = self.schedule
        if not trial.selected:
            graph.configure_host_feature_cache(0)
        graph._host_cache_enabled = trial.selected
        decision = {
            "region": self.region, "cache_mib": graph.host_feature_cache_bytes / 2**20,
            "uncached_seconds_per_batch": trial.baseline_rate,
            "cached_seconds_per_batch": trial.candidate_rate,
        }
        self.decisions.append(decision)
        self.schedule = None
        return decision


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


def topology_fits_cuda(layout, dataset, device, reserve, feature_device):
    table, *topology = layout
    required = sum(value.nbytes for value in (*table[:3], *topology, dataset.node_feat) if value is not None)
    if feature_device == "device":
        required += table[3].nbytes
    free, _ = torch.cuda.mem_get_info(device)
    return required + reserve <= free


def _query_batch(graph, batches, spec, pool, rng, idx):
    src, dst, times, _ = graph.table
    start = batches.start + batches.indices[idx] * batches.size
    stop = min(start + batches.size, batches.end)
    endpoints = {"src": src[start:stop], "dst": dst[start:stop]}
    if "neg" in spec.for_nodes:
        endpoints["neg"] = pool[torch.randint(len(pool), (stop - start,), generator=rng, device=graph.device)]
    return torch.cat([endpoints[name] for name in spec.for_nodes]), times[start:stop].repeat(len(spec.for_nodes))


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
    rng = torch.Generator(device=graph.device).manual_seed(0)
    slots = distinct = 0
    probes = sorted({len(batches) * i // 10 for i in (1, 5, 9)})
    for idx in probes:
        queries, times = _query_batch(graph, batches, spec, pool, rng, idx)
        rows, _, mask = kernels.indexed_recent(
            graph._offsets, graph.rows, graph.table[2], graph.counts, queries, times, spec.k,
        )
        slots += rows.numel()
        distinct += rows[mask].unique().numel()
    saved = slots - distinct
    if saved >= 0.25 * slots and saved * row_bytes >= len(probes) * 2**20:
        return "unique"
    return "dense"


def configure_feature_cache(graph, batches, spec, pool, requested_mib, reserve):
    if requested_mib != "auto":
        graph.configure_host_feature_cache(int(requested_mib * 2**20), training_reserve_bytes=reserve)
        return
    if (graph.host_feature_transfer != "unique" or not spec.include_edge_feat or spec.k2
            or pool is None or len(batches) < 96 or graph.table[3].requires_grad):
        return
    free, _ = torch.cuda.mem_get_info(graph.device)
    budget = min(1024 * 2**20, graph.table[3].nbytes // 4, free - reserve)
    if budget >= 2**20:
        return HostCacheTrial(int(budget), reserve)

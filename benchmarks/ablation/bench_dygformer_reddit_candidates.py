"""Compare the two variants in dygformer-reddit-candidates.patch on a Reddit training window."""

import argparse
import gc
import json
import math
from copy import deepcopy
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn

from tgengine.engine import Engine
from tgengine.models.dygformer import DyGFormer
from tgengine.nn import TransformerBlock
from tgengine.run import train_from_yaml
from tgengine.utils import seed_everything


ORDERS = (
    ("base", "attn", "node", "both"),
    ("both", "node", "attn", "base"),
    ("node", "base", "both", "attn"),
    ("attn", "both", "base", "node"),
)


def select(model, mode):
    model._bench_zero = mode in ("node", "both")
    for layer in model.layers:
        layer._bench_sdpa = mode in ("attn", "both")


def verify_gradients(engine, raw):
    raw.neg = engine.neg_strategy.sample(raw.src, raw.dst, raw.time, engine.graph, raw.edge_indices)
    batch = engine.pipeline.prepare(raw)
    dropout = {m: m.p for m in engine.model.modules() if isinstance(m, nn.Dropout)}
    attention = {layer.attn: layer.attn.dropout for layer in engine.model.layers}
    reference = None
    try:
        for m in dropout:
            m.p = 0.
        for m in attention:
            m.dropout = 0.
        for mode in ("base", "node", "attn", "both"):
            select(engine.model, mode)
            engine.model.zero_grad(set_to_none=True)
            out = engine.model(batch)
            out.loss.backward()
            values = {k: p.grad.detach().clone() for k, p in engine.model.named_parameters() if p.requires_grad}
            values.update(loss=out.loss.detach(), pos=out.pos_score.detach(), neg=out.neg_score.detach())
            if reference is None:
                reference = values
            for k, value in values.items():
                torch.testing.assert_close(value, reference[k], rtol=2e-4, atol=3e-6)
            print("PARITY", mode, max((v - reference[k]).abs().max().item() for k, v in values.items()))
    finally:
        for m, p in dropout.items():
            m.p = p
        for m, p in attention.items():
            m.dropout = p


def measure(engine):
    if not engine._replay_batches or engine._amp_dtype is not None or engine.model.node_feat.any().item():
        raise ValueError("Requires FP32 replay and an all-zero static node table")
    batches = engine.train_batches
    first = len(batches) // 2
    initial = deepcopy(engine.model.state_dict())
    seed_everything(42)
    verify_gradients(engine, batches[first])
    for rep, order in enumerate(ORDERS):
        for mode in order:
            seed_everything(42)
            engine.model.load_state_dict(initial)
            engine.optimizer.state.clear()
            engine.model.zero_grad(set_to_none=True)
            select(engine.model, mode)
            gc.collect()
            torch.cuda.empty_cache()
            engine.train_batches = batches[first:first + 12]
            warm = engine._train_epoch()
            engine.train_batches = batches[first + 12:first + 108]
            torch.cuda.synchronize()
            start = perf_counter()
            loss = engine._train_epoch()
            torch.cuda.synchronize()
            elapsed_ms = (perf_counter() - start) * 1000 / 96
            steps = engine.optimizer.state[engine.model.proj_node.weight]["step"].item()
            assert steps == 108 and math.isfinite(warm) and math.isfinite(loss)
            seed_everything(42)
            ap = engine._evaluate(engine.val_batches[:8])["ap"]
            print("RESULT", json.dumps(dict(mode=mode, rep=rep, ms=elapsed_ms, loss=loss, ap=ap, steps=steps)))
    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    if ("_bench_zero" not in DyGFormer._endpoint.__code__.co_consts
            or "_bench_sdpa" not in TransformerBlock.forward.__code__.co_consts):
        parser.error("Apply benchmarks/ablation/dygformer-reddit-candidates.patch in a benchmark checkout first")
    with patch.object(Engine, "train", measure):
        train_from_yaml("configs/dygformer/reddit.yaml", [f"data.root={args.data_root}"])

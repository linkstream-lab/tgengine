# Add a custom model

Define a `TemporalModel` and train it with the Python `Engine`. The model declares its required histories with a `GatherSpec`. The data pipeline supplies them in a `PreparedBatch`.

## Implement a link predictor

This model projects and averages the edge features of up to 20 previous interactions per endpoint. It scores link candidates with a dot product. Save this block and the training block below in the same Python file, such as `train_custom.py`.

```python
import torch
from torch import nn
from torch.nn import functional as F

from tgengine import GatherSpec, ModelOutput, NeighborData, NeighborSpec, PreparedBatch, TemporalModel


class HistoryLinkPredictor(TemporalModel):
    gather_spec = GatherSpec(neighbors=NeighborSpec(k=20))

    def __init__(self, d_edge: int, hidden_dim: int = 64):
        super().__init__()
        self.project = nn.Linear(d_edge, hidden_dim)

    def pool_history(self, history: NeighborData) -> torch.Tensor:
        valid = history.mask.unsqueeze(-1)
        values = self.project(history.edge_feats)
        return (values * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)

    def forward(self, batch: PreparedBatch) -> ModelOutput:
        src = self.pool_history(batch.src_neighbors)
        dst = self.pool_history(batch.dst_neighbors)
        neg = self.pool_history(batch.neg_neighbors)
        pos_score = (src * dst).sum(dim=-1)
        neg_score = (src * neg).sum(dim=-1)
        logits = torch.cat((pos_score, neg_score))
        targets = torch.cat((torch.ones_like(pos_score), torch.zeros_like(neg_score)))
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        return ModelOutput(loss=loss, pos_score=pos_score, neg_score=neg_score)
```

With one sampled negative per interaction, `batch.src`, `batch.dst`, `batch.neg` and `batch.time` have shape `(B,)`. Each endpoint's `NeighborData` contains `neighbor_ids`, `timestamps` and `mask` with shape `(B, K)` and `edge_feats` with shape `(B, K, d_edge)`. The mask identifies valid history rows. The example pools valid rows only and gives empty histories a zero vector. Return one positive logit and one negative logit per interaction plus a scalar training loss.

For a sampler with multiple negatives per interaction, `batch.neg` has shape `(B, N_neg)` and negative history is flattened to `(B * N_neg, K, d_edge)`. Expand or broadcast the corresponding source embeddings before scoring. Return negative logits with shape `(B, N_neg)` and include them in the training loss.

## Train on UCI

```python
from tgengine import APEval, Engine, RandomNegative, TemporalGraph, TrainConfig, load_dataset

dataset = load_dataset("uci", dataset_path="datasets")
device = "cuda"
train, val, test = (
    dataset.get_batches(split, batch_size=200, device=device)
    for split in ("train", "val", "test")
)

engine = Engine(
    model=HistoryLinkPredictor(dataset.edge_feat_dim),
    graph=TemporalGraph(dataset.num_nodes, edge_feat_dim=dataset.edge_feat_dim, device=device),
    train_batches=train,
    val_batches=val,
    test_batches=test,
    neg_strategy=RandomNegative(
        dataset.num_nodes, valid_dst_nodes=dataset.dst[:dataset.train_end].unique().to(device)
    ),
    eval_protocol=APEval(),
    config=TrainConfig(device=device, epochs=1, result_dir="runs/history-link-predictor"),
    inductive_edges=dataset.inductive_edges,
)

metrics = engine.train()
print(f"Test AP: {metrics['ap']:.4f}")
```

```bash
python train_custom.py
```

The engine moves the model to the configured device, derives training and evaluation histories from the supplied batches, and reports test AP for the best validation epoch. Use `Engine` directly for your class. The YAML runner's `model.name` resolves to entries from `tgengine list-models`.

## Extend the model

- To provide embeddings to task heads, implement `encode(batch)` and return an `EmbeddingBundle`. The base `forward` can score independent source and destination embeddings with a dot product and compute a link-prediction loss. [Model API](api_reference.md)
- For persistent memory, implement `reset_epoch_state()` to clear it when replaying the training stream, `evolve(src, dst, time, edge_feat)` to update it after an event batch, and `freeze()` and `thaw(state)` to snapshot and restore it around validation and test. [TGN implementation](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/tgn.py)
- For ranking with independently encoded endpoints, set `supports_independent_encode = True` and implement `encode_nodes(neighbors, times)` to return `(N, d_model)` embeddings. Override `encode_query_nodes(nodes, neighbors, times)` if encoding needs node IDs. `score_pairs(src_emb, dst_emb)` must accept `(B, 1 + N_neg, d_model)` inputs and return scores with shape `(B, 1 + N_neg)`. Use the same scoring logic as in training.

## CUDA Graph training

Set `supports_batch_replay = True` only if the model's forward and backward are CUDA Graph capture-safe. For a fixed input shape, use the same operations and parameter storage each step. Keep per-event state updates in `evolve()`. If the model reads persistent tensors during replay, keep their storage stable across steps.

For compatible single-GPU FP32 runs with one-hop histories, enable `TrainConfig(replay_batches=True)` or `training.replay_batches=true` for a model in the YAML runner. Compare predictions, gradients, and optimizer state against eager training on consecutive full batches and a short final batch. A changed input signature uses eager execution. [Resident features replay tests](https://github.com/linkstream-lab/tgengine/blob/main/tests/test_feature_batch_replay.py) · [Host features replay tests](https://github.com/linkstream-lab/tgengine/blob/main/tests/test_prepared_replay.py)

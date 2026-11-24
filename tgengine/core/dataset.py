"""Dataset loading utilities.

Supports loading CTDG datasets from csv/npy files (DyGLib format)
and TGB format, converting them into RawBatch streams.

Split strategies (``split_strategy`` parameter in ``load_dataset``):

  ``"event"`` (default, DyGLib-compatible):
    Split boundary = the timestamp at which k% of events have occurred.
    Equivalent to ``np.quantile(timestamps, 0.70)`` for train cutoff.
    Every split contains an equal *fraction of events*.
    Warning: if events cluster in time, val/test may cover very short
    real-world windows even though they hold 15% of events.

  ``"time"``:
    Split boundary = t_min + k% * (t_max - t_min).
    Each split covers a proportional *fraction of the time span*.
    More realistic for deployment (train on data until date T, predict
    future).  Val/test sizes in events can be unequal.

Feature padding: edge features are usually zero-padded to 172 dimensions.
TGB int8 features and explicitly selected TGB columns retain their physical width.
Inductive eval: ~10% of test-set nodes are hidden from training
  (DyGLib protocol, seed=2020).  Only applied to DyGLib-format datasets.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from .batch import RawBatch
from .edge_encoding import encode_edge_rows, validate_edge_feature_encoding

PAD_FEAT_DIM = 172


@dataclass
class TemporalDataset:
    """A loaded temporal graph dataset.

    Edges are sorted chronologically within the training set, then
    validation set, then test set (matching DyGLib's reordering).
    """

    src: Tensor  # (N,) all source nodes, chronologically sorted within each split
    dst: Tensor  # (N,) all destination nodes
    time: Tensor  # (N,) all timestamps
    edge_feat: Optional[Tensor]  # (N, d_edge) or None
    node_feat: Optional[Tensor]  # (num_nodes, d_node) or None

    num_nodes: int
    num_edges: int

    # Split boundaries: edges are ordered [train | val | test]
    train_end: int
    val_end: int

    # Inductive eval masks (same length as full dataset, aligned to reordered edges)
    new_node_val_mask: Optional[Tensor] = None   # bool (N,)
    new_node_test_mask: Optional[Tensor] = None  # bool (N,)

    # Edges filtered from training (new_test_node edges in train time window)
    # These must be loaded into graph during eval to match DyGLib's full_neighbor_sampler
    inductive_edges: Optional[dict] = None

    # TGB/TGB-Seq fixed negative candidates for ranking eval (MRR)
    val_neg_candidates: Optional[Tensor] = None   # (N_val, N_neg) node IDs
    test_neg_candidates: Optional[Tensor] = None  # (N_test, N_neg) node IDs

    # Task labels (optional — for node/edge classification and regression tasks)
    node_labels: Optional[Tensor] = None   # (num_nodes,) or (num_nodes, C) — static node labels
    edge_labels: Optional[Tensor] = None   # (num_edges,) or (num_edges, C) — per-event labels
    num_node_classes: Optional[int] = None  # C for node classification
    num_edge_classes: Optional[int] = None  # C for edge classification

    # Split metadata — for user inspection; not used by training logic
    split_strategy: str = "event"  # "event" or "time"
    val_time: float = 0.0    # timestamp at train/val boundary
    test_time: float = 0.0   # timestamp at val/test boundary
    edge_feature_scale: float | None = None

    @property
    def edge_feat_dim(self) -> int:
        return self.edge_feat.shape[1] if self.edge_feat is not None else 0

    @property
    def node_feat_dim(self) -> int:
        return self.node_feat.shape[1] if self.node_feat is not None else 0

    @property
    def train_size(self) -> int:
        return self.train_end

    @property
    def val_size(self) -> int:
        return self.val_end - self.train_end

    @property
    def test_size(self) -> int:
        return self.num_edges - self.val_end

    def summary(self) -> str:
        """Return a human-readable split summary string."""
        lines = [
            f"Dataset: {self.num_nodes} nodes, {self.num_edges} edges, "
            f"d_edge={self.edge_feat_dim}",
            f"Split ({self.split_strategy}-based):",
            f"  train : {self.train_size:>7,} events  (t ≤ {self.val_time:.2f})",
            f"  val   : {self.val_size:>7,} events  "
            f"({self.val_time:.2f} < t ≤ {self.test_time:.2f})",
            f"  test  : {self.test_size:>7,} events  (t > {self.test_time:.2f})",
        ]
        if self.inductive_edges is not None:
            n = len(self.inductive_edges["src"])
            pct = 100 * n / max(self.num_nodes, 1)
            lines.append(f"  inductive nodes hidden from train: ~{pct:.1f}%")
        return "\n".join(lines)

    def get_batches(self, split: str, batch_size: int, device: str = "cuda",
                    inductive_only: bool = False) -> list[RawBatch]:
        """Get chronological batches for a split.

        Args:
            split: "train", "val", or "test".
            batch_size: number of edges per batch.
            device: target device.
            inductive_only: if True, only return edges with new nodes (for inductive eval).
        """
        if split == "train":
            start, end = 0, self.train_end
        elif split == "val":
            start, end = self.train_end, self.val_end
        elif split == "test":
            start, end = self.val_end, self.num_edges
        else:
            raise ValueError(f"Unknown split: {split}")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        mask = None
        if inductive_only and split == "val":
            mask = self.new_node_val_mask
        elif inductive_only and split == "test":
            mask = self.new_node_test_mask
        selected = None if mask is None else torch.where(mask[start:end])[0] + start
        length = end - start if selected is None else len(selected)
        # Bound temporary node-feature gathers while amortizing host-to-device transfers.
        block_size = batch_size * max(1, 8192 // batch_size)
        batches = []
        for offset in range(0, length, block_size):
            stop = min(offset + block_size, length)
            rows = (slice(start + offset, start + stop) if selected is None
                    else selected[offset:stop])
            src = self.src[rows]
            fields = {
                "src": src,
                "dst": self.dst[rows],
                "time": self.time[rows],
            }
            if self.edge_feat is not None:
                fields["edge_feat"] = self.edge_feat[rows]
            if self.edge_labels is not None:
                fields["edge_labels"] = self.edge_labels[rows]
            if self.node_labels is not None:
                fields["node_labels"] = self.node_labels[src]
            if self.node_feat is not None:
                fields["node_feat"] = self.node_feat[src]
            block = {key: tensor.to(device, copy=True) for key, tensor in fields.items()}
            if self.edge_feature_scale is not None:
                block["edge_feat"] = block["edge_feat"].float().mul_(self.edge_feature_scale)
            for i in range(0, stop - offset, batch_size):
                batches.append(RawBatch(**{key: tensor[i:i + batch_size] for key, tensor in block.items()}))
        return batches


def _compute_split_times(
    time_vals: np.ndarray,
    val_ratio: float,
    test_ratio: float,
    strategy: str,
) -> tuple[float, float]:
    """Compute (val_time, test_time) split boundaries.

    "event": boundary at the timestamp where k% of events have occurred.
             DyGLib default. 70% of events → train.
    "time":  boundary at k% of the wall-clock time span.
             70% of duration → train. Event counts per split may differ.
    """
    if strategy == "event":
        val_time, test_time = np.quantile(
            time_vals, [(1 - val_ratio - test_ratio), (1 - test_ratio)]
        )
    elif strategy == "time":
        t_min = float(time_vals.min())
        t_max = float(time_vals.max())
        span = t_max - t_min
        val_time = t_min + span * (1 - val_ratio - test_ratio)
        test_time = t_min + span * (1 - test_ratio)
    else:
        raise ValueError(
            f"split_strategy must be 'event' or 'time', got '{strategy}'"
        )
    return float(val_time), float(test_time)


def _print_split_summary(
    dataset_name: str,
    strategy: str,
    train_end: int,
    val_size: int,
    test_size: int,
    val_time: float,
    test_time: float,
    num_nodes: int,
    n_inductive: int = 0,
) -> None:
    """Print a structured split summary so users can verify the split."""
    total = train_end + val_size + test_size
    print(f"Dataset: {dataset_name} | {total:,} edges | {num_nodes:,} nodes")
    print(f"Split ({strategy}-based):")
    print(f"  train : {train_end:>7,} events  (t ≤ {val_time:.2f})")
    print(f"  val   : {val_size:>7,} events  ({val_time:.2f} < t ≤ {test_time:.2f})")
    print(f"  test  : {test_size:>7,} events  (t > {test_time:.2f})")
    if n_inductive > 0:
        pct = 100 * n_inductive / max(num_nodes, 1)
        print(f"  Inductive nodes hidden from train: {n_inductive} ({pct:.1f}%)")


def load_dataset(
    dataset_name: str,
    dataset_path: str = "datasets",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    split_strategy: str = "event",
    auto_download: bool = True,
    *,
    load_features: bool = True,
    edge_columns: list[str] | None = None,
    load_eval_negatives: bool = True,
    edge_feature_dtype: str | None = None,
    edge_feature_scale: float | None = None,
) -> TemporalDataset:
    """Load a CTDG dataset. Unified entry point for all dataset families.

    Args:
        dataset_name: dataset name (e.g. "uci", "wikipedia", "tgbl-wiki").
        dataset_path: local directory where dataset files are stored.
        val_ratio: fraction of data for validation (default 0.15).
        test_ratio: fraction of data for testing (default 0.15).
        split_strategy: how to compute split boundaries:
            ``"event"`` (default) — boundary where k% of *events* have
                occurred. Matches DyGLib / most published benchmarks.
                Use this when reproducing paper numbers.
            ``"time"`` — boundary at k% of the *time span* (t_max - t_min).
                Each split covers a proportional wall-clock duration.
                More realistic for deployment evaluation.
        auto_download: download the dataset if not found locally.
        load_features: load raw edge and node attributes alongside the event history.
        edge_columns: ordered numeric TGB CSV attributes to keep at their physical width.
        load_eval_negatives: read fixed TGB/TGB-Seq evaluation candidates when available.
        edge_feature_dtype: "int8" for signed edge feature codes.
        edge_feature_scale: dequantization step in physical feature units. Numeric
            inputs are divided by this step and rounded to nearest with ties to even.
            Signed int8 NPY inputs are read as codes. For TGB, use an
            `*_edge*.npy` file in CSV row order, optionally with one leading
            padding row, and omit edge_columns to use the file.

    Returns:
        :class:`TemporalDataset` with train/val/test pre-split.
        Call ``dataset.summary()`` to inspect the split boundaries.

    Automatically detects dataset type by name prefix:
      - ``tgbl-*`` → TGB link prediction (with fixed neg samples for MRR)
      - ``tgbseq-*`` → TGB-Seq (with fixed neg samples for MRR)
      - others → DyGLib format (inductive eval split)
    """
    scale = validate_edge_feature_encoding(edge_feature_dtype, edge_feature_scale)
    if scale is not None and not load_features:
        raise ValueError("edge_feature_dtype requires raw edge features")

    base = Path(dataset_path) / dataset_name
    # Try underscore variant (tgbl_uci vs tgbl-uci)
    if not base.exists():
        alt = Path(dataset_path) / dataset_name.replace("-", "_")
        if alt.exists():
            base = alt

    if auto_download and (not base.exists() or (base.is_dir() and not any(base.iterdir()))):
        from tgengine.utils.download import download_dataset, ALL_DATASETS
        if dataset_name in ALL_DATASETS:
            download_dataset(dataset_name, dest_dir=dataset_path)

    if edge_columns is not None:
        if not dataset_name.startswith("tgbl-") or not load_features:
            raise ValueError("edge_columns requires a TGB CSV dataset and raw features")
        if (not isinstance(edge_columns, list) or not edge_columns
                or not all(isinstance(key, str) for key in edge_columns)
                or len(set(edge_columns)) != len(edge_columns)):
            raise ValueError("edge_columns must list distinct numeric feature columns")
    # Dispatch by dataset family
    if dataset_name.startswith("tgbl-"):
        return _load_tgb_csv(dataset_name, base, val_ratio, test_ratio, split_strategy, load_features,
                             edge_columns, load_eval_negatives, scale)
    elif dataset_name.startswith("tgbseq-"):
        return _load_tgbseq_csv(dataset_name, base, val_ratio, test_ratio, split_strategy, load_features,
                                load_eval_negatives, scale)
    else:
        return _load_dyglib(dataset_name, base, val_ratio, test_ratio, split_strategy, load_features,
                            scale)


def _encode_npy_rows(features: np.ndarray, rows: np.ndarray, scale: float, *, min_width: int = 0) -> Tensor:
    if features.ndim != 2 or features.shape[1] == 0 or features.dtype.kind not in "fiu":
        raise ValueError("An int8 edge feature NPY file requires a nonempty numeric row width")
    width = features.shape[1]
    return torch.from_numpy(encode_edge_rows(
        features.__getitem__, rows, width, max(min_width, width), scale,
        preencoded=features.dtype == np.int8,
    ))


def _encode_csv_rows(df, columns: list[str], rows: np.ndarray, width: int, scale: float) -> Tensor:
    if not columns or any(col not in df or df[col].dtype.kind not in "fiu" for col in columns):
        raise ValueError("int8 edge features require numeric CSV feature columns")
    indices = df.columns.get_indexer(columns)

    def read_rows(block_rows):
        return df.iloc[block_rows].iloc[:, indices].to_numpy(dtype=np.float64)

    return torch.from_numpy(encode_edge_rows(read_rows, rows, len(columns), width, scale))


def _dyglib_feature_rows(events, num_features: int):
    n = len(events)
    if "idx" not in events:
        if num_features == n:
            return np.arange(n)
        if num_features == n + 1:
            return np.arange(1, n + 1)
        raise ValueError("Expected one edge feature row per event, optionally preceded by a padding row")

    ids = events["idx"].to_numpy()
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("DyGLib event idx must contain integer feature IDs")
    if len(ids) and num_features == n and ids.min() == 1 and ids.max() == n:
        ids = ids - 1
    elif len(ids) and num_features == n + 1 and ids.min() == 0:
        ids = ids + 1
    if (ids < 0).any() or (ids >= num_features).any():
        raise ValueError("DyGLib event idx is outside the edge feature table")
    return ids


def _load_dyglib(
    dataset_name: str, base: Path, val_ratio: float, test_ratio: float,
    split_strategy: str = "event", load_features: bool = True, scale: float | None = None,
) -> TemporalDataset:
    """Load DyGLib-format dataset with configurable splits + inductive eval."""
    import pandas as pd

    csv_path = base / f"ml_{dataset_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(str(csv_path), usecols=lambda name: name in {"u", "i", "ts", "idx"})
    if not {"u", "i", "ts"}.issubset(df.columns):
        raise ValueError(f"{csv_path} requires DyGLib columns u, i, ts. "
                         "For a cached raw JODIE CSV, download the dataset to a fresh data.root.")
    src = df["u"].values.astype(np.int64)
    dst = df["i"].values.astype(np.int64)
    time_vals = df["ts"].values.astype(np.float64)

    # ---- feature loading & padding to 172 ----
    node_feat = None
    node_path = base / f"ml_{dataset_name}_node.npy"
    if load_features and node_path.exists():
        node_feat = torch.from_numpy(np.load(str(node_path))).float()
        if node_feat.shape[1] < PAD_FEAT_DIM:
            pad = torch.zeros(node_feat.shape[0], PAD_FEAT_DIM - node_feat.shape[1])
            node_feat = torch.cat([node_feat, pad], dim=1)

    edge_feat = None
    feat_path = base / f"ml_{dataset_name}.npy"
    if scale is not None:
        if not feat_path.exists():
            raise ValueError(f"int8 DyGLib edge features require {feat_path}")
        features = np.load(feat_path, mmap_mode="r")
        feature_rows = _dyglib_feature_rows(df, len(features))
    elif load_features and feat_path.exists():
        features = np.load(feat_path)
        feature_rows = _dyglib_feature_rows(df, len(features))
        edge_feat = torch.from_numpy(features).float()
        if edge_feat.shape[1] < PAD_FEAT_DIM:
            pad = torch.zeros(edge_feat.shape[0], PAD_FEAT_DIM - edge_feat.shape[1])
            edge_feat = torch.cat([edge_feat, pad], dim=1)

    num_nodes = max(src.max(), dst.max()) + 1
    num_edges = len(src)

    # ---- split boundaries ----
    val_time, test_time = _compute_split_times(time_vals, val_ratio, test_ratio, split_strategy)

    train_mask = time_vals <= val_time
    val_mask = (time_vals > val_time) & (time_vals <= test_time)
    test_mask = time_vals > test_time

    # ---- inductive node sets (matching DyGLib, seed=2020) ----
    random.seed(2020)
    node_set = set(src) | set(dst)
    num_total_unique = len(node_set)

    test_node_set = set(src[time_vals > val_time]) | set(dst[time_vals > val_time])
    new_test_node_set = set(
        random.sample(list(test_node_set), int(0.1 * num_total_unique))
    )

    new_test_src = np.isin(src, list(new_test_node_set))
    new_test_dst = np.isin(dst, list(new_test_node_set))
    observed_mask = ~(new_test_src | new_test_dst)
    train_mask = train_mask & observed_mask

    train_node_set = set(src[train_mask]) | set(dst[train_mask])
    new_node_set = node_set - train_node_set

    edge_contains_new = np.array([
        (s in new_node_set or d in new_node_set)
        for s, d in zip(src, dst)
    ])
    new_node_val_mask = val_mask & edge_contains_new
    new_node_test_mask = test_mask & edge_contains_new

    # ---- reorder: train first, then val, then test ----
    order = np.concatenate([
        np.where(train_mask)[0],
        np.where(val_mask)[0],
        np.where(test_mask)[0],
    ])
    train_end = int(train_mask.sum())
    val_end = train_end + int(val_mask.sum())
    inductive_train_mask = (time_vals <= val_time) & ~observed_mask
    inductive_idx = np.where(inductive_train_mask)[0]
    if len(inductive_idx) > 0:
        ind_src = torch.from_numpy(src[inductive_idx]).long()
        ind_dst = torch.from_numpy(dst[inductive_idx]).long()
        ind_time = torch.from_numpy(time_vals[inductive_idx]).double()
        if scale is not None:
            ind_ef = _encode_npy_rows(
                features, feature_rows[inductive_idx], scale, min_width=PAD_FEAT_DIM,
            )
        else:
            ind_ef = edge_feat[feature_rows[inductive_idx]] if edge_feat is not None else None
        inductive_edges = {"src": ind_src, "dst": ind_dst, "time": ind_time, "edge_feat": ind_ef}
        if scale is not None:
            inductive_edges["edge_feature_scale"] = scale
    else:
        inductive_edges = None

    src_t = torch.from_numpy(src[order]).long()
    dst_t = torch.from_numpy(dst[order]).long()
    time_t = torch.from_numpy(time_vals[order]).double()
    if scale is not None:
        edge_feat_t = _encode_npy_rows(features, feature_rows[order], scale, min_width=PAD_FEAT_DIM)
    else:
        edge_feat_t = edge_feat[feature_rows[order]] if edge_feat is not None else None
    new_node_val_t = torch.from_numpy(new_node_val_mask[order])
    new_node_test_t = torch.from_numpy(new_node_test_mask[order])

    num_edges = val_end + int(test_mask.sum())

    _print_split_summary(
        dataset_name=dataset_name,
        strategy=split_strategy,
        train_end=train_end,
        val_size=int(val_mask.sum()),
        test_size=int(test_mask.sum()),
        val_time=val_time,
        test_time=test_time,
        num_nodes=num_total_unique,
        n_inductive=len(new_test_node_set),
    )

    return TemporalDataset(
        src=src_t,
        dst=dst_t,
        time=time_t,
        edge_feat=edge_feat_t,
        node_feat=node_feat,
        num_nodes=num_nodes,
        num_edges=num_edges,
        train_end=train_end,
        val_end=val_end,
        new_node_val_mask=new_node_val_t,
        new_node_test_mask=new_node_test_t,
        inductive_edges=inductive_edges,
        edge_feature_scale=scale,
        split_strategy=split_strategy,
        val_time=val_time,
        test_time=test_time,
    )


def _tgb_columns(seq: bool) -> dict[str, str]:
    columns = dict.fromkeys(("u", "source", "src", "head", "user_id"), "u")
    columns.update(dict.fromkeys(("i", "destination", "dst", "tail", "item_id"), "i"))
    columns.update(dict.fromkeys(("ts", "time", "timestamp"), "ts"))
    columns.update({"user": "u", "item": "i"} if seq else {"day": "ts"})
    return columns


def _load_tgb_csv(
    dataset_name: str, base: Path, val_ratio: float, test_ratio: float,
    split_strategy: str = "event", load_features: bool = True,
    edge_columns: list[str] | None = None, load_eval_negatives: bool = True,
    scale: float | None = None,
) -> TemporalDataset:
    """Load TGB dataset from original edgelist CSV + fixed negative samples.

    Reads the TGB edgelist CSV directly (no reindexing during download).
    Uses the same time-quantile split as TGB (0.70/0.85 by default) to
    preserve alignment with pre-computed negative sample pkl files.
    """
    import pandas as pd

    # Find edgelist CSV
    edgelist = None
    for pattern in ["*edgelist*.csv"]:
        candidates = sorted(base.glob(pattern))
        if candidates:
            edgelist = candidates[0]
            break

    if edgelist is None:
        raise FileNotFoundError(f"No edgelist CSV found in {base}")

    # TGB CSVs like tgbl-wiki have a "comma_separated_list_of_features" header
    # that expands to 172 columns. Detect header/data column count mismatch.
    with open(edgelist, "r") as f:
        header_line = f.readline().strip()
        data_line = f.readline().strip()
    n_header = len(header_line.split(","))
    n_data = len(data_line.split(","))

    aliases = _tgb_columns(seq=False)
    encoded_npy = None
    if scale is not None and edge_columns is None:
        encoded_npy = next(iter(sorted(base.glob("*_edge*.npy"))), None)
        if encoded_npy is None and any(base.glob("*_edge*.pkl")):
            raise ValueError("int8 TGB edge feature sidecars require NPY; select CSV edge_columns to use the edgelist")
    usecols = None if load_features else lambda name: name.strip().lower() in aliases
    if encoded_npy is not None:
        usecols = lambda name: name.strip().lower() in aliases
    if edge_columns is not None:
        if any(col.strip().lower() in aliases for col in edge_columns):
            raise ValueError("Topology fields cannot be selected as edge features")
        usecols = lambda name: name.strip().lower() in aliases or name in edge_columns
    if n_data > n_header:
        header_cols = header_line.split(",")
        all_cols = header_cols[:-1] + [f"feat_{i}" for i in range(n_data - n_header + 1)]
        df = pd.read_csv(str(edgelist), names=all_cols, skiprows=1, usecols=usecols)
    else:
        df = pd.read_csv(str(edgelist), usecols=usecols)
    df = df.rename(columns=lambda name: aliases.get(name.strip().lower(), name))

    if "u" not in df.columns or "i" not in df.columns or "ts" not in df.columns:
        raise ValueError(f"Cannot identify u/i/ts columns in {edgelist}. Columns: {list(df.columns)}")

    event_rows = df["ts"].sort_values().index.to_numpy()
    src = df["u"].values[event_rows].astype(np.int64)
    dst = df["i"].values[event_rows].astype(np.int64)
    time_vals = df["ts"].values[event_rows].astype(np.float64)

    meta_cols = {"u", "i", "ts"}

    num_nodes = max(src.max(), dst.max()) + 1
    num_edges = len(src)

    # Split boundaries
    val_time, test_time = _compute_split_times(time_vals, val_ratio, test_ratio, split_strategy)
    train_mask = time_vals <= val_time
    val_mask = (time_vals > val_time) & (time_vals <= test_time)
    test_mask = time_vals > test_time

    # Reorder: train | val | test (already sorted by time within each split)
    order = np.concatenate([
        np.where(train_mask)[0],
        np.where(val_mask)[0],
        np.where(test_mask)[0],
    ])

    src_t = torch.from_numpy(src[order]).long()
    dst_t = torch.from_numpy(dst[order]).long()
    time_t = torch.from_numpy(time_vals[order]).double()
    if scale is None:
        if edge_columns is not None:
            edge_feat_t = torch.from_numpy(
                df[edge_columns].iloc[event_rows].to_numpy(dtype=np.float32, copy=True),
            ).contiguous()
        else:
            edge_feat_t = _load_tgb_edge_features(base, df, meta_cols, event_rows) if load_features else None
        edge_feat_ordered = edge_feat_t[order] if edge_feat_t is not None else None
    elif encoded_npy is not None:
        features = np.load(encoded_npy, mmap_mode="r")
        if features.ndim != 2 or len(features) not in (num_edges, num_edges + 1):
            raise ValueError(f"{encoded_npy} requires one feature row per CSV event, optionally with a leading padding row")
        edge_feat_ordered = _encode_npy_rows(features, event_rows[order] + len(features) - num_edges, scale)
    else:
        columns = edge_columns if edge_columns is not None else _numeric_feature_columns(df, meta_cols)
        edge_feat_ordered = _encode_csv_rows(df, columns, event_rows[order], len(columns), scale)

    train_end = int(train_mask.sum())
    val_end = train_end + int(val_mask.sum())

    # Load fixed negative samples (keyed by original node IDs — no reindex needed)
    val_neg = _load_neg_pkl(base, "val") if load_eval_negatives else None
    test_neg = _load_neg_pkl(base, "test") if load_eval_negatives else None

    # Node features (from node_feat CSV if present)
    node_feat = _load_tgb_node_features(base, num_nodes) if load_features else None

    _print_split_summary(
        dataset_name=dataset_name,
        strategy=split_strategy,
        train_end=train_end,
        val_size=val_end - train_end,
        test_size=num_edges - val_end,
        val_time=val_time,
        test_time=test_time,
        num_nodes=num_nodes,
    )
    if val_neg is not None:
        print(f"  val neg candidates: {val_neg.shape}")
    if test_neg is not None:
        print(f"  test neg candidates: {test_neg.shape}")

    return TemporalDataset(
        src=src_t, dst=dst_t, time=time_t,
        edge_feat=edge_feat_ordered, node_feat=node_feat,
        num_nodes=num_nodes, num_edges=num_edges,
        train_end=train_end, val_end=val_end,
        val_neg_candidates=val_neg,
        test_neg_candidates=test_neg,
        edge_feature_scale=scale,
        split_strategy=split_strategy,
        val_time=val_time,
        test_time=test_time,
    )


def _load_tgbseq_csv(
    dataset_name: str, base: Path, val_ratio: float, test_ratio: float,
    split_strategy: str = "event", load_features: bool = True, load_eval_negatives: bool = True,
    scale: float | None = None,
) -> TemporalDataset:
    """Load TGB-Seq dataset from original CSV, preserving the split column.

    TGB-Seq CSVs contain a 'split' column (0=train, 1=val, 2=test) with
    pre-computed splits that include node degree filtering. We use these
    splits directly instead of re-computing time-quantile.
    """
    import pandas as pd

    # Find the dataset CSV (named after HF repo name)
    from tgengine.utils.download import _TGBSEQ_DATASETS
    info = _TGBSEQ_DATASETS.get(dataset_name, {})
    hf_name = info.get("hf_name", dataset_name)

    csv_path = base / f"{hf_name}.csv"
    if not csv_path.exists():
        # Try any CSV
        candidates = sorted(base.glob("*.csv"))
        if candidates:
            csv_path = candidates[0]
        else:
            raise FileNotFoundError(f"No CSV found in {base}")

    aliases = _tgb_columns(seq=True)
    usecols = None if load_features else lambda name: name.strip().lower() in aliases or name == "split"
    df = pd.read_csv(str(csv_path), usecols=usecols)
    df = df.rename(columns=lambda name: aliases.get(name.strip().lower(), name))

    if "u" not in df.columns or "i" not in df.columns or "ts" not in df.columns:
        raise ValueError(f"Cannot identify u/i/ts columns. Columns: {list(df.columns)}")

    src = df["u"].values.astype(np.int64)
    dst = df["i"].values.astype(np.int64)
    time_vals = df["ts"].values.astype(np.float64)

    num_nodes = max(src.max(), dst.max()) + 1
    num_edges = len(src)

    # Use pre-computed split column if available (ignores split_strategy)
    if "split" in df.columns:
        split_col = df["split"].values
        train_mask = split_col == 0
        val_mask = split_col == 1
        test_mask = split_col == 2
        # Derive approximate time boundaries for metadata
        val_time = float(time_vals[train_mask].max()) if train_mask.any() else 0.0
        test_time = float(time_vals[val_mask].max()) if val_mask.any() else 0.0
        _split_strat_used = "preset"
    else:
        val_time, test_time = _compute_split_times(
            time_vals, val_ratio, test_ratio, split_strategy
        )
        train_mask = time_vals <= val_time
        val_mask = (time_vals > val_time) & (time_vals <= test_time)
        test_mask = time_vals > test_time
        _split_strat_used = split_strategy

    # Edge features (numeric columns besides u, i, ts, split)
    meta_cols = {"u", "i", "ts", "split", "label", "idx"}
    feat_cols = _numeric_feature_columns(df, meta_cols)

    edge_feat_t: Optional[Tensor] = None
    if scale is None and load_features and feat_cols:
        feats = df[feat_cols].values.astype(np.float32)
        edge_feat_t = torch.from_numpy(feats).float()
        if edge_feat_t.shape[1] < PAD_FEAT_DIM:
            pad = torch.zeros(num_edges, PAD_FEAT_DIM - edge_feat_t.shape[1])
            edge_feat_t = torch.cat([edge_feat_t, pad], dim=1)

    # Reorder: train | val | test
    order = np.concatenate([
        np.where(train_mask)[0],
        np.where(val_mask)[0],
        np.where(test_mask)[0],
    ])
    train_end = int(train_mask.sum())
    val_end = train_end + int(val_mask.sum())
    src_t = torch.from_numpy(src[order]).long()
    dst_t = torch.from_numpy(dst[order]).long()
    time_t = torch.from_numpy(time_vals[order]).double()
    if scale is not None:
        edge_feat_ordered = _encode_csv_rows(df, feat_cols, order, max(PAD_FEAT_DIM, len(feat_cols)), scale)
    else:
        edge_feat_ordered = edge_feat_t[order] if edge_feat_t is not None else None

    # Load fixed negative samples (npy)
    test_neg = _load_neg_npy(base) if load_eval_negatives else None

    _print_split_summary(
        dataset_name=dataset_name,
        strategy=_split_strat_used,
        train_end=train_end,
        val_size=val_end - train_end,
        test_size=num_edges - val_end,
        val_time=val_time,
        test_time=test_time,
        num_nodes=num_nodes,
    )
    if test_neg is not None:
        print(f"  test neg candidates: {test_neg.shape}")

    return TemporalDataset(
        src=src_t, dst=dst_t, time=time_t,
        edge_feat=edge_feat_ordered, node_feat=None,
        num_nodes=num_nodes, num_edges=num_edges,
        train_end=train_end, val_end=val_end,
        test_neg_candidates=test_neg,
        edge_feature_scale=scale,
        split_strategy=_split_strat_used,
        val_time=val_time,
        test_time=test_time,
    )


def _numeric_feature_columns(df, meta_cols: set) -> list[str]:
    return [c for c in df.columns if c not in meta_cols
            and df[c].dtype in (np.float64, np.float32, np.int64, np.int32)]


def _load_tgb_edge_features(
    base: Path, df, meta_cols: set, event_rows: np.ndarray,
) -> Optional[Tensor]:
    """Load TGB edge features from pkl/npy file, or extract from CSV columns.

    TGB datasets often have a pre-processed edge feature file (ml_*_edge.pkl
    or similar). If not found, falls back to numeric CSV columns.
    """
    import pickle

    num_edges = len(event_rows)
    # Try pkl edge feature file
    for pattern in ["*_edge*.pkl", "*_edge*.npy"]:
        candidates = sorted(base.glob(pattern))
        if candidates:
            path = candidates[0]
            if path.suffix == ".pkl":
                with open(path, "rb") as f:
                    arr = pickle.load(f)
            else:
                arr = np.load(str(path), allow_pickle=True)
            if isinstance(arr, np.ndarray):
                feat = torch.from_numpy(arr.astype(np.float32)).float()
                if feat.shape[0] == num_edges + 1:
                    feat = feat[1:]  # strip zero-row if present
                if feat.shape[0] == num_edges:
                    if path.suffix == ".npy":
                        feat = feat[event_rows]
                    if feat.shape[1] < PAD_FEAT_DIM:
                        pad = torch.zeros(num_edges, PAD_FEAT_DIM - feat.shape[1])
                        feat = torch.cat([feat, pad], dim=1)
                    return feat

    # Fallback: numeric columns from CSV
    feat_cols = _numeric_feature_columns(df, meta_cols)
    if feat_cols:
        feats = df[feat_cols].iloc[event_rows].values.astype(np.float32)
        feat = torch.from_numpy(feats).float()
        if feat.shape[1] < PAD_FEAT_DIM:
            pad = torch.zeros(num_edges, PAD_FEAT_DIM - feat.shape[1])
            feat = torch.cat([feat, pad], dim=1)
        return feat

    return None


def _load_tgb_node_features(base: Path, num_nodes: int) -> Optional[Tensor]:
    """Load TGB node features from CSV if present."""
    import pandas as pd

    candidates = sorted(base.glob("*node_feat*"))
    if not candidates:
        return None
    path = candidates[0]
    if path.suffix == ".csv":
        nf = pd.read_csv(str(path))
        arr = nf.iloc[:, 1:].values.astype(np.float32)
    elif path.suffix == ".npy":
        arr = np.load(str(path)).astype(np.float32)
    else:
        return None
    node_feat = torch.from_numpy(arr).float()
    if node_feat.shape[1] < PAD_FEAT_DIM:
        pad = torch.zeros(node_feat.shape[0], PAD_FEAT_DIM - node_feat.shape[1])
        node_feat = torch.cat([node_feat, pad], dim=1)
    return node_feat


def _load_neg_pkl(base: Path, split: str) -> Optional[Tensor]:
    """Load TGB negative sample pkl file → (N, N_neg) tensor."""
    import pickle

    candidates = sorted(base.glob(f"*{split}_ns*.pkl"))
    if not candidates:
        return None

    print(f"  Loading {candidates[0].name}...")
    with open(candidates[0], "rb") as f:
        neg_dict = pickle.load(f)

    if isinstance(neg_dict, dict):
        neg_arrays = list(neg_dict.values())
        if not neg_arrays:
            return None
        # All arrays usually same length; use np.stack for speed
        n_neg = neg_arrays[0].shape[0]
        uniform = all(a.shape[0] == n_neg for a in neg_arrays)
        if uniform:
            stacked = np.stack(neg_arrays)
        else:
            n_neg = max(a.shape[0] for a in neg_arrays)
            stacked = np.full((len(neg_arrays), n_neg), -1, dtype=np.float64)
            for i, a in enumerate(neg_arrays):
                stacked[i, :a.shape[0]] = a
        return torch.from_numpy(stacked.astype(np.int64)).long()
    elif isinstance(neg_dict, np.ndarray):
        return torch.from_numpy(neg_dict.astype(np.int64)).long()
    return None


def _load_neg_npy(base: Path) -> Optional[Tensor]:
    """Load TGB-Seq negative sample npy file → (N, N_neg) tensor."""
    candidates = sorted(base.glob("*_test_ns*.npy"))
    if not candidates:
        return None
    arr = np.load(str(candidates[0]))
    return torch.from_numpy(arr.astype(np.int64)).long()



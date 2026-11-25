"""Versioned, memory-mapped snapshots of dataset columns and temporal adjacency."""

import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..dataset import TemporalDataset
from .adjacency_pages import AdjacencyPages, record_dtype, write_pages
from .indexed_history import build_index_arrays
from .index_analytics import EventScan, iter_two_hop, snapshot_csr, write_event_order

_BLOCK_ROWS = 256
_TABLE = ("src", "dst", "time", "edge_feat")
_INDEX = ("offsets", "rows", "counts", "train_offsets", "train_rows")
_OPTIONAL = ("node_feat", "new_node_val_mask", "new_node_test_mask",
             "val_neg_candidates", "test_neg_candidates")
_METADATA = ("num_nodes", "num_edges", "train_end", "val_end", "val_time", "test_time",
             "split_strategy", "edge_feature_scale", "node_feature_scale")


def _block_maxima(path, rows, timestamps):
    row_ids = rows.numpy()
    times = timestamps.numpy()
    output = np.lib.format.open_memmap(path, mode="w+", dtype=times.dtype,
                                       shape=(len(row_ids) // _BLOCK_ROWS,))
    for first in range(0, len(output), 65_536):
        subset = slice(first, first + 65_536)
        output[subset] = times[row_ids[_BLOCK_ROWS - 1::_BLOCK_ROWS][subset]]
    output.flush()


def write_index(output, dataset, batch_size, *, name=None, data_options=None, index_layout="flat"):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Index build batch size must be positive")
    if not dataset.num_edges or dataset.node_labels is not None or dataset.edge_labels is not None:
        raise ValueError("Persistent history requires a nonempty unlabeled event dataset")
    if index_layout not in ("flat", "paged"):
        raise ValueError("data.index_layout must be 'flat' or 'paged'")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table, *layout = build_index_arrays(dataset, batch_size, dataset.edge_feature_scale)
    with TemporaryDirectory(prefix=".tgengine-index-", dir=output.parent) as tmp:
        staged = Path(tmp) / "index"
        staged.mkdir()
        arrays = dict(zip(_TABLE + _INDEX, (*table, *layout), strict=True))
        arrays.update((key, getattr(dataset, key)) for key in _OPTIONAL)
        arrays["training_destinations"] = torch.unique(dataset.dst[:dataset.train_end])
        if index_layout == "paged":
            write_pages(staged / "adjacency.bin", table, arrays["offsets"], arrays.pop("rows"))
            train_rows = arrays.pop("train_rows")
            if train_rows is not None:
                write_pages(staged / "train_adjacency.bin", table, arrays["train_offsets"], train_rows)
        else:
            _block_maxima(staged / "block_times.npy", arrays["rows"], table[2])
            if arrays["train_rows"] is not None:
                _block_maxima(staged / "train_block_times.npy", arrays["train_rows"], table[2])
        for key, tensor in arrays.items():
            if tensor is not None:
                np.save(staged / f"{key}.npy", tensor.detach().numpy(), allow_pickle=False)
        metadata = {}
        for key in _METADATA:
            value = getattr(dataset, key)
            metadata[key] = value.item() if isinstance(value, np.generic) else value
        payload = {"version": 1, "dataset": name, "tie_order_batch_size": batch_size,
                   "edge_features": dataset.edge_feat is not None, "data_options": data_options or {},
                   "arrays": [key for key, value in arrays.items() if value is not None],
                   "metadata": metadata,
                   "event_order": write_event_order(staged, table, paged=index_layout == "paged")}
        if index_layout == "paged":
            payload["version"] = 2
        (staged / "manifest.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        staged.rename(output)


class LinkStreamIndex:
    def __init__(self, directory, *, features=True, negatives=True, expected_dataset=None, io_advice="normal"):
        if io_advice not in ("normal", "random"):
            raise ValueError("Index I/O advice must be normal or random")
        if io_advice == "random" and not (hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_RANDOM")):
            raise ValueError("Random index I/O advice requires mmap.madvise")
        self.io_advice = io_advice
        self.path = Path(directory)
        manifest = json.loads((self.path / "manifest.json").read_text())
        version = manifest.get("version")
        if version not in (1, 2) or set(manifest["metadata"]) != set(_METADATA):
            raise ValueError("Unsupported temporal index manifest")
        self.index_layout = "paged" if version == 2 else "flat"
        event_order = manifest.get("event_order")
        if version == 2 and event_order not in ("row", "time"):
            raise ValueError("Invalid event order in temporal index")
        self._pages = None
        self._train_pages = None
        self._flat_block_times = {}
        name = manifest["dataset"]
        if expected_dataset is not None and name is not None and name != expected_dataset:
            raise ValueError(f"Index contains dataset {name!r}, expected {expected_dataset!r}")
        self.metadata = dict(manifest["metadata"])
        self.data_options = manifest.get("data_options", {})
        self.has_features = manifest["edge_features"]
        self.arrays = {}
        valid = set(_TABLE + _INDEX + _OPTIONAL + ("training_destinations",))
        names = set(manifest["arrays"])
        required = {"src", "dst", "time", "edge_feat", "offsets", "rows", "counts"}
        if version == 2:
            required.remove("rows")
            valid -= {"rows", "train_rows"}
        if not required <= names <= valid or (version == 1 and
                (("train_rows" in names) != ("train_offsets" in names))):
            raise ValueError("Missing or unexpected arrays in temporal index manifest")
        for key in manifest["arrays"]:
            if not features and key in ("edge_feat", "node_feat"):
                continue
            if not negatives and key in ("val_neg_candidates", "test_neg_candidates"):
                continue
            self.arrays[key] = self._read(key)
        num_edges = self.metadata["num_edges"]
        src, dst, time = (self.arrays[k] for k in _TABLE[:3])
        if src.ndim != 1 or dst.shape != src.shape or time.shape != src.shape or not (
            0 <= self.metadata["train_end"] <= self.metadata["val_end"] <= num_edges <= len(src)
        ):
            raise ValueError("Invalid event columns or splits in temporal index")
        num_nodes = self.metadata["num_nodes"]
        if version == 2:
            dtype = record_dtype(time.numpy().dtype, len(src), num_nodes)
            self._pages = AdjacencyPages(self.path / "adjacency.bin", dtype, 2 * len(src), io_advice)
            self.arrays["rows"] = torch.from_numpy(self._pages.records["row"])
            if "train_offsets" in names:
                self._train_pages = AdjacencyPages(self.path / "train_adjacency.bin", dtype,
                                                   2 * self.metadata["train_end"], io_advice)
                self.arrays["train_rows"] = torch.from_numpy(self._train_pages.records["row"])
        if num_nodes <= 0 or self.arrays["offsets"].shape != (num_nodes + 1,) or (
            self.arrays["rows"].shape != (2 * len(src),) or self.arrays["counts"].shape != (num_nodes,)
        ):
            raise ValueError("Invalid adjacency shape in temporal index")
        if ("train_offsets" in self.arrays and self.arrays["train_offsets"].shape != (num_nodes + 1,)
                or "train_rows" in self.arrays and self.arrays["train_rows"].shape != (2 * self.metadata["train_end"],)):
            raise ValueError("Invalid training adjacency shape in temporal index")
        edge_feat = self.arrays.get("edge_feat") if manifest["edge_features"] else None
        if edge_feat is not None and (edge_feat.ndim != 2 or edge_feat.shape[0] != len(src)):
            raise ValueError("Edge feature rows do not align with the temporal index")
        if edge_feat is None:
            self.metadata["edge_feature_scale"] = None
        if "node_feat" not in self.arrays:
            self.metadata["node_feature_scale"] = None
        self.dataset = TemporalDataset(src[:num_edges], dst[:num_edges], time[:num_edges],
                                       edge_feat[:num_edges] if edge_feat is not None else None,
                                       self.arrays.get("node_feat"), **self.metadata,
                                       **{key: self.arrays.get(key) for key in _OPTIONAL[1:]})
        if edge_feat is None:
            edge_feat = torch.empty((len(src), 0))
        self.layout = ((src, dst, time, edge_feat), *(self.arrays.get(key) for key in _INDEX))
        self._scan = EventScan(self.path, (src, dst, time), self.metadata["train_end"], event_order)

    def check_options(self, options):
        for key in ("edge_columns", "node_feature_dtype", "edge_feature_dtype", "edge_feature_scale"):
            if key in options and options[key] != self.data_options.get(key):
                raise ValueError(f"The stored index was built with different {key}; rebuild it with this configuration")
        if options["load_eval_negatives"] and self.data_options.get("load_eval_negatives") is False:
            raise ValueError("The stored index omits evaluation candidates; rebuild it with eval.name=mrr")

    def _read(self, name):
        array = np.load(self.path / f"{name}.npy", mmap_mode="c", allow_pickle=False)
        if self.io_advice == "random" and name in (*_TABLE, "rows", "train_rows"):
            array.base.madvise(mmap.MADV_RANDOM)
        return torch.from_numpy(array)

    def block_times(self, training=False):
        pages = self.adjacency_pages(training)
        if pages is not None:
            return pages.block_times
        separate = training and "train_rows" in self.arrays
        if separate not in self._flat_block_times:
            self._flat_block_times[separate] = self._read("train_block_times" if separate else "block_times").numpy()
        return self._flat_block_times[separate]

    def adjacency_pages(self, training=False):
        return self._train_pages if training and self._train_pages is not None else self._pages

    def iter_events(self, *, training=False, start=None, stop=None, batch_size=65536):
        """Yield event columns and row IDs in stable chronological order over [start, stop)."""
        return self._scan.iter_events(training, start, stop, batch_size)

    def snapshot_csr(self, *, training=False, start=None, stop=None):
        """Build a directed CSR with interaction counts as edge weights."""
        return snapshot_csr(self.iter_events(training=training, start=start, stop=stop), self.metadata["num_nodes"])

    def iter_two_hop(self, node, cutoff, *, start=None, training=False):
        """Yield (first row, second rows) for exact backward time-respecting walks."""
        return iter_two_hop(self, node, cutoff, start, training, _BLOCK_ROWS)


PersistentIndex = LinkStreamIndex

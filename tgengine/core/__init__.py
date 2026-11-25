import sys as _sys

from .batch import NeighborData, PreparedBatch, RawBatch
from .dataset import TemporalDataset, load_dataset
from .gather_spec import GatherSpec, NeighborSpec
from .mixed_dataset import MixedDataset
from .storage import edge_encoding, host_feature_cache, indexed_history, row_materialization, temporal_graph
from .storage.indexed_history import IndexedHistory
from .time_windows import WindowAggregates
from .storage.temporal_graph import TemporalGraph

# Old module paths resolve to the same objects for imports, pickle, and instrumentation.
for _module in (edge_encoding, host_feature_cache, indexed_history, row_materialization, temporal_graph):
    _sys.modules[f"{__name__}.{_module.__name__.rsplit('.', 1)[-1]}"] = _module
del _module

__all__ = [
    "GatherSpec",
    "IndexedHistory",
    "WindowAggregates",
    "MixedDataset",
    "NeighborData",
    "NeighborSpec",
    "PreparedBatch",
    "RawBatch",
    "TemporalDataset",
    "TemporalGraph",
    "load_dataset",
]

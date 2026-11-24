from __future__ import annotations

from collections.abc import Callable
from numbers import Real

import numpy as np


def validate_edge_feature_encoding(dtype: str | None, scale: float | None) -> float | None:
    if dtype is None:
        if scale is not None:
            raise ValueError("edge_feature_scale requires edge_feature_dtype='int8'")
        return None
    if dtype != "int8":
        raise ValueError("edge_feature_dtype must be 'int8'")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, Real)
        or not np.finfo(np.float32).smallest_subnormal <= scale <= np.finfo(np.float32).max / 128
    ):
        raise ValueError("edge_feature_scale must be finite, positive, and support FP32 decoding of int8 codes")
    return float(scale)


def encode_edge_rows(
    read_rows: Callable[[np.ndarray], np.ndarray],
    rows: np.ndarray,
    width: int,
    padded_width: int,
    scale: float,
    *,
    preencoded: bool = False,
) -> np.ndarray:
    encoded = np.empty((len(rows), padded_width), dtype=np.int8)
    encoded[:, width:] = 0
    block_rows = max(1, 262_144 // width)
    for start in range(0, len(rows), block_rows):
        stop = min(start + block_rows, len(rows))
        values = read_rows(rows[start:stop])
        if preencoded:
            encoded[start:stop, :width] = values
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            codes = np.divide(values, scale, dtype=np.float64)
            np.rint(codes, out=codes)
        if not np.isfinite(codes).all() or (codes < -128).any() or (codes > 127).any():
            raise ValueError("Edge features contain non-finite values or exceed the int8 range at edge_feature_scale")
        encoded[start:stop, :width] = codes
    return encoded

from __future__ import annotations

from collections.abc import Callable
from numbers import Real

import numpy as np


def validate_edge_feature_encoding(dtype: str | None, scale: float | None) -> float | None:
    if dtype in (None, "auto", "float32"):
        if scale is not None:
            raise ValueError("edge_feature_scale requires edge_feature_dtype='int8'")
        return None
    if dtype != "int8":
        raise ValueError("edge_feature_dtype must be 'auto', 'int8' or 'float32'")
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


def decode_features(values, scale):
    if scale is None:
        return values
    decoded = values.float()
    return decoded if scale == 1 else decoded.mul_(scale)


def _training_scale(read_rows, rows, block_size):
    if not len(rows):
        return None, None
    origin = read_rows(rows[:1]).astype(np.float32).astype(np.float64)[0]
    sums = np.zeros_like(origin)
    squares = np.zeros_like(origin)
    low, high = np.inf, -np.inf
    integral = True
    for start in range(0, len(rows), block_size):
        values = read_rows(rows[start:start + block_size]).astype(np.float32).astype(np.float64)
        if not np.isfinite(values).all():
            return None, None
        low = min(low, values.min())
        high = max(high, values.max())
        integral = integral and np.equal(values, np.rint(values)).all()
        values -= origin
        sums += values.sum(axis=0)
        squares += np.square(values).sum(axis=0)
    if integral and low >= -128 and high <= 127:
        scale = 1.0
    else:
        scale = float(np.float32(max(-low / 128, high / 127)))
    if not np.finfo(np.float32).smallest_subnormal <= scale <= np.finfo(np.float32).max / 128:
        return None, None
    variance = np.maximum(squares / len(rows) - np.square(sums / len(rows)), 0)
    return scale, 0.01 * np.sqrt(variance)


def load_feature_rows(read_rows, rows, width, padded_width, calibration_rows, dtype, scale, *, preencoded=False):
    """Read rows in event order with bounded conversion memory and checked INT8 precision."""
    if scale is not None:
        return encode_edge_rows(read_rows, rows, width, padded_width, scale, preencoded=preencoded), scale

    block_size = max(1, 262_144 // width)
    if dtype == "auto":
        step, tolerance = _training_scale(read_rows, calibration_rows, block_size)
        if step is not None:
            codes = np.zeros((len(rows), padded_width), dtype=np.int8)
            for start in range(0, len(rows), block_size):
                block = slice(start, start + block_size)
                values = read_rows(rows[block]).astype(np.float32, copy=False)
                quantized = np.rint(values.astype(np.float64) / step)
                if not np.isfinite(quantized).all() or quantized.min() < -128 or quantized.max() > 127:
                    break
                restored = quantized.astype(np.float32) * np.float32(step)
                if np.any(np.abs(restored.astype(np.float64) - values) > tolerance):
                    break
                codes[block, :width] = quantized
            else:
                return codes, step
            del codes

    values = np.zeros((len(rows), padded_width), dtype=np.float32)
    for start in range(0, len(rows), block_size):
        block = slice(start, start + block_size)
        values[block, :width] = read_rows(rows[block])
    return values, None

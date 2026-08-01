"""
calculi/reductions.py
~~~~~~~~~~~~~~~~~~~~~
Reduction operations with full broadcasting support.
"""
import math
import itertools
import calculi.core as _core
from calculi.core import CalculiArray, _is_scalar, _compute_strides


def _normalize_axis(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        return (axis % ndim,)
    return tuple(a % ndim for a in axis)


def _reduce_along_axis(data, shape, strides, axis, fn):
    """Reduce data along one axis, returning (new_data, new_shape, new_strides)."""
    axis = axis if isinstance(axis, (list, tuple)) else (axis,)
    shape = list(shape)
    strides = list(strides)
    data = list(data)

    for ax in sorted(axis, reverse=True):
        dim = shape[ax]
        step = strides[ax] * dim
        new_data = []
        for base in range(0, len(data), step):
            chunk = data[base:base + step]
            # Elements at stride: chunk[0], chunk[strides[ax]], chunk[2*strides[ax]], ...
            vals = [chunk[i] for i in range(0, step, strides[ax])]
            new_data.append(fn(vals))
        data = new_data
        shape.pop(ax)
        strides.pop(ax)

    return data, tuple(shape), tuple(strides) if strides else ()


def calculi_sum(a, axis=None, keepdims=False):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_sum expects CalculiArray")
    axis_list = _normalize_axis(axis, a.ndim)
    data, shape, strides = _reduce_along_axis(
        a._data, a.shape, a._strides, axis_list, sum
    )
    out = CalculiArray.from_flat(data, shape, a._dtype_name)
    if keepdims and axis_list:
        for ax in sorted(axis_list):
            shape = list(shape)
            shape.insert(ax, 1)
        out = out.reshape(*shape)
    return out


def calculi_mean(a, axis=None, keepdims=False, ddof=0):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_mean expects CalculiArray")
    axis_list = _normalize_axis(axis, a.ndim)
    n = 1
    for ax in axis_list:
        n *= a.shape[ax]
    n -= ddof
    if n <= 0:
        raise ValueError("Degenerate ddof")
    data, shape, strides = _reduce_along_axis(
        a._data, a.shape, a._strides, axis_list, sum
    )
    new_data = [x / n for x in data]
    out = CalculiArray.from_flat(new_data, shape, a._dtype_name)
    if keepdims and axis_list:
        for ax in sorted(axis_list):
            shape = list(shape)
            shape.insert(ax, 1)
        out = out.reshape(*shape)
    return out


def calculi_var(a, axis=None, keepdims=False, ddof=0):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_var expects CalculiArray")
    axis_list = _normalize_axis(axis, a.ndim)
    m = calculi_mean(a, axis=axis, keepdims=True)
    m_data = list(m._data)
    m_shape = m.shape
    m_strides = m._strides
    full_data = a._data[:]
    full_flat = sum((c * s) for c, s in zip(itertools.product(*[range(d) for d in a.shape]), m_strides))
    # Simpler approach
    diff_sq = (a - m) * (a - m)
    return calculi_mean(diff_sq, axis=axis, keepdims=keepdims, ddof=ddof)


def calculi_std(a, axis=None, keepdims=False, ddof=0):
    v = calculi_var(a, axis=axis, keepdims=keepdims, ddof=ddof)
    return v.sqrt()


def calculi_prod(a, axis=None, keepdims=False):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_prod expects CalculiArray")
    axis_list = _normalize_axis(axis, a.ndim)
    data, shape, strides = _reduce_along_axis(
        a._data, a.shape, a._strides, axis_list,
        lambda vals: math.prod(vals)
    )
    out = CalculiArray.from_flat(data, shape, a._dtype_name)
    if keepdims and axis_list:
        for ax in sorted(axis_list):
            shape = list(shape)
            shape.insert(ax, 1)
        out = out.reshape(*shape)
    return out


def calculi_min(a, axis=None, keepdims=False):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_min expects CalculiArray")
    axis_list = _normalize_axis(axis, a.ndim)
    data, shape, strides = _reduce_along_axis(
        a._data, a.shape, a._strides, axis_list,
        lambda vals: min(vals)
    )
    out = CalculiArray.from_flat(data, shape, a._dtype_name)
    if keepdims and axis_list:
        for ax in sorted(axis_list):
            shape = list(shape)
            shape.insert(ax, 1)
        out = out.reshape(*shape)
    return out


def calculi_max(a, axis=None, keepdims=False):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_max expects CalculiArray")
    axis_list = _normalize_axis(axis, a.ndim)
    data, shape, strides = _reduce_along_axis(
        a._data, a.shape, a._strides, axis_list,
        lambda vals: max(vals)
    )
    out = CalculiArray.from_flat(data, shape, a._dtype_name)
    if keepdims and axis_list:
        for ax in sorted(axis_list):
            shape = list(shape)
            shape.insert(ax, 1)
        out = out.reshape(*shape)
    return out


def _arg_helper(a, axis, fn):
    axis = axis % a.ndim
    data = list(a._data)
    shape = list(a.shape)
    strides = list(a._strides)
    dim = shape[axis]
    step = strides[axis]
    orig_size = len(data)

    if axis == a.ndim - 1:
        # Fast path: contiguous reduce
        out = []
        for base in range(0, orig_size, dim * step):
            chunk = data[base:base + dim * step]
            vals = [chunk[i] for i in range(0, len(chunk), step)]
            out.append(fn(vals))
        new_shape = shape[:-1] if len(shape) > 1 else [1]
        return out, tuple(new_shape)
    else:
        # General case: use itertools over all but last axis
        other_shape = shape[:axis] + shape[axis+1:]
        out = []
        for combo in itertools.product(*[range(d) for d in other_shape]):
            vals = []
            for i in range(dim):
                idx = list(combo)
                idx.insert(axis, i)
                fi = sum(c * s for c, s in zip(idx, strides))
                vals.append(data[fi])
            out.append(fn(vals))
        return out, tuple(other_shape)


def calculi_argmin(a, axis=None):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_argmin expects CalculiArray")
    if axis is None:
        flat_min = min(a._data)
        return CalculiArray([a._data.index(flat_min)], dtype="int64")
    vals, shape = _arg_helper(a, axis, min)
    return CalculiArray.from_flat(vals, shape, "int64")


def calculi_argmax(a, axis=None):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_argmax expects CalculiArray")
    if axis is None:
        flat_max = max(a._data)
        return CalculiArray([a._data.index(flat_max)], dtype="int64")
    vals, shape = _arg_helper(a, axis, max)
    return CalculiArray.from_flat(vals, shape, "int64")


def cumsum(a, axis=None):
    if not isinstance(a, CalculiArray):
        raise TypeError("cumsum expects CalculiArray")
    if axis is None:
        out = list(a._data)
        for i in range(1, len(out)):
            out[i] += out[i-1]
        return CalculiArray.from_flat(out, a.shape, a._dtype_name)
    axis = axis % a.ndim
    data = list(a._data)
    shape = list(a.shape)
    strides = list(a._strides)
    dim = shape[axis]
    # Walk elements in C order
    combos = list(itertools.product(*[range(d) for d in shape]))
    out = list(data)
    for combo in combos:
        fi = sum(c * s for c, s in zip(combo, strides))
        if combo[axis] == 0:
            continue
        prev = list(combo)
        prev[axis] -= 1
        pfi = sum(c * s for c, s in zip(prev, strides))
        out[fi] = out[pfi] + out[fi]
    return CalculiArray.from_flat(out, a.shape, a._dtype_name)


def cumprod(a, axis=None):
    if not isinstance(a, CalculiArray):
        raise TypeError("cumprod expects CalculiArray")
    if axis is None:
        out = list(a._data)
        for i in range(1, len(out)):
            out[i] *= out[i-1]
        return CalculiArray.from_flat(out, a.shape, a._dtype_name)
    axis = axis % a.ndim
    data = list(a._data)
    shape = list(a.shape)
    strides = list(a._strides)
    combos = list(itertools.product(*[range(d) for d in shape]))
    out = list(data)
    for combo in combos:
        fi = sum(c * s for c, s in zip(combo, strides))
        if combo[axis] == 0:
            continue
        prev = list(combo)
        prev[axis] -= 1
        pfi = sum(c * s for c, s in zip(prev, strides))
        out[fi] = out[pfi] * out[fi]
    return CalculiArray.from_flat(out, a.shape, a._dtype_name)


# ---------------------------------------------------------------------------
# Bind reduction methods onto CalculiArray
# ---------------------------------------------------------------------------
import calculi.core as _core_mod
_CA = _core_mod.CalculiArray

_CA.sum = lambda self, axis=None, keepdims=False: calculi_sum(self, axis=axis, keepdims=keepdims)
_CA.mean = lambda self, axis=None, keepdims=False, ddof=0: calculi_mean(self, axis=axis, keepdims=keepdims, ddof=ddof)
_CA.prod = lambda self, axis=None, keepdims=False: calculi_prod(self, axis=axis, keepdims=keepdims)
_CA.min = lambda self, axis=None, keepdims=False: calculi_min(self, axis=axis, keepdims=keepdims)
_CA.max = lambda self, axis=None, keepdims=False: calculi_max(self, axis=axis, keepdims=keepdims)
_CA.std = lambda self, axis=None, keepdims=False, ddof=0: calculi_std(self, axis=axis, keepdims=keepdims, ddof=ddof)
_CA.var = lambda self, axis=None, keepdims=False, ddof=0: calculi_var(self, axis=axis, keepdims=keepdims, ddof=ddof)
_CA.argmin = lambda self, axis=None: calculi_argmin(self, axis=axis)
_CA.argmax = lambda self, axis=None: calculi_argmax(self, axis=axis)
_CA.cumsum = lambda self, axis=None: cumsum(self, axis=axis)
_CA.cumprod = lambda self, axis=None: cumprod(self, axis=axis)

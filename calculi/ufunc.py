"""
calculi/ufunc.py
~~~~~~~~~~~~~~~~
Universal functions and operator overloading for CalculiArray.
Implements broadcasting arithmetic and all standard trigonometry/log/exp ops.
"""
import math
import itertools
import calculi.core as _core
from calculi.core import CalculiArray, _is_scalar, _compute_strides


# ---------------------------------------------------------------------------
# Broadcasting helpers
# ---------------------------------------------------------------------------

def _broadcast_shapes(shape_a, shape_b):
    """Return (out_shape, strides_in_a, strides_in_b) for two broadcast shapes."""
    a = list(shape_a)
    b = list(shape_b)
    while len(a) < len(b):
        a.insert(0, 1)
    while len(b) < len(a):
        b.insert(0, 1)
    out_shape = tuple(
        da if da == db else
        (da if db == 1 else db)
        if (da == db or da == 1 or db == 1) else
        (_raise_broadcast(shape_a, shape_b))
        for da, db in zip(a, b)
    )
    if None in out_shape:
        raise ValueError(f"cannot broadcast shapes {shape_a} and {shape_b}")
    return out_shape


def _raise_broadcast(a, b):
    raise ValueError(f"cannot broadcast shapes {a} and {b}")


def _flat_index(idx_tuple, strides):
    flat = 0
    for i, s in zip(idx_tuple, strides):
        flat += i * s
    return flat


# ---------------------------------------------------------------------------
# Binary ops
# ---------------------------------------------------------------------------

def _binary_op(a, b, fn, out_dtype=None):
    """Apply fn(a_scalar, b_scalar) across a, b with broadcasting."""
    if _is_scalar(a) and _is_scalar(b):
        return CalculiArray([fn(a, b)], dtype=out_dtype)

    if _is_scalar(a) and isinstance(b, CalculiArray):
        out_shape = b.shape
        dtype = out_dtype or b._dtype_name
        combos = list(itertools.product(*[range(d) for d in out_shape]))
        out = [fn(a, b._data[_flat_index(c, b._strides)]) for c in combos]
        return CalculiArray.from_flat(out, out_shape, dtype)

    if isinstance(a, CalculiArray) and _is_scalar(b):
        out_shape = a.shape
        dtype = out_dtype or a._dtype_name
        combos = list(itertools.product(*[range(d) for d in out_shape]))
        out = [fn(a._data[_flat_index(c, a._strides)], b) for c in combos]
        return CalculiArray.from_flat(out, out_shape, dtype)

    if isinstance(a, CalculiArray) and isinstance(b, CalculiArray):
        out_shape = _broadcast_shapes(a.shape, b.shape)
        dtype = out_dtype or a._dtype_name
        combos = list(itertools.product(*[range(d) for d in out_shape]))
        out = [
            fn(
                a._data[_flat_index(c, a._strides)],
                b._data[_flat_index(c, b._strides)],
            )
            for c in combos
        ]
        return CalculiArray.from_flat(out, out_shape, dtype)

    raise TypeError(f"Unsupported types: {type(a)} {type(b)}")


# Specific binary ops --------------------------------------------------------

def calculi_add(a, b):
    return _binary_op(a, b, lambda x, y: x + y)

def calculi_sub(a, b):
    return _binary_op(a, b, lambda x, y: x - y)

def calculi_mul(a, b):
    return _binary_op(a, b, lambda x, y: x * y)

def calculi_div(a, b):
    return _binary_op(a, b, lambda x, y: x / y)

def calculi_floordiv(a, b):
    return _binary_op(a, b, lambda x, y: x // y)

def calculi_mod(a, b):
    return _binary_op(a, b, lambda x, y: x % y)

def calculi_pow(a, b):
    return _binary_op(a, b, lambda x, y: x ** y)

def calculi_eq(a, b):
    return _binary_op(a, b, lambda x, y: x == y, out_dtype="bool")

def calculi_ne(a, b):
    return _binary_op(a, b, lambda x, y: x != y, out_dtype="bool")

def calculi_lt(a, b):
    return _binary_op(a, b, lambda x, y: x < y, out_dtype="bool")

def calculi_le(a, b):
    return _binary_op(a, b, lambda x, y: x <= y, out_dtype="bool")

def calculi_gt(a, b):
    return _binary_op(a, b, lambda x, y: x > y, out_dtype="bool")

def calculi_ge(a, b):
    return _binary_op(a, b, lambda x, y: x >= y, out_dtype="bool")

def calculi_neg(a):
    if not isinstance(a, CalculiArray):
        raise TypeError("calculi_neg expects CalculiArray")
    return CalculiArray.from_flat([-x for x in a._data], a.shape, a._dtype_name)

def calculi_pos(a):
    return a.copy()


# ---------------------------------------------------------------------------
# Unary ufuncs
# ---------------------------------------------------------------------------

def _unary(a, fn):
    if not isinstance(a, CalculiArray):
        raise TypeError("_unary expects CalculiArray")
    return CalculiArray.from_flat([fn(x) for x in a._data], a.shape, a._dtype_name)


def calculi_abs_func(a):
    def f(x):
        if isinstance(x, bool):
            return x
        return abs(x) if not isinstance(x, complex) else abs(x)
    return _unary(a, f)

def calculi_sqrt(a):
    def f(x):
        if isinstance(x, complex):
            return math.sqrt(x.real * x.real + x.imag * x.imag)
        return math.sqrt(x) if not isinstance(x, bool) else x
    return _unary(a, f)

def calculi_exp(a):
    def f(x):
        if isinstance(x, complex):
            return cmath.exp(x)
        return math.exp(x) if not isinstance(x, bool) else x
    return _unary(a, f)

def calculi_log(a):
    def f(x):
        if isinstance(x, complex):
            return cmath.log(x)
        return math.log(x) if not isinstance(x, bool) else 0.0
    return _unary(a, f)

def calculi_sin(a):
    return _unary(a, math.sin)

def calculi_cos(a):
    return _unary(a, math.cos)

def calculi_tan(a):
    return _unary(a, math.tan)

def calculi_floor(a):
    def f(x):
        if isinstance(x, bool):
            return x
        return math.floor(x)
    return _unary(a, f)

def calculi_ceil(a):
    def f(x):
        if isinstance(x, bool):
            return x
        return math.ceil(x)
    return _unary(a, f)

def calculi_round(a):
    def f(x):
        if isinstance(x, bool):
            return x
        return round(x)
    return _unary(a, f)

def calculi_sign(a):
    def f(x):
        if isinstance(x, bool):
            return 1 if x else 0
        if x > 0: return 1
        if x < 0: return -1
        return 0
    return _unary(a, f)

def calculi_relu(a):
    def f(x):
        return x if (not isinstance(x, bool) and x > 0) else 0.0
    return _unary(a, f)

def calculi_sigmoid(a):
    def f(x):
        if isinstance(x, bool):
            return 1.0 if x else 0.0
        return 1.0 / (1.0 + math.exp(-x))
    return _unary(a, f)

def calculi_tanh(a):
    return _unary(a, math.tanh)

def calculi_arctan(a):
    return _unary(a, math.atan)

def calculi_arcsin(a):
    return _unary(a, math.asin)

def calculi_arccos(a):
    return _unary(a, math.acos)

def calculi_sinh(a):
    return _unary(a, math.sinh)

def calculi_cosh(a):
    return _unary(a, math.cosh)

def calculi_tanh(a):
    return _unary(a, math.tanh)


import cmath  # for complex exp/log in ufuncs

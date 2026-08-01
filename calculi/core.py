"""
calculi/core.py
~~~~~~~~~~~~~~~
Core CalculiArray class and dtype system.

Pure-Python n-dimensional array stored as a flat list in C (row-major) order.
No NumPy, SciPy, or any external numerical library — only the Python standard library.
"""

from collections import namedtuple

# ---------------------------------------------------------------------------
# DType system
# ---------------------------------------------------------------------------

_DTYPES = {
    "float64":  dict(pytype=float,   bits=64, is_float=True,  is_complex=False, is_int=False, is_bool=False, default=0.0),
    "float32":  dict(pytype=float,   bits=32, is_float=True,  is_complex=False, is_int=False, is_bool=False, default=0.0),
    "int64":    dict(pytype=int,     bits=64, is_float=False, is_complex=False, is_int=True,  is_bool=False, default=0),
    "int32":    dict(pytype=int,     bits=32, is_float=False, is_complex=False, is_int=True,  is_bool=False, default=0),
    "bool":     dict(pytype=bool,    bits=8,  is_float=False, is_complex=False, is_int=False, is_bool=True,  default=False),
    "complex128": dict(pytype=complex, bits=128, is_float=False, is_complex=True, is_int=False, is_bool=False, default=0.0 + 0.0j),
}

DType = namedtuple("DType", ["name", "pytype", "bits", "is_float", "is_complex", "is_int", "is_bool"])

def _make_dtype(name, info):
    return DType(name, info["pytype"], info["bits"], info["is_float"],
                 info["is_complex"], info["is_int"], info["is_bool"])

dtypes = {name: _make_dtype(name, info) for name, info in _DTYPES.items()}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flatten_nested(data):
    """Turn nested lists into (flat_list, shape)."""
    if not isinstance(data, list):
        return [data], ()
    if len(data) == 0:
        return [], (0,)
    # Check if leaf (all non-list)
    if not any(isinstance(x, list) for x in data):
        return list(data), (len(data),)
    flat = []
    shapes = []
    for item in data:
        sub_flat, sub_shape = _flatten_nested(item)
        flat.extend(sub_flat)
        shapes.append(sub_shape)
    # Verify uniform shape
    if len(set(shapes)) > 1:
        raise ValueError("Inconsistent sub-shapes in nested list")
    return flat, (len(data),) + shapes[0]

def _infer_dtype(data_flat):
    """Infer the best dtype from flat Python list."""
    if not data_flat:
        return "float64"
    sample = data_flat[0]
    if isinstance(sample, bool) or sample is True or sample is False:
        return "bool"
    if isinstance(sample, complex):
        return "complex128"
    if isinstance(sample, int):
        return "int64"
    if isinstance(sample, float):
        return "float64"
    return "float64"

def _compute_strides(shape):
    """C-order strides for a given shape."""
    strides = [1]
    for s in reversed(shape[1:]):
        strides.insert(0, strides[0] * s)
    return tuple(strides)

def _normalize_index(idx, size):
    """Normalize a Python int or slice to (start, stop, step, is_slice)."""
    if isinstance(idx, int):
        if idx < 0:
            idx += size
        if idx < 0 or idx >= size:
            raise IndexError(f"index {idx} out of bounds for axis of size {size}")
        return idx, None
    elif isinstance(idx, slice):
        start, stop, step = idx.indices(size)
        return (start, stop, step), True
    else:
        raise TypeError(f"indices must be integers or slices, not {type(idx).__name__}")

# ---------------------------------------------------------------------------
# CalculiArray
# ---------------------------------------------------------------------------

class CalculiArray:
    """Pure-Python n-dimensional array stored as a flat list (C-order)."""

    __slots__ = ("_data", "_shape", "_strides", "_dtype_name")

    def __init__(self, data=None, dtype=None, shape=None, _data_flat=None):
        """
        Construct from:
          - CalculiArray  → copy
          - nested list    → flatten
          - (flat_list, shape, dtype_name) → internal
        """
        if isinstance(data, CalculiArray):
            self._data = list(data._data)
            self._shape = tuple(data._shape)
            self._strides = tuple(data._strides)
            self._dtype_name = data._dtype_name
            return

        if _data_flat is not None:
            # internal path: caller already flattened
            self._data = list(_data_flat)
            self._shape = tuple(shape)
            self._strides = _compute_strides(self._shape)
            self._dtype_name = dtype
            return

        if data is None:
            raise ValueError("data must not be None")

        flat, shape = _flatten_nested(data)
        if dtype is None:
            dtype = _infer_dtype(flat)
        else:
            dtype = dtype
        self._data = flat
        self._shape = tuple(shape)
        self._strides = _compute_strides(self._shape)
        self._dtype_name = dtype

    # ---- dtype property ----
    @property
    def dtype(self):
        info = _DTYPES[self._dtype_name]
        return DType(self._dtype_name, info["pytype"], info["bits"],
                     info["is_float"], info["is_complex"], info["is_int"], info["is_bool"])

    # ---- shape / ndim / size ----
    @property
    def shape(self):
        return self._shape

    @shape.setter
    def shape(self, val):
        self._shape = tuple(val)

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        sz = 1
        for s in self._shape:
            sz *= s
        return sz

    # ---- internal item access ----
    def _flat_index(self, idx_tuple):
        flat = 0
        for i, s in zip(idx_tuple, self._strides):
            flat += i * s
        return flat

    def _get(self, idx_tuple):
        return self._data[self._flat_index(idx_tuple)]

    def _set(self, idx_tuple, val):
        self._data[self._flat_index(idx_tuple)] = val

    # ---- reshape / flatten / copy / T ----
    def reshape(self, *new_shape):
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = tuple(new_shape[0])
        new_size = 1
        neg = None
        for i, s in enumerate(new_shape):
            if s == -1:
                if neg is not None:
                    raise ValueError("can only specify one unknown dimension")
                neg = i
            else:
                new_size *= s
        if neg is not None:
            inferred = self.size // new_size
            if new_size * inferred != self.size:
                raise ValueError("cannot reshape")
            new_shape = list(new_shape)
            new_shape[neg] = inferred
            new_shape = tuple(new_shape)
        if new_size != self.size:
            raise ValueError(f"cannot reshape array of size {self.size} into shape {new_shape}")
        return CalculiArray(_data_flat=self._data, shape=new_shape, dtype=self._dtype_name)

    def flatten(self):
        return self.reshape(self.size)

    @property
    def T(self):
        if self.ndim < 2:
            return self.copy()
        return self.transpose()

    def transpose(self, *axes):
        if not axes:
            axes = tuple(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        if set(axes) != set(range(self.ndim)):
            raise ValueError(f"invalid axes {axes} for ndim={self.ndim}")
        inv = [0] * self.ndim
        for i, a in enumerate(axes):
            inv[a] = i
        new_shape = tuple(self._shape[a] for a in axes)
        new_strides = tuple(self._strides[a] for a in axes)
        # Build transposed flat array
        result = CalculiArray(zeros(new_shape, dtype=self._dtype_name))
        it = [0] * self.ndim
        def _recurse(d):
            if d == self.ndim:
                src_idx = tuple(it[inv[a]] for a in range(self.ndim))
                dst_idx = tuple(it)
                result._set(dst_idx, self._get(src_idx))
                return
            for i in range(self._shape[axes[d]]):
                it[d] = i
                _recurse(d + 1)
        _recurse(0)
        return result

    def copy(self):
        return CalculiArray(_data_flat=list(self._data), shape=self._shape, dtype=self._dtype_name)

    # ---- item access ----
    def __getitem__(self, key):
        from calculi.indexing import getitem
        return getitem(self, key)

    def __setitem__(self, key, value):
        from calculi.indexing import setitem
        setitem(self, key, value)

    def __iter__(self):
        for i in range(self._shape[0]):
            yield self[i]

    def __len__(self):
        return self._shape[0]

    # ---- repr / str ----
    def __repr__(self):
        if self.ndim == 0:
            return f"CalculiArray((), {self._dtype_name})\n{self._data[0]}"
        lines = [f"CalculiArray({self._shape}, {self._dtype_name})"]
        if self.size == 0:
            lines.append("[]")
            return "\n".join(lines)
        # Truncate display
        MAX_DISPLAY = 6
        flat = self._data

        def _format_slice(start, stop):
            return ", ".join(repr(flat[i]) for i in range(start, stop))

        if self.ndim == 1:
            if self.size <= MAX_DISPLAY:
                lines.append(f"[{_format_slice(0, self.size)}]")
            else:
                lines.append(f"[{_format_slice(0, 3)}, ..., {_format_slice(self.size-3, self.size)}]")
        else:
            max_rows = 3
            inner_size = 1
            for s in self._shape[1:]:
                inner_size *= s
            rows_to_show = min(max_rows, self._shape[0])
            for r in range(rows_to_show):
                row_start = r * inner_size
                row_end = row_start + inner_size
                row_str = _format_slice(row_start, row_end)
                if inner_size > 8:
                    parts = row_str.split(", ")
                    row_str = ", ".join(parts[:3]) + ", ..., " + ", ".join(parts[-2:])
                prefix = " " if r == 0 else " "
                lines.append(f"[{row_str}]")
            if self._shape[0] > max_rows:
                lines.append("...")
        return "\n".join(lines)

    def __str__(self):
        return self.__repr__()

    # ---- comparison ----
    def __eq__(self, other):
        from calculi.ufunc import calculi_eq
        return calculi_eq(self, other)

    def __ne__(self, other):
        from calculi.ufunc import calculi_ne
        return calculi_ne(self, other)

    # ---- arithmetic operators (delegated to ufunc) ----
    def __add__(self, other):
        from calculi.ufunc import calculi_add
        return calculi_add(self, other)

    def __radd__(self, other):
        from calculi.ufunc import calculi_add
        return calculi_add(other, self)

    def __mul__(self, other):
        from calculi.ufunc import calculi_mul
        return calculi_mul(self, other)

    def __rmul__(self, other):
        from calculi.ufunc import calculi_mul
        return calculi_mul(other, self)

    def __sub__(self, other):
        from calculi.ufunc import calculi_sub
        return calculi_sub(self, other)

    def __rsub__(self, other):
        from calculi.ufunc import calculi_sub
        return calculi_sub(other, self)

    def __truediv__(self, other):
        from calculi.ufunc import calculi_div
        return calculi_div(self, other)

    def __rtruediv__(self, other):
        from calculi.ufunc import calculi_div
        return calculi_div(other, self)

    def __floordiv__(self, other):
        from calculi.ufunc import calculi_floordiv
        return calculi_floordiv(self, other)

    def __mod__(self, other):
        from calculi.ufunc import calculi_mod
        return calculi_mod(self, other)

    def __pow__(self, other):
        from calculi.ufunc import calculi_pow
        return calculi_pow(self, other)

    def __rpow__(self, other):
        from calculi.ufunc import calculi_pow
        return calculi_pow(other, self)

    def __neg__(self):
        from calculi.ufunc import calculi_neg
        return calculi_neg(self)

    def __pos__(self):
        return self.copy()

    # ---- ufunc methods ----
    def sqrt(self):
        from calculi.ufunc import calculi_sqrt
        return calculi_sqrt(self)

    def exp(self):
        from calculi.ufunc import calculi_exp
        return calculi_exp(self)

    def log(self):
        from calculi.ufunc import calculi_log
        return calculi_log(self)

    def sin(self):
        from calculi.ufunc import calculi_sin
        return calculi_sin(self)

    def cos(self):
        from calculi.ufunc import calculi_cos
        return calculi_cos(self)

    def tan(self):
        from calculi.ufunc import calculi_tan
        return calculi_tan(self)

    def abs(self):
        from calculi.ufunc import calculi_abs_func
        return calculi_abs_func(self)

    def floor(self):
        from calculi.ufunc import calculi_floor
        return calculi_floor(self)

    def ceil(self):
        from calculi.ufunc import calculi_ceil
        return calculi_ceil(self)

    def round(self):
        from calculi.ufunc import calculi_round
        return calculi_round(self)

    def relu(self):
        from calculi.ufunc import calculi_relu
        return calculi_relu(self)

    def sigmoid(self):
        from calculi.ufunc import calculi_sigmoid
        return calculi_sigmoid(self)

    def tanh(self):
        from calculi.ufunc import calculi_tanh
        return calculi_tanh(self)

    # ---- reduction methods ----
    def sum(self, axis=None, keepdims=False):
        from calculi.reductions import calculi_sum
        return calculi_sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
        from calculi.reductions import calculi_mean
        return calculi_mean(self, axis=axis, keepdims=keepdims)

    def prod(self, axis=None, keepdims=False):
        from calculi.reductions import calculi_prod
        return calculi_prod(self, axis=axis, keepdims=keepdims)

    def min(self, axis=None, keepdims=False):
        from calculi.reductions import calculi_min
        return calculi_min(self, axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims=False):
        from calculi.reductions import calculi_max
        return calculi_max(self, axis=axis, keepdims=keepdims)

    def argmin(self, axis=None):
        from calculi.reductions import calculi_argmin
        return calculi_argmin(self, axis=axis)

    def argmax(self, axis=None):
        from calculi.reductions import calculi_argmax
        return calculi_argmax(self, axis=axis)

    def std(self, axis=None, ddof=0, keepdims=False):
        from calculi.reductions import calculi_std
        return calculi_std(self, axis=axis, ddof=ddof, keepdims=keepdims)

    def var(self, axis=None, ddof=0, keepdims=False):
        from calculi.reductions import calculi_var
        return calculi_var(self, axis=axis, ddof=ddof, keepdims=keepdims)

    def cumsum(self, axis=None):
        from calculi.reductions import cumsum
        return cumsum(self, axis=axis)

    # ---- class constructors ----
    @classmethod
    def zeros(cls, shape, dtype="float64"):
        if isinstance(shape, int):
            shape = (shape,)
        sz = 1
        for s in shape:
            sz *= s
        info = _DTYPES[dtype]
        return cls(_data_flat=[info["default"]] * sz, shape=shape, dtype=dtype)

    @classmethod
    def ones(cls, shape, dtype="float64"):
        if isinstance(shape, int):
            shape = (shape,)
        sz = 1
        for s in shape:
            sz *= s
        info = _DTYPES[dtype]
        py = info["pytype"]
        fill = py(1)
        return cls(_data_flat=[fill] * sz, shape=shape, dtype=dtype)

    @classmethod
    def empty(cls, shape, dtype="float64"):
        if isinstance(shape, int):
            shape = (shape,)
        sz = 1
        for s in shape:
            sz *= s
        info = _DTYPES[dtype]
        return cls(_data_flat=[info["default"]] * sz, shape=shape, dtype=dtype)

    @classmethod
    def arange(cls, start, stop=None, step=1, dtype="int64"):
        if stop is None:
            stop = start
            start = 0
        result = []
        i = start
        while i < stop if step > 0 else i > stop:
            result.append(i)
            i += step
        info = _DTYPES[dtype]
        py = info["pytype"]
        result = [py(x) for x in result]
        return cls(_data_flat=result, shape=(len(result),), dtype=dtype)

    @classmethod
    def eye(cls, n, dtype="float64"):
        result = []
        info = _DTYPES[dtype]
        py = info["pytype"]
        for i in range(n):
            for j in range(n):
                result.append(py(1) if i == j else py(0))
        return cls(_data_flat=result, shape=(n, n), dtype=dtype)

    @classmethod
    def from_flat(cls, data_flat, shape, dtype_str):
        return cls(_data_flat=list(data_flat), shape=shape, dtype=dtype_str)

    @classmethod
    def from_buffer(cls, buf, shape, dtype_str):
        """Create from an iterable of ints (e.g. byte buffer decoded as ints)."""
        info = _DTYPES[dtype_str]
        py = info["pytype"]
        data = [py(x) for x in buf]
        return cls(_data_flat=data, shape=shape, dtype=dtype_str)

"""
calculi/indexing.py
~~~~~~~~~~~~~~~~~~~
Advanced indexing: slices, ellipsis, newaxis, boolean masks, fancy integer indexing.
"""

import math


def _normalize_slice(s, size):
    """Convert a Python slice to (start, stop, step) using .indices()."""
    start, stop, step = s.indices(size)
    return start, stop, step


def _expand_slices_to_indices(shape, slices):
    """
    Given a shape tuple and a normalized per-axis index spec,
    return a list of index-lists (one per axis) covering the full output.
    Each axis spec is one of:
      - int
      - slice (normalized to start, stop, step)
      - list of ints (fancy index)
      - CalculiArray of ints or bools (fancy / mask)
    Also returns new_shape tuple.
    """
    from calculi.core import CalculiArray

    new_shape = []
    index_lists = []   # one list per axis

    for axis, (s, size) in enumerate(zip(slices, shape)):
        if isinstance(s, int):
            if s < 0:
                s += size
            index_lists.append([s])
        elif isinstance(s, slice):
            start, stop, step = s.indices(size)
            indices = list(range(start, stop, step))
            index_lists.append(indices)
            new_shape.append(len(indices))
        elif isinstance(s, CalculiArray):
            # Could be int array (fancy) or bool array (mask)
            if s.dtype.is_bool:
                if s.ndim != 1 or s.shape[0] != size:
                    raise ValueError(
                        f"boolean mask on axis {axis} has shape {s.shape} "
                        f"but axis size is {size}"
                    )
                indices = [i for i, v in enumerate(s._data) if v]
                index_lists.append(indices)
                new_shape.append(len(indices))
            else:
                # fancy integer indexing
                ints = [int(v) for v in s._data]
                for v in ints:
                    if not isinstance(v, int) or v < 0 or v >= size:
                        raise IndexError(
                            f"fancy index value {v} out of bounds for axis {axis} of size {size}"
                        )
                index_lists.append(ints)
                new_shape.append(len(ints))
        elif isinstance(s, (list, tuple)):
            lst = list(s)
            if all(isinstance(v, bool) for v in lst):
                indices = [i for i, v in enumerate(lst) if v]
                index_lists.append(indices)
                new_shape.append(len(indices))
            else:
                ints = [int(v) for v in lst]
                for v in ints:
                    if v < 0:
                        v += size
                    if v < 0 or v >= size:
                        raise IndexError(f"index {v} out of bounds for axis {axis}")
                index_lists.append(ints)
                new_shape.append(len(ints))
        else:
            raise TypeError(f"invalid index type {type(s).__name__} on axis {axis}")

    return index_lists, tuple(new_shape)


def _compute_flat_index(idx_tuple, strides):
    flat = 0
    for i, s in zip(idx_tuple, strides):
        flat += i * s
    return flat


def getitem(arr, key):
    """Dispatch __getitem__ for CalculiArray."""
    nd = arr.ndim

    if isinstance(key, tuple):
        keys = key
    else:
        keys = (key,)

    # Handle ellipsis and newaxis
    expanded = []
    has_ellipsis = False
    for k in keys:
        if k is Ellipsis:
            has_ellipsis = True
            expanded.extend([slice(None)] * (nd - len(keys) + 1))
        elif k is None:
            expanded.append(None)   # newaxis sentinel
        else:
            expanded.append(k)

    if not has_ellipsis:
        # check if we need implicit full-slice padding
        n_real = sum(1 for k in expanded if k is not None)
        if n_real < nd:
            # insert full slices for missing leading axes
            tmp = []
            real_idx = 0
            for k in expanded:
                if k is None:
                    tmp.append(None)
                else:
                    if real_idx < nd - n_real:
                        tmp.append(slice(None))
                        real_idx += 1
                    tmp.append(k)
                    real_idx += 1
            expanded = tmp

    # Count non-newaxis keys
    axis_keys = [k for k in expanded if k is not None]
    if len(axis_keys) > nd:
        raise IndexError(f"too many indices for array: array is "
                         f"{nd}-dimensional, but {len(keys)} were indexed")

    # Normalize int/slice specs
    normed = []
    for k, size in zip(axis_keys, arr._shape):
        if isinstance(k, int):
            if k < 0:
                k += size
            if k < 0 or k >= size:
                raise IndexError(f"index {k} out of bounds for axis of size {size}")
            normed.append(k)
        elif isinstance(k, slice):
            normed.append(k)
        else:
            raise TypeError(f"indices must be integers or slices, not {type(k).__name__}")

    # Separate int axes vs slice/mask axes
    int_axes = [i for i, k in enumerate(normed) if isinstance(k, int)]
    slice_axes = [i for i, k in enumerate(normed) if isinstance(k, slice)]

    if not slice_axes:
        # All-int → scalar
        idx = tuple(normed)
        return arr._get(idx)

    # Build per-axis index lists
    slices_full = []
    for i, k in enumerate(normed):
        if isinstance(k, int):
            slices_full.append(k)
        elif isinstance(k, slice):
            start, stop, step = k.indices(arr._shape[i])
            slices_full.append(list(range(start, stop, step)))
        else:
            from calculi.core import CalculiArray as CA
            if k.dtype.is_bool:
                indices = [j for j, v in enumerate(k._data) if v]
                slices_full.append(indices)
            else:
                slices_full.append([int(v) for v in k._data])

    # Cartesian product of all index lists
    def _cartesian_product(lists):
        if not lists:
            return [()]
        result = [()]
        for lst in lists:
            result = [r + (x,) for r in result for x in lst]
        return result

    combos = _cartesian_product(slices_full)

    # New shape
    out_shape = tuple(len(s) if isinstance(s, list) else 1 for s in slices_full)

    from calculi.core import CalculiArray
    out_flat = [arr._get(tuple(
        (idx_list[i] if isinstance(idx_list, list) else idx_list)
        for i, idx_list in enumerate(slices_full)
    )) for idx_list in combos]

    # Actually combos already contain tuples of ints
    out_flat = [arr._get(c) for c in combos]

    # Strip length-1 axes from shape
    stripped_shape = tuple(s for s in out_shape if s > 1)
    if not stripped_shape:
        return out_flat[0]  # scalar

    return CalculiArray(_data_flat=out_flat, shape=stripped_shape, dtype=arr._dtype_name)


def setitem(arr, key, value):
    """Dispatch __setitem__ for CalculiArray."""
    from calculi.core import CalculiArray

    if isinstance(key, tuple):
        keys = key
    else:
        keys = (key,)

    expanded = []
    has_ellipsis = False
    for k in keys:
        if k is Ellipsis:
            has_ellipsis = True
            expanded.extend([slice(None)] * (arr.ndim - len(keys) + 1))
        else:
            expanded.append(k)

    if not has_ellipsis:
        n_real = sum(1 for k in expanded if k is not None)
        if n_real < arr.ndim:
            tmp = []
            real_idx = 0
            for k in expanded:
                if k is None:
                    tmp.append(None)
                else:
                    if real_idx < arr.ndim - n_real:
                        tmp.append(slice(None))
                        real_idx += 1
                    tmp.append(k)
                    real_idx += 1
            expanded = tmp

    axis_keys = [k for k in expanded if k is not None]
    if len(axis_keys) > arr.ndim:
        raise IndexError("too many indices for array")

    # If all ints → scalar assignment
    if all(isinstance(k, int) for k in axis_keys):
        normed = []
        for k, size in zip(axis_keys, arr._shape):
            if k < 0:
                k += size
            normed.append(k)
        if isinstance(value, CalculiArray) and value.ndim == 0:
            arr._set(tuple(normed), value._data[0])
        else:
            arr._set(tuple(normed), value)
        return

    # Build slice lists per axis
    slices_full = []
    for i, k in enumerate(axis_keys):
        size = arr._shape[i]
        if isinstance(k, int):
            v = k if k >= 0 else k + size
            slices_full.append([v])
        elif isinstance(k, slice):
            start, stop, step = k.indices(size)
            slices_full.append(list(range(start, stop, step)))
        else:
            from calculi.core import CalculiArray as CA
            if isinstance(k, CA) and k.dtype.is_bool:
                slices_full.append([j for j, v in enumerate(k._data) if v])
            else:
                slices_full.append([int(x) for x in k._data])

    def _cartesian_product(lists):
        if not lists:
            return [()]
        result = [()]
        for lst in lists:
            result = [r + (x,) for r in result for x in lst]
        return result

    combos = _cartesian_product(slices_full)

    if isinstance(value, CalculiArray):
        val_data = value._data
        if len(val_data) != len(combos):
            raise ValueError(
                f"shape mismatch: {len(val_data)} values but {len(combos)} indices"
            )
        for combo, v in zip(combos, val_data):
            arr._set(combo, v)
    elif isinstance(value, (int, float, bool, complex)):
        for combo in combos:
            arr._set(combo, value)
    else:
        for combo, v in zip(combos, value):
            arr._set(combo, v)

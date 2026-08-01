"""
calculi/memory_pool.py
~~~~~~~~~~~~~~~~~~~~~~
Arena allocator for zero-copy tensor reuse during training.
"""
import ctypes
from calculi.core import CalculiArray


class MemoryPool:
    """Fixed-size arena allocator backed by ctypes."""

    def __init__(self, max_bytes=1 << 20, min_alignment=64):
        self.max_bytes = max_bytes
        self.min_alignment = min_alignment
        self._buf = ctypes.create_string_buffer(max_bytes)
        self._offset = 0
        self._blocks = []

    def allocate(self, numel, dtype="float64"):
        nbytes = numel * 8  # bytes per float64
        # align
        addr = ctypes.addressof(self._buf) + self._offset
        misalign = addr % self.min_alignment
        if misalign:
            nbytes += self.min_alignment - misalign
        if self._offset + nbytes > self.max_bytes:
            raise MemoryError("MemoryPool exhausted")
        ptr = ctypes.cast(self._buf, ctypes.c_void_p).value + self._offset
        arr = CalculiArray._from_ptr(ptr, numel, dtype)
        self._offset += nbytes
        self._blocks.append(arr)
        return arr

    def release(self, arr_ptr):
        if arr_ptr in self._blocks:
            self._blocks.remove(arr_ptr)
        self._offset = 0
        self._blocks = []
        self._buf = ctypes.create_string_buffer(self.max_bytes)

    def reset(self):
        self._offset = 0
        self._blocks = []

    @property
    def free_bytes(self):
        return self.max_bytes - self._offset

    @property
    def used_bytes(self):
        return self._offset

    def __repr__(self):
        return (f"MemoryPool(max={self.max_bytes}B, used={self._offset}B, "
                f"free={self.free_bytes}B, blocks={len(self._blocks)})")


def pooled_array(pool, shape_or_numel, dtype="float64", fill=0.0):
    if isinstance(shape_or_numel, tuple):
        numel = shape_or_numel[0]
        for s in shape_or_numel[1:]:
            numel *= s
    else:
        numel = shape_or_numel
    arr = pool.allocate(numel, dtype)
    if fill != 0.0:
        for i in range(numel):
            arr._data[i] = fill
    return arr


def allocate(pool, numel, dtype="float64"):
    return pool.allocate(numel, dtype)


def release(pool, arr):
    pool.release(arr)

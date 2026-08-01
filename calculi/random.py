"""
calculi/random.py
~~~~~~~~~~~~~~~~~
PCG-XSH-RR pseudo-random number generator. Pure Python — no os.urandom needed.
"""
import os
import math
import calculi.core as _core
from calculi.core import CalculiArray


class _PCGState:
    __slots__ = ("state", "inc")
    def __init__(self, state, inc):
        self.state = state
        self.inc = inc

    def step(self):
        self.state = (self.state * 6364136223846793005 + self.inc) & 0xFFFFFFFFFFFFFFFF
        x = self.state
        x ^= x >> 18          # XSH
        x = (x >> 27) | ((x & 0x7FFFFFF) << 37)
        rot = (self.state >> 59) & 0x1F
        return ((x >> rot) | (x << ((-rot) & 63))) & 0xFFFFFFFFFFFFFFFF


class CalculiRNG:
    """Pure-Python PCG random number generator."""

    def __init__(self, seed=None):
        if seed is None:
            seed = int.from_bytes(os.urandom(8), "little") if hasattr(os, 'urandom') else 42
        initseq = seed & 0xFFFFFFFFFFFFFFFF
        inc = ((seed >> 32) & 0xFFFFFFFF) | 1
        self._state = _PCGState(initseq, inc)

    def step_uint64(self):
        return self._state.step()

    def _draw_flat(self, n, dtype="float64"):
        out = []
        for _ in range(n):
            u = self._state.step() / (1 << 64)
            if dtype == "float64":
                out.append(u)
            elif dtype == "float32":
                out.append(float(u))
            elif dtype == "int64":
                out.append(int(u * (2**63)))
            elif dtype == "int32":
                out.append(int(u * (2**31)) & 0xFFFFFFFF)
            elif dtype == "bool":
                out.append(bool(int(u * 2)))
            else:
                out.append(u)
        return out

    def random(self, size=None):
        if size is None:
            return self._state.step() / (1 << 64)
        n = int(math.prod(size)) if hasattr(size, '__iter__') else int(size)
        data = self._draw_flat(n, "float64")
        if hasattr(size, '__iter__') and len(size) > 1:
            return CalculiArray.from_flat(data, tuple(size), "float64")
        return CalculiArray(data, dtype="float64")

    def randn(self, size=None):
        """Box-Muller transform."""
        n = int(math.prod(size)) if size is not None and hasattr(size, '__iter__') else (int(size) if size is not None else 1)
        flat = []
        i = 0
        while i < n:
            u1 = self._state.step() / (1 << 64)
            if u1 == 0:
                continue
            u2 = self._state.step() / (1 << 64)
            mag = math.sqrt(-2.0 * math.log(u1))
            z0 = mag * math.cos(2 * math.pi * u2)
            z1 = mag * math.sin(2 * math.pi * u2)
            flat.append(z0)
            i += 1
            if i < n:
                flat.append(z1)
                i += 1
        if size is None:
            return flat[0]
        if hasattr(size, '__iter__') and len(size) > 1:
            return CalculiArray.from_flat(flat, tuple(size), "float64")
        return CalculiArray(flat, dtype="float64")

    def randint(self, low, high=None, size=None):
        if high is None:
            high = low
            low = 0
        n = int(math.prod(size)) if size is not None and hasattr(size, '__iter__') else (int(size) if size is not None else 1)
        out = []
        rng = high - low
        for _ in range(n):
            u = self._state.step() / (1 << 64)
            out.append(low + int(u * rng))
        if size is None:
            return out[0]
        if hasattr(size, '__iter__') and len(size) > 1:
            return CalculiArray.from_flat(out, tuple(size), "int64")
        return CalculiArray(out, dtype="int64")

    def uniform(self, low=0.0, high=1.0, size=None):
        if size is None:
            u = self._state.step() / (1 << 64)
            return low + u * (high - low)
        n = int(math.prod(size)) if hasattr(size, '__iter__') else int(size)
        data = [low + (self._state.step() / (1 << 64)) * (high - low) for _ in range(n)]
        if hasattr(size, '__iter__') and len(size) > 1:
            return CalculiArray.from_flat(data, tuple(size), "float64")
        return CalculiArray(data, dtype="float64")

    def normal(self, loc=0.0, scale=1.0, size=None):
        r = self.randn(size)
        if size is None:
            return loc + scale * r
        return CalculiArray([loc + scale * v for v in r._data], dtype=r._dtype_name)

    def choice(self, a, size=None, replace=True):
        if isinstance(a, int):
            population = list(range(a))
        elif isinstance(a, CalculiArray):
            population = list(a._data)
        else:
            population = list(a)
        n = int(math.prod(size)) if size is not None and hasattr(size, '__iter__') else (int(size) if size is not None else 1)
        if not replace and n > len(population):
            raise ValueError("cannot sample more than population without replacement")
        out = []
        avail = population[:]
        for _ in range(n):
            idx = self.randint(0, len(avail))
            out.append(avail[idx])
            if not replace:
                avail.pop(idx)
        if size is None:
            return out[0]
        return CalculiArray(out, dtype="float64" if any(isinstance(x, float) for x in out) else "int64")

    def permutation(self, x):
        if isinstance(x, int):
            arr = list(range(x))
        elif isinstance(x, CalculiArray):
            arr = list(x._data)
        else:
            arr = list(x)
        n = len(arr)
        for i in range(n - 1, 0, -1):
            j = self.randint(0, i + 1)
            arr[i], arr[j] = arr[j], arr[i]
        if isinstance(x, CalculiArray):
            return CalculiArray(arr, dtype=x._dtype_name)
        return arr

    def shuffle(self, x):
        if isinstance(x, CalculiArray):
            arr = list(x._data)
            n = len(arr)
            for i in range(n - 1, 0, -1):
                j = self.randint(0, i + 1)
                arr[i], arr[j] = arr[j], arr[i]
            x._data = arr
        elif isinstance(x, list):
            n = len(x)
            for i in range(n - 1, 0, -1):
                j = self.randint(0, i + 1)
                x[i], x[j] = x[j], x[i]
        else:
            raise TypeError("shuffle expects list or CalculiArray")

    def seed(self, s):
        initseq = s & 0xFFFFFFFFFFFFFFFF
        inc = ((s >> 32) & 0xFFFFFFFF) | 1
        self._state = _PCGState(initseq, inc)


def rng(seed=None):
    """Return a new CalculiRNG."""
    return CalculiRNG(seed)

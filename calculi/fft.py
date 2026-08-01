"""
calculi/fft.py
~~~~~~~~~~~~~~
Cooley-Tukey radix-2 recursive FFT, rfft/irfft, fftfreq, fftshift.
"""
import cmath
import calculi.core as _core
from calculi.core import CalculiArray

def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p

def _fft_rec(data):
    N = len(data)
    if N == 1:
        return [data[0]]
    even = _fft_rec(data[0::2])
    odd  = _fft_rec(data[1::2])
    out = [0j] * N
    half = N // 2
    for k in range(half):
        t = cmath.exp(-2j * cmath.pi * k / N) * odd[k]
        out[k]         = even[k] + t
        out[k + half]  = even[k] - t
    return out

def _ifft_rec(data):
    N = len(data)
    if N == 1:
        return [data[0]]
    even = _ifft_rec(data[0::2])
    odd  = _ifft_rec(data[1::2])
    out = [0j] * N
    half = N // 2
    for k in range(half):
        t = cmath.exp(2j * cmath.pi * k / N) * odd[k]
        out[k]        = even[k] + t
        out[k + half] = even[k] - t
    return [v / N for v in out]

def fft(x):
    if not isinstance(x, CalculiArray):
        raise TypeError("fft expects CalculiArray")
    n = x.size
    if n == 0:
        return CalculiArray([], dtype="complex128")
    N = _next_pow2(n)
    data = list(x._data)
    if x._dtype_name != "complex128":
        data = [complex(v, 0) for v in data]
    data.extend([0j] * (N - n))
    return CalculiArray.from_flat(_fft_rec(data), (N,), "complex128")

def ifft(x):
    if not isinstance(x, CalculiArray):
        raise TypeError("ifft expects CalculiArray")
    n = x.size
    if n == 0:
        return CalculiArray([], dtype="complex128")
    data = [complex(v, 0) if not isinstance(v, complex) else v for v in x._data]
    return CalculiArray.from_flat(_ifft_rec(data), (n,), "complex128")

def rfft(x):
    if not isinstance(x, CalculiArray):
        raise TypeError("rfft expects CalculiArray")
    n = x.size
    if n == 0:
        return CalculiArray([], dtype="complex128")
    N = _next_pow2(n)
    data = [complex(v, 0) if not isinstance(v, complex) else v for v in x._data]
    data.extend([0j] * (N - n))
    full = _fft_rec(data)
    return CalculiArray.from_flat(full[:N // 2 + 1], (N // 2 + 1,), "complex128")

def irfft(x, n=None):
    if not isinstance(x, CalculiArray):
        raise TypeError("irfft expects CalculiArray")
    N2 = x.size
    if N2 == 0:
        return CalculiArray([], dtype="float64")
    if n is None:
        n = 2 * (N2 - 1)
    N = n
    data = list(x._data)
    if not isinstance(data[0], complex):
        data = [complex(v, 0) for v in data]
    full = [0j] * N
    full[:len(data)] = data
    for i in range(1, N2 - 1):
        full[N - i] = data[i].conjugate()
    if N % 2 == 0 and N2 > 1:
        full[N // 2] = data[-1]
    result = _ifft_rec(full)
    return CalculiArray.from_flat([v.real for v in result], (n,), "float64")

def fftfreq(n, d=1.0):
    if n == 0:
        return CalculiArray([], dtype="float64")
    if n % 2 == 0:
        data = list(range(n // 2)) + list(range(-n // 2, 0))
    else:
        data = list(range(n // 2 + 1)) + list(range(-(n // 2), 0))
    return CalculiArray([v / (n * d) for v in data], dtype="float64")

def fftshift(x):
    if not isinstance(x, CalculiArray):
        raise TypeError("fftshift expects CalculiArray")
    n = x.size
    if n == 0:
        return x.copy()
    shift = n // 2
    return CalculiArray.from_flat(x._data[shift:] + x._data[:shift], x.shape, x._dtype_name)

def ifftshift(x):
    if not isinstance(x, CalculiArray):
        raise TypeError("ifftshift expects CalculiArray")
    n = x.size
    if n == 0:
        return x.copy()
    shift = (n + 1) // 2 if n % 2 else n // 2
    return CalculiArray.from_flat(x._data[-shift:] + x._data[:-shift], x.shape, x._dtype_name)

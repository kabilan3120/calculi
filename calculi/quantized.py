"""
calculi/quantized.py
~~~~~~~~~~~~~~~~~~~~
INT8 / INT4 / FP8 native quantised arrays for model compression.
"""
import math
from calculi.core import CalculiArray


_FLOAT_POWER = 2.0 ** (math.floor(math.log2(2 ** getattr(math, 'fpysign', 0))) if hasattr(math, 'fpysign') else -7)


def _scale_zero(x_arr, qmin, qmax):
    """Compute scale and zero_point for a float array."""
    mn = min(x_arr._data)
    mx = max(x_arr._data)
    scale = (mx - mn) / (qmax - qmin) if mx != mn else 1.0
    zero_point = round(qmin - mn / scale) if scale != 0 else 0
    return scale, max(qmin, min(qmax, zero_point))


class QuantizedArray:
    """A quantised array storing values in integer form."""

    def __init__(self, float_arr, bits=8):
        if bits == 8:
            qmin, qmax = -128, 127
        elif bits == 4:
            qmin, qmax = -8, 7
        elif bits == 16:
            qmin, qmax = -32768, 32767
        else:
            raise ValueError(f"Unsupported bits={bits}; use 4, 8, or 16")
        self.bits = bits
        self.qmin = qmin
        self.qmax = qmax
        self.scale, self.zero_point = _scale_zero(float_arr, qmin, qmax)
        quantised = [max(qmin, min(qmax, round(v / self.scale + self.zero_point)))
                     for v in float_arr._data]
        self._data = quantised
        self._shape = float_arr.shape
        self._dtype_name = "int" + str(bits)

    @property
    def shape(self):
        return self._shape

    @property
    def size(self):
        return len(self._data)

    @property
    def compression_ratio(self):
        float_bytes = self.size * 8
        quant_bytes = math.ceil(self.bits * self.size / 8)
        return 1.0 - quant_bytes / float_bytes if float_bytes else 0.0

    def dequantize(self):
        return CalculiArray(
            [(q - self.zero_point) * self.scale for q in self._data],
            dtype="float64"
        )

    def __repr__(self):
        return (f"QuantizedArray(shape={self._shape}, bits={self.bits}, "
                f"scale={self.scale:.4f}, zp={self.zero_point})")


def quantize(float_arr, bits=8):
    return QuantizedArray(float_arr, bits)


def dequantize(q_arr):
    return q_arr.dequantize()


def fake_quantize(float_arr, bits=8):
    """Simulate quantisation noise without reducing precision."""
    q = QuantizedArray(float_arr, bits)
    return q.dequantize()

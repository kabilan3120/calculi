"""
wrapper.py
~~~~~~~~~~
Thin wrapper over the Calculi public API for quick scripts.
"""
import sys
import calculi
from calculi.core import CalculiArray
from calculi.linalg import matmul, inv, det
from calculi.reductions import asum, mean, max_reduce, min_reduce
from calculi.ufunc import exp, log, sqrt, cabs
from calculi.graph import GraphArray, Parameter
from calculi.fft import fft, ifft
from calculi.random import randn

__version__ = calculi.__version__

Z = zeros  = calculi.zeros
O = ones   = calculi.ones
A = arange = calculi.arange
E = eye    = calculi.eye
S = asum   = asum
M = mean   = mean

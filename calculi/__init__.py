"""
Calculi — pure-Python scientific computing library with built-in AI primitives.
No NumPy, SciPy, or PyTorch.
"""
__version__ = "0.1.0"

from calculi.core import CalculiArray
from calculi.ufunc import (
    calculi_sqrt, calculi_exp, calculi_log,
    calculi_sin, calculi_cos, calculi_tan,
    calculi_abs, calculi_floor, calculi_ceil, calculi_round, calculi_sign,
    calculi_relu, calculi_sigmoid, calculi_tanh,
)
from calculi.reductions import (
    calculi_sum, calculi_mean, calculi_prod,
    calculi_min, calculi_max,
    calculi_argmin, calculi_argmax,
    calculi_std, calculi_var,
    cumsum, cumprod,
)
from calculi.linalg import (
    matmul, matrix_power,
    det, inv, solve, eig, svd,
    norm, trace, matrix_rank, cond,
)
from calculi.fft import (
    fft, ifft, rfft, irfft,
    fftfreq, fftshift, ifftshift,
)
from calculi.random import rng, CalculiRNG
from calculi.graph import (
    GraphArray, Parameter,
    GraphBuilder, compile_graph,
    export_onnx, save_graph, load_graph,
)
from calculi.indexing import as_strided
from calculi.compression import (
    rle_encode, rle_decode,
    delta_encode, delta_decode,
    zigzag_encode, zigzag_decode,
    huffman_encode, huffman_decode,
    lz78_compress, lz78_decompress,
    compression_ratio,
)
from calculi.metrics import (
    mse, rmse, mae, r2_score, mape,
    accuracy, precision, recall, f1_score,
    confusion_matrix, log_loss, roc_auc,
)
from calculi.https import request, get, post, fetch_json, download

# Optional modules — loaded only if available
try:
    from calculi.symbolic import SymbolicTensor, SymbolicBuilder, compile_symbolic, export_symbolic_graph
    _HAS_SYMBOLIC = True
except ImportError:
    _HAS_SYMBOLIC = False

try:
    from calculi.quantized import QuantizedArray, quantize, dequantize, fake_quantize
    _HAS_QUANTIZED = True
except ImportError:
    _HAS_QUANTIZED = False

try:
    from calculi.sparse import SparseTensor, csr_matrix, dense_to_csr, csr_to_dense, spmm
    _HAS_SPARSE = True
except ImportError:
    _HAS_SPARSE = False

try:
    from calculi.memory_pool import MemoryPool, allocate, release, pooled_array
    _HAS_MEMPOOL = True
except ImportError:
    _HAS_MEMPOOL = False

try:
    from calculi.testing_utils import allclose, assert_array_equal
    _HAS_TESTING = True
except ImportError:
    _HAS_TESTING = False

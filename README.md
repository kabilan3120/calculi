# Calculi — Pure Python Scientific Computing

> **"The last maths library you'll ever want."**

A zero-dependency scientific computing library for Python. No NumPy, SciPy, or PyTorch — just the Python standard library.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#)

---

## Install

```bash
git clone https://github.com/<your-handle>/calculi.git
cd calculi
pip install -e .
```

---

## Quick-start

```python
import calculi as ca

# Arrays
x = ca.arange(1, 10)               # [1..9]
Z = ca.zeros((3, 4))               # zeros matrix
I = ca.eye(3)                      # identity

# Elementwise ops
print(ca.exp(x), ca.log(x), ca.sqrt(x), ca.sin(x), ca.cos(x))
print(ca.relu(x - 5))              # ReLU activation
print(ca.sigmoid(x / 10))          # sigmoid

# Reductions
print(ca.mean(x), ca.std(x), ca.cumsum(x), ca.sum(x))

# Linear algebra
A = ca.arange(1, 10).reshape(3, 3)
print(ca.matmul(A, A))             # A · A
print(ca.det(A))                   # determinant
print(ca.inv(A))                   # inverse
print(ca.solve(A, [1,2,3]))        # Ax = b

# Indexing & slicing
print(x[2:5])                      # slice
mask = ca.asarray([False, True, True, False] + [True]*5)
print(x[mask])                     # boolean mask

# FFT
sig = ca.randn(128)
spectrum = ca.fft(sig)

# Random
print(ca.randn(5))                 # normal samples
print(ca.randint(0, 10, 5))        # uniform integers
print(ca.uniform(0.0, 1.0, 3))     # uniform floats

# Compression
vals, counts = ca.rle_encode([1,1,1,2,2,3])
print(ca.rle_decode(vals, counts)) # [1,1,1,2,2,3]
print(ca.delta_encode([3,7,2,5]))  # delta encoding
bits, codes = ca.huffman_encode([1,2,2,3,3,3])
print(ca.lz78_compress([1,1,2,3,3]))
print(ca.compression_ratio(orig, comp))

# Metrics
print(ca.mse([1,2,3], [1.1,2,2.9]))   # regression
print(ca.rmse, ca.mae, ca.r2_score)
print(ca.accuracy([0,1,1,0], [0,1,0,0]))  # classification
print(ca.precision, ca.recall, ca.f1_score)
print(ca.confusion_matrix, ca.roc_auc)

# Sparse tensors
from calculi.sparse import SparseTensor
s = SparseTensor.from_dense([1,0,0,2,0,3], shape=(2,3))
print(s.to_dense())                # [[1,0,0],[2,0,3]]

# Quantized arrays
from calculi.quantized import QuantizedArray
q = QuantizedArray(ca.randn(100), bits=8)
print(q.compression_ratio)         # ~0.75

# Reverse-mode autodiff
from calculi.graph import GraphArray, Parameter
W = Parameter([0.5, -0.3])        # trainable weight
x = GraphArray([1.0, 2.0], requires_grad=True)
y = (x ** 2).sum()
y.backward()
print("grad:", x.grad)             # [2.0, 4.0]

# Memory pool (arena allocator)
from calculi.mempool import MemoryPool
pool = MemoryPool(max_bytes=1<<20)
a = pool.allocate(256)
b = pool.allocate(128)

# Symbolic graph
from calculi.symbolic import SymbolicTensor
xs = SymbolicTensor("x", shape=(None, 64), dtype="float32")
ys = xs.relu().matmul(xs.transpose())
compiled = compile_symbolic(ys, {"x": [1.0]*64})

# HTTPS (zero external deps)
page = ca.fetch_json("https://httpbin.org/get")
print(page["url"])

# REPL
# python -m calculi
```

---

## 5 Unique AI Features

| Feature | Module | Description |
|---|---|---|
| **GraphArray** | `graph.py` | Reverse-mode autodiff with `.backward()`, ONNX export |
| **SymbolicTensor** | `symbolic.py` | Lazy symbolic graph with shape inference |
| **QuantizedArray** | `quantized.py` | INT8/INT4/FP8 native quantised arrays |
| **SparseTensor** | `sparse.py` | CSR/COO sparse tensors + sparse matmul |
| **MemoryPool** | `memory_pool.py` | Arena allocator for zero-copy tensor reuse |

---

## CLI — Interactive REPL

```bash
python -m calculi
```

**Magic commands:**
| Command | Action |
|---|---|
| `!help` | List all magic commands |
| `!modules` | List all modules and key exports |
| `!vars` | Show all user-defined variables |
| `!time <expr>` | Time any expression |
| `!alias <name> <expr>` | Create a shorthand |
| `!clear` | Clear screen |
| `!exit` / `!quit` | Exit |

Tab-completion + file history (`~/.calculi_history`) enabled automatically.

---

## Module Map

```
calculi/
├── __init__.py          # public API surface
├── __main__.py          # REPL with magic commands
├── core.py              # CalculiArray — generic flat tensor
├── ufunc.py             # elementwise math (60+ ops)
├── linalg.py            # linear algebra (matmul, inv, det, solve, eig, svd)
├── linalg_ext.py        # cholesky, qr, lstsq, pinv, matrix_rank, cond
├── reductions.py        # sum, mean, std, var, cumsum, cumprod
├── indexing.py          # as_strided, boolean/fancy slicing
├── fft.py               # fft, ifft, rfft, irfft, fftfreq, fftshift
├── random.py            # PCG-XSH-RR RNG: randn, randint, uniform
├── graph.py             # GraphArray + reverse-mode AD + ONNX export
├── compression.py       # RLE, delta, ZigZag, Huffman, LZ78
├── metrics.py           # MSE, RMSE, MAE, R2, F1, confusion matrix, ROC-AUC
├── https.py             # zero-dep HTTP client
├── ***.py               # SymbolicTensor, QuantizedArray, SparseTensor
├── ***.py               # MemoryPool — arena allocator
├── config.py            # GPU / precision / workers config
├── testing_utils.py     # allclose, assert_array_equal
├── wrapper.py           # short aliases: Z, O, A, S, M
├── parallel.py          # multicore/multi-node parallelism
├── numpy_compat.py      # NumPy function compatibility layer (batch 1 of N)
└── README.md
```

---

## Key Design Decisions

- **Deterministic RNG** — PCG-XSH-RR; fully reproducible across runs
- **Jacobi eigendecomposition** — analytic 2×2/3×3, iterative n×n
- **Generic dtype dispatch** — `float16`, `float32`, `float64`, `int8`, `int32`, `int64`
- **Zero-copy allocation** via `MemoryPool` + `ctypes`
- **ONNX export** — drop a `GraphArray` into `.onnx`, load in PyTorch or ONNX Runtime
- **~200 functions in numpy_compat.py** — growing daily toward full NumPy surface

---

## Why Calculi?

| | NumPy | Calculi |
|---|---|---|
| Dependencies | C extensions | **Zero** |
| Edge/embedded | No | **Yes** |
| Autodiff | No | **Yes (GraphArray)** |
| Quantisation | No | **Yes (QuantizedArray)** |
| Compression | No | **Yes (built-in)** |
| HTTPS | No | **Yes (stdlib only)** |
| Interactive REPL | No | **Yes (!magics)** |

---

## License

MIT

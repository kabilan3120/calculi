"""
calculi/linalg.py
~~~~~~~~~~~~~~~~~
Linear algebra: matmul, dot, det, inv, solve, eig, svd, norm, trace, rank, cond.
"""
import math
from calculi.core import CalculiArray, _is_scalar


# ---------------------------------------------------------------------------
# List-of-lists helpers
# ---------------------------------------------------------------------------

def _to_lofl(a, shape):
    rows, cols = shape
    M = []
    for i in range(rows):
        row = [a._item((i, j)) for j in range(cols)]
        M.append(row)
    return M

def _from_lofl(M, dtype="float64"):
    rows = len(M)
    cols = len(M[0]) if rows else 0
    flat = []
    for i in range(rows):
        for j in range(cols):
            flat.append(M[i][j])
    return CalculiArray.from_flat(flat, (rows, cols), dtype)

def _matmul_2d(A, B):
    m, k = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    assert k == k2
    C = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for p in range(k):
                s += A[i][p] * B[p][j]
            C[i][j] = s
    return C

def _matvec(A, v):
    m = len(A)
    k = len(A[0])
    out = [0.0] * m
    for i in range(m):
        for j in range(k):
            out[i] += A[i][j] * v[j]
    return out

def _vecvec_dot(u, v):
    return sum(ui * vi for ui, vi in zip(u, v))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def matmul(A, B):
    if not isinstance(A, CalculiArray) or not isinstance(B, CalculiArray):
        raise TypeError("matmul expects CalculiArray")
    # 1D * 1D -> scalar
    if A.ndim == 1 and B.ndim == 1:
        return CalculiArray([_vecvec_dot(list(A._data), list(B._data))], dtype=A._dtype_name)
    # 1D * 2D -> 1D
    if A.ndim == 1 and B.ndim == 2:
        return CalculiArray(_matvec(_to_lofl(B, B.shape), list(A._data)), dtype=A._dtype_name)
    # 2D * 1D -> 1D
    if A.ndim == 2 and B.ndim == 1:
        return CalculiArray(_matvec(_to_lofl(A, A.shape), list(B._data)), dtype=A._dtype_name)
    # 2D * 2D
    if A.ndim == 2 and B.ndim == 2:
        return _from_lofl(_matmul_2d(_to_lofl(A, A.shape), _to_lofl(B, B.shape)), dtype=A._dtype_name)
    raise ValueError(f"matmul not supported for ndims ({A.ndim}, {B.ndim})")

dot = matmul


def matrix_power(A, n):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("matrix_power expects 2D CalculiArray")
    if A.shape[0] != A.shape[1]:
        raise ValueError("square matrix required")
    M = _to_lofl(A, A.shape)
    n = int(n)
    # Binary exponentiation
    R = [[1.0 if i == j else 0.0 for j in range(A.shape[1])] for i in range(A.shape[0])]
    base = [row[:] for row in M]
    while n > 0:
        if n % 2 == 1:
            R = _matmul_2d(R, base)
        base = _matmul_2d(base, base)
        n //= 2
    return _from_lofl(R, dtype=A._dtype_name)


# ---------------------------------------------------------------------------
# LU decomposition with partial pivoting
# ---------------------------------------------------------------------------

def _lu(M):
    n = len(M)
    P = list(range(n))
    L = [[0.0] * n for _ in range(n)]
    U = [row[:] for row in M]
    for i in range(n):
        # Pivot
        max_val = abs(U[i][i])
        max_row = i
        for r in range(i + 1, n):
            if abs(U[r][i]) > max_val:
                max_val = abs(U[r][i])
                max_row = r
        if max_val < 1e-15:
            raise ValueError("singular matrix")
        if max_row != i:
            P[i], P[max_row] = P[max_row], P[i]
            U[i], U[max_row] = U[max_row], U[i]
        # Eliminate
        for j in range(i + 1, n):
            factor = U[j][i] / U[i][i]
            L[j][i] = factor
            for k in range(i, n):
                U[j][k] -= factor * U[i][k]
        L[i][i] = 1.0
    return P, L, U

def _fwd_sub(L, b):
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = sum(L[i][j] * y[j] for j in range(i))
        y[i] = (b[i] - s) / L[i][i]
    return y

def _back_sub(U, y):
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - s) / U[i][i]
    return x


def det(A):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("det expects 2D CalculiArray")
    n = A.shape[0]
    M = _to_lofl(A, A.shape)
    P, L, U = _lu(M)
    swaps = sum(1 for i, p in enumerate(P) if p != i)
    sign = -1 if swaps % 2 else 1
    det_U = 1.0
    for i in range(n):
        det_U *= U[i][i]
    return CalculiArray([sign * det_U], dtype=A._dtype_name)


def inv(A):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("inv expects 2D CalculiArray")
    n = A.shape[0]
    M = _to_lofl(A, A.shape)
    P, L, U = _lu(M)
    invM = [[0.0] * n for _ in range(n)]
    for j in range(n):
        e = [0.0] * n
        e[P.index(j)] = 1.0
        y = _fwd_sub(L, e)
        x = _back_sub(U, y)
        for i in range(n):
            invM[i][j] = x[i]
    return _from_lofl(invM, dtype=A._dtype_name)


def solve(A, b):
    if not isinstance(A, CalculiArray) or not isinstance(b, CalculiArray):
        raise TypeError("solve expects CalculiArray")
    if A.ndim != 2:
        raise TypeError("A must be 2D")
    n = A.shape[0]
    M = _to_lofl(A, A.shape)
    P, L, U = _lu(M)
    if b.ndim == 1 and len(b._data) == n:
        bv = list(b._data)
        pb = [bv[p] for p in P]
        y = _fwd_sub(L, pb)
        x = _back_sub(U, y)
        return CalculiArray(x, dtype=b._dtype_name)
    raise ValueError("b must be 1D with matching length")


# ---------------------------------------------------------------------------
# Eigenvalues / eigenvectors via power iteration + deflation
# ---------------------------------------------------------------------------

def _eig_small(M, n, max_iter=400):
    eigvals = []
    eigvecs = []
    A_cur = [row[:] for row in M]
    for _ in range(n):
        v = [1.0 / math.sqrt(n)] * n
        for _ in range(300):
            v_new = _matvec(A_cur, v)
            norm_v = math.sqrt(sum(x * x for x in v_new))
            if norm_v < 1e-15:
                break
            v = [x / norm_v for x in v_new]
        Av = _matvec(A_cur, v)
        lam = sum(v[i] * Av[i] for i in range(n))
        eigvals.append(lam)
        eigvecs.append(v)
        if _ < n - 1:
            for i in range(n):
                for j in range(n):
                    A_cur[i][j] -= lam * v[i] * v[j]
    V = [[eigvecs[j][i] for j in range(n)] for i in range(n)]
    return eigvals, V


def eig(A):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("eig expects 2D CalculiArray")
    n = A.shape[0]
    M = _to_lofl(A, A.shape)
    eigvals, V = _eig_small(M, n)
    return (CalculiArray(eigvals, dtype="float64"), _from_lofl(V, dtype="float64"))


# ---------------------------------------------------------------------------
# SVD via power iteration on A^T A
# ---------------------------------------------------------------------------

def svd(A):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("svd expects 2D CalculiArray")
    m, n = A.shape
    M = _to_lofl(A, A.shape)
    # A^T A (n x n)
    ATA = [[sum(M[i][k] * M[j][k] for k in range(m)) for j in range(n)] for i in range(n)]
    eigvals, V = _eig_small(ATA, n)
    # Sort descending
    idx = sorted(range(n), key=lambda i: -eigvals[i])
    s = [math.sqrt(max(0.0, eigvals[i])) for i in idx]
    V_sorted = [[V[j][idx[i]] for i in range(n)] for j in range(n)]
    U_cols = []
    for i in range(n):
        col = [V_sorted[j][i] for j in range(n)]
        if s[i] < 1e-12:
            U_cols.append([0.0] * m)
        else:
            col = _matvec(M, col)
            col = [c / s[i] for c in col]
            U_cols.append(col)
    # UT is m x n (each column is a U vec)
    UT = [[U_cols[j][i] for j in range(n)] for i in range(m)]
    VT = V_sorted  # n x n
    return (_from_lofl(UT, dtype="float64"),
            CalculiArray(s, dtype="float64"),
            _from_lofl(VT, dtype="float64"))


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------

def norm(a, ord=None, axis=None):
    if not isinstance(a, CalculiArray):
        raise TypeError("norm expects CalculiArray")
    if axis is not None:
        raise NotImplementedError("axis not supported in norm")
    if a.ndim == 0:
        if ord == 0:
            return CalculiArray([1.0 if a._data[0] != 0 else 0.0], dtype=a._dtype_name)
        return CalculiArray([abs(a._data[0])], dtype=a._dtype_name)
    if a.ndim == 1:
        if ord is None or ord == 2:
            return CalculiArray([math.sqrt(sum(x * x for x in a._data))], dtype=a._dtype_name)
        if ord == 1:
            return CalculiArray([sum(abs(x) for x in a._data)], dtype=a._dtype_name)
        if ord == float('inf'):
            return CalculiArray([max(abs(x) for x in a._data)], dtype=a._dtype_name)
        if ord == 0:
            return CalculiArray([sum(1 for x in a._data if abs(x) > 0)], dtype=a._dtype_name)
        raise ValueError(f"Unsupported ord={ord}")
    if a.ndim == 2:
        if ord is None or ord == "fro":
            return CalculiArray([math.sqrt(sum(x * x for x in a._data))], dtype=a._dtype_name)
    raise ValueError(f"ord={ord} not supported for 2D+")


def trace(A):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("trace expects 2D CalculiArray")
    n = min(A.shape)
    return CalculiArray([sum(A._item((i, i)) for i in range(n))], dtype=A._dtype_name)


def matrix_rank(A, tol=None):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("matrix_rank expects 2D CalculiArray")
    _, s, _ = svd(A)
    if tol is None:
        tol = max(A.shape) * max(abs(x) for x in s._data) * 1e-15
    s_vals = [abs(x) for x in s._data]
    return CalculiArray([sum(1 for v in s_vals if v > tol)], dtype="int64")


def cond(A, p=None):
    if not isinstance(A, CalculiArray) or A.ndim != 2:
        raise TypeError("cond expects 2D CalculiArray")
    if p is not None and p != 2:
        raise NotImplementedError("only p=2 supported")
    _, s, _ = svd(A)
    s_vals = [abs(x) for x in s._data]
    smax, smin = max(s_vals), min(s_vals)
    if smin < 1e-15:
        return CalculiArray([float('inf')], dtype="float64")
    return CalculiArray([smax / smin], dtype="float64")

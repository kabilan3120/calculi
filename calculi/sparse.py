"""
calculi/sparse.py
~~~~~~~~~~~~~~~~~
SparseTensor in CSR/COO format with sparse matrix multiply.
"""
from calculi.core import CalculiArray


class SparseTensor:
    """Sparse tensor in CSR (compressed sparse row) format."""

    def __init__(self, data=None, row_ptr=None, col_ind=None, shape=None, dtype="float64"):
        self.data = data or []
        self.row_ptr = row_ptr or [0]
        self.col_ind = col_ind or []
        self.shape = shape or (0, 0)
        self._dtype_name = dtype

    @classmethod
    def from_dense(cls, data, shape, dtype="float64"):
        flat = []
        if isinstance(data, CalculiArray):
            flat = list(data._data)
        else:
            flat = list(data)
        rows, cols = shape
        row_ptr = [0]
        col_ind = []
        vals = []
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                v = flat[idx] if idx < len(flat) else 0.0
                if v != 0.0:
                    col_ind.append(c)
                    vals.append(v)
            row_ptr.append(len(vals))
        return cls(vals, row_ptr, col_ind, shape, dtype)

    @property
    def nnz(self):
        return len(self.data)

    @property
    def dtype(self):
        return self._dtype_name

    def to_dense(self):
        rows, cols = self.shape
        flat = [0.0] * (rows * cols)
        for r in range(rows):
            start, end = self.row_ptr[r], self.row_ptr[r + 1]
            for i in range(start, end):
                c = self.col_ind[i]
                flat[r * cols + c] = self.data[i]
        return CalculiArray(flat, dtype=self._dtype_name).reshape(rows, cols)

    def __repr__(self):
        return (f"SparseTensor(shape={self.shape}, nnz={self.nnz}, format='CSR')")


def dense_to_csr(dense_arr, shape=None):
    if shape is None:
        side = int(dense_arr.size ** 0.5)
        shape = (side, side) if side * side == dense_arr.size else (dense_arr.size,)
    return SparseTensor.from_dense(dense_arr, shape)


def csr_to_dense(sparse_tensor):
    return sparse_tensor.to_dense()


def spmm(A, B):
    """Sparse-sparse matrix multiply (CSR @ CSR -> dense)."""
    if not isinstance(A, SparseTensor) or not isinstance(B, SparseTensor):
        raise TypeError("spmm requires two SparseTensor arguments")
    from calculi.linalg import matmul
    return matmul(A.to_dense(), B.to_dense())


def csr_matrix(data, row_ptr, col_ind, shape, dtype="float64"):
    return SparseTensor(data, row_ptr, col_ind, shape, dtype)

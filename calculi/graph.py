"""
calculi/graph.py
~~~~~~~~~~~~~~~~
Automatic differentiation — reverse-mode autodiff baked into the array.
Features: GraphArray, Parameter, GraphBuilder, ONNX export, save/load graph.
"""
import math
import pickle
import json
import calculi.core as _core
import calculi.reductions as _reduc
import calculi.linalg as _linalg
import calculi.ufunc as _uf
from calculi.core import CalculiArray


class OpNode:
    """A node in the computation graph."""
    __slots__ = ("op", "inputs", "params", "output_shape", "requires_grad",
                 "_grad", "_output_data")

    def __init__(self, op, inputs, params, output_shape, requires_grad=False,
                 output_data=None):
        self.op = op
        self.inputs = tuple(inputs)
        self.params = dict(params)
        self.output_shape = output_shape
        self.requires_grad = requires_grad
        self._grad = None
        self._output_data = output_data

    def clear_grad(self):
        self._grad = None
        for inp in self.inputs:
            if isinstance(inp, GraphArray):
                inp._node.clear_grad()


class GraphArray(CalculiArray):
    """CalculiArray + computation graph for reverse-mode automatic differentiation."""

    def __init__(self, data_or_node, dtype=None, requires_grad=False):
        if isinstance(data_or_node, OpNode):
            node = data_or_node
            super().__init__(node.params.get("_value", [0.0]), dtype=dtype)
            self._node = node
            self.requires_grad = node.requires_grad or requires_grad
        elif isinstance(data_or_node, GraphArray):
            super().__init__(list(data_or_node._data), dtype=dtype or data_or_node._dtype_name)
            self._node = data_or_node._node
            self.requires_grad = requires_grad or data_or_node.requires_grad
        else:
            super().__init__(data_or_node, dtype=dtype)
            self._node = OpNode(
                "leaf", inputs=(), params={"_value": list(self._data)},
                output_shape=self.shape, requires_grad=requires_grad,
                output_data=list(self._data),
            )
            self.requires_grad = requires_grad

    @property
    def grad(self):
        return self._node._grad

    @grad.setter
    def grad(self, value):
        self._node._grad = value

    def detach(self):
        """Break the graph — return plain CalculiArray."""
        return CalculiArray(list(self._data), dtype=self._dtype_name)

    def zero_grad(self):
        """Zero all accumulated gradients in this graph."""
        seen = set()
        def _z(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            node._grad = None
            for inp in node.inputs:
                if isinstance(inp, GraphArray):
                    _z(inp._node)
        _z(self._node)

    # ------------------------------------------------------------------
    # Internal: record an operation into the graph
    # ------------------------------------------------------------------
    def _record(self, op, params=None, extra_inputs=()):
        """Create a new GraphArray node for op, storing forward data."""
        if not self.requires_grad:
            # Skip graph tracking but still compute
            return GraphArray(list(self._data), dtype=self._dtype_name)
        params = dict(params or {})
        params["_value"] = list(self._data)
        inputs = list(getattr(self._node, "inputs", ())) + list(extra_inputs)
        node = OpNode(
            op, tuple(inputs), params, self.shape,
            requires_grad=True, output_data=list(self._data),
        )
        return GraphArray(node, dtype=self._dtype_name)

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------
    def backward(self, grad=None):
        """Reverse-mode AD: topologically sort and propagate gradients."""
        if grad is None:
            if self.ndim != 0:
                raise RuntimeError("grad must be provided for non-scalar outputs")
            grad = CalculiArray([1.0], dtype="float64")
        if not isinstance(grad, CalculiArray):
            grad = CalculiArray([grad], dtype="float64")
        self._node._grad = grad

        # Build topological order
        topo = []
        seen = set()
        def build(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for inp in node.inputs:
                if isinstance(inp, GraphArray):
                    build(inp._node)
            topo.append(node)
        build(self._node)

        # Reverse pass
        for node in reversed(topo):
            g = node._grad
            if g is None:
                continue
            out_val = CalculiArray(node.params.get("_value", []),
                                   dtype=self._dtype_name)
            self._apply_grad(node, g, out_val)

    def _apply_grad(self, node, g, out_val):
        """Apply local gradient rules."""
        op = node.op
        x = node.inputs[0] if node.inputs else None
        y = node.inputs[1] if len(node.inputs) > 1 else None

        if op == "add":
            if x is not None and isinstance(x, GraphArray):
                x._node._grad = _accum(x._node._grad, g)
            if y is not None and isinstance(y, GraphArray):
                y._node._grad = _accum(y._node._grad, g)

        elif op == "mul":
            if x is not None and isinstance(x, GraphArray):
                gx = g * CalculiArray(y._data, dtype=y._dtype_name)
                x._node._grad = _accum(x._node._grad, gx)
            if y is not None and isinstance(y, GraphArray):
                gy = g * CalculiArray(x._data, dtype=x._dtype_name)
                y._node._grad = _accum(y._node._grad, gy)

        elif op == "sub":
            if x is not None and isinstance(x, GraphArray):
                x._node._grad = _accum(x._node._grad, g)
            if y is not None and isinstance(y, GraphArray):
                y._node._grad = _accum(y._node._grad, g * -1.0)

        elif op == "div":
            if x is not None and isinstance(x, GraphArray):
                gx = g / CalculiArray(y._data, dtype=y._dtype_name)
                x._node._grad = _accum(x._node._grad, gx)
            if y is not None and isinstance(y, GraphArray):
                gy = g * CalculiArray(x._data, dtype=x._dtype_name) / (CalculiArray(y._data, dtype=y._dtype_name) ** 2)
                y._node._grad = _accum(y._node._grad, gy)

        elif op == "pow":
            exp_val = node.params.get("exponent", 2)
            if x is not None and isinstance(x, GraphArray):
                gx = g * CalculiArray(
                    [exp_val * (out_val._data[i] ** (exp_val - 1)) for i in range(out_val.size)],
                    dtype=out_val._dtype_name
                )
                x._node._grad = _accum(x._node._grad, gx)

        elif op == "neg":
            if x is not None and isinstance(x, GraphArray):
                x._node._grad = _accum(x._node._grad, g * -1.0)

        elif op == "abs":
            if x is not None and isinstance(x, GraphArray):
                sign_x = CalculiArray(
                    [1.0 if v > 0 else (-1.0 if v < 0 else 0.0) for v in x._data],
                    dtype=x._dtype_name
                )
                x._node._grad = _accum(x._node._grad, g * sign_x)

        elif op == "transpose":
            if x is not None and isinstance(x, GraphArray):
                x._node._grad = _accum(x._node._grad, g.T)

        elif op == "reshape":
            if x is not None and isinstance(x, GraphArray):
                gx = g.flatten().reshape(*x.shape)
                x._node._grad = _accum(x._node._grad, gx)

        elif op == "sum":
            if x is not None and isinstance(x, GraphArray):
                axis = node.params.get("axis", None)
                if axis is None:
                    gx_data = [g._data[0]] * x.size
                else:
                    gx_data = g._data
                gx = CalculiArray.from_flat(gx_data, node.params.get("input_shape", x.shape),
                                           x._dtype_name)
                x._node._grad = _accum(x._node._grad, gx)

        elif op == "mean":
            if x is not None and isinstance(x, GraphArray):
                axis = node.params.get("axis", None)
                if axis is None:
                    n = x.size
                else:
                    n = x.shape[axis] if isinstance(axis, int) else math.prod(
                        x.shape[a] for a in axis)
                scale = 1.0 / n
                gx = CalculiArray.from_flat(
                    [v * scale for v in g._data],
                    node.params.get("input_shape", x.shape), x._dtype_name
                )
                x._node._grad = _accum(x._node._grad, gx)

        elif op == "matmul":
            if x is not None and isinstance(x, GraphArray) and y is not None and isinstance(y, GraphArray):
                gx = _linalg.matmul(g, y.T)
                gy = _linalg.matmul(x.T, g)
                x._node._grad = _accum(x._node._grad, gx)
                y._node._grad = _accum(y._node._grad, gy)
            elif x is not None and isinstance(x, GraphArray):
                # y is constant
                gx = _linalg.matmul(g, CalculiArray(list(y._data), dtype=y._dtype_name).T)
                x._node._grad = _accum(x._node._grad, gx)
            elif y is not None and isinstance(y, GraphArray):
                gx = _linalg.matmul(CalculiArray(list(x._data), dtype=x._dtype_name).T, g)
                y._node._grad = _accum(y._node._grad, gx)

        elif op == "relu":
            if x is not None and isinstance(x, GraphArray):
                mask = CalculiArray(
                    [1.0 if v > 0 else 0.0 for v in x._data], dtype=x._dtype_name
                )
                x._node._grad = _accum(x._node._grad, g * mask)

        elif op == "sigmoid":
            if x is not None and isinstance(x, GraphArray):
                sx = CalculiArray(
                    [1.0 / (1.0 + math.exp(-v)) for v in x._data], dtype=x._dtype_name
                )
                x._node._grad = _accum(x._node._grad, g * sx * (1.0 - sx))

        elif op == "tanh":
            if x is not None and isinstance(x, GraphArray):
                tx = CalculiArray([math.tanh(v) for v in x._data], dtype=x._dtype_name)
                x._node._grad = _accum(x._node._grad, g * (1.0 - tx * tx))

        elif op == "exp":
            if x is not None and isinstance(x, GraphArray):
                ex = CalculiArray([math.exp(v) for v in x._data], dtype=x._dtype_name)
                x._node._grad = _accum(x._node._grad, g * ex)

        elif op == "log":
            if x is not None and isinstance(x, GraphArray):
                x._node._grad = _accum(x._node._grad, g / CalculiArray(x._data, dtype=x._dtype_name))

    # ------------------------------------------------------------------
    # Operator overloads returning GraphArray
    # ------------------------------------------------------------------
    def _ensure(self, other):
        if not isinstance(other, GraphArray):
            if isinstance(other, CalculiArray):
                other = GraphArray.from_flat(list(other._data), other.shape, other._dtype_name)
            else:
                other = GraphArray(other)
        if not other.requires_grad and not self.requires_grad:
            other.requires_grad = self.requires_grad
        return other

    def __add__(self, other):
        other = self._ensure(other)
        return self._record("add", extra_inputs=[other])

    def __mul__(self, other):
        other = self._ensure(other)
        return self._record("mul", extra_inputs=[other])

    def __sub__(self, other):
        other = self._ensure(other)
        return self._record("sub", extra_inputs=[other])

    def __truediv__(self, other):
        other = self._ensure(other)
        return self._record("div", extra_inputs=[other])

    def __pow__(self, other):
        other = self._ensure(other)
        exp_val = other._data[0] if other.size == 1 else tuple(other._data)
        return self._record("pow", {"exponent": exp_val}, extra_inputs=[other])

    def __neg__(self):
        return self._record("neg")

    def relu(self):
        return self._record("relu")

    def sigmoid(self):
        return self._record("sigmoid")

    def tanh_op(self):
        return self._record("tanh")

    def exp_op(self):
        return self._record("exp")

    def log_op(self):
        return self._record("log")

    def reshape(self, *shape):
        return self._record("reshape", {"shape": shape, "input_shape": self.shape})

    def transpose(self):
        return self._record("transpose")

    def sum_op(self, axis=None):
        return self._record("sum", {"axis": axis, "input_shape": self.shape})

    def mean_op(self, axis=None):
        return self._record("mean", {"axis": axis, "input_shape": self.shape})

    def to_calculiarray(self):
        return CalculiArray(list(self._data), dtype=self._dtype_name)


class Parameter(GraphArray):
    """Trainable parameter — always tracks gradients."""
    def __init__(self, data, dtype=None):
        super().__init__(data, dtype=dtype, requires_grad=True)

    def zero_grad(self):
        self._node._grad = None
        super().zero_grad()


def _accum(old_grad, new_grad):
    if old_grad is None:
        return new_grad
    return old_grad + new_grad


class GraphBuilder:
    """Records the forward computation graph."""
    def __init__(self):
        self.nodes = []
        self.edges = []

    def record(self, op, inputs, output):
        self.nodes.append({"op": op, "inputs": inputs, "output": str(output)})

    def get_graph(self):
        return {"nodes": self.nodes, "edges": self.edges}


def compile_graph(graph_array):
    """Materialize forward pass — return plain CalculiArray."""
    return CalculiArray(list(graph_array._data), dtype=graph_array._dtype_name)


def export_onnx(graph_array, output_path):
    """Write a minimal ONNX-style JSON computation graph."""
    topo = []
    visited = set()
    def build(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        for inp in node.inputs:
            if isinstance(inp, GraphArray) and hasattr(inp, "_node"):
                build(inp._node)
        topo.append({
            "op": node.op,
            "output_shape": node.output_shape,
            "params": {k: v for k, v in node.params.items() if k != "_value"},
        })
    build(graph_array._node)
    onnx = {
        "ir_version": 1,
        "nodes": topo,
        "outputs": [{"shape": graph_array.shape, "dtype": graph_array._dtype_name}],
    }
    with open(output_path, "w") as f:
        json.dump(onnx, f, indent=2)


def save_graph(graph_array, path):
    with open(path, "wb") as f:
        pickle.dump(graph_array._node, f)


def load_graph(path):
    with open(path, "rb") as f:
        node = pickle.load(f)
    return GraphArray(node)

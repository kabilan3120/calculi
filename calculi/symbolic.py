"""
calculi/symbolic.py
~~~~~~~~~~~~~~~~~~~
Lazy symbolic computation graph with shape inference.
"""
from calculi.core import CalculiArray


class SymbolicTensor:
    """A symbolic tensor node in a lazy computation graph."""
    _next_id = 0

    def __init__(self, name, shape=None, dtype="float32"):
        self.name = name
        self.shape = shape  # tuple of ints or None (symbolic dims)
        self.dtype = dtype
        self.id = SymbolicTensor._next_id
        SymbolicTensor._next_id += 1
        self._graph = []

    def __repr__(self):
        return f"SymbolicTensor({self.name}, shape={self.shape}, dtype={self.dtype})"

    def relu(self):
        node = ("relu", self)
        out = SymbolicTensor(f"relu({self.name})", self.shape, self.dtype)
        out._graph = self._graph + [node]
        return out

    def sigmoid(self):
        node = ("sigmoid", self)
        out = SymbolicTensor(f"sigmoid({self.name})", self.shape, self.dtype)
        out._graph = self._graph + [node]
        return out

    def matmul(self, other):
        if not isinstance(other, SymbolicTensor):
            other = SymbolicTensor("const", None, "float32")
        a, b = self.shape, other.shape
        if a and b and a[-1] is not None and b[0] is not None and a[-1] != b[0]:
            raise ValueError(f"Shape mismatch for matmul: {a} @ {b}")
        out_shape = (a[-2], b[-1]) if a and b and len(a) == 2 and len(b) == 2 else None
        out = SymbolicTensor(f"{self.name}@{other.name}", out_shape, self.dtype)
        out._graph = self._graph + other._graph + [("matmul", self, other)]
        return out

    def sum(self):
        out = SymbolicTensor(f"sum({self.name})", (), self.dtype)
        out._graph = self._graph + [("sum", self)]
        return out

    def reshape(self, *shape):
        out = SymbolicTensor(f"reshape({self.name}, {shape})", shape, self.dtype)
        out._graph = self._graph + [("reshape", self, shape)]
        return out


class SymbolicBuilder:
    """Builds a computation graph from SymbolicTensor ops."""
    def __init__(self):
        self.nodes = []

    def build(self, output):
        seen = set()
        self.nodes = []

        def walk(t):
            if t.id in seen:
                return
            seen.add(t.id)
            for op, *args in t._graph:
                if len(args) == 1:
                    walk(args[0])
                elif len(args) == 2:
                    walk(args[0])
                    walk(args[1])
            self.nodes.append({"name": t.name, "shape": t.shape, "op": t._graph[-1][0] if t._graph else "input"})

        walk(output)
        return {"nodes": self.nodes, "output": output.name}


def compile_symbolic(symbolic_tensor, feed_dict=None):
    """Evaluate a symbolic graph with concrete inputs."""
    memo = {}
    if feed_dict:
        memo.update(feed_dict)

    def eval_(t):
        if t.id in memo:
            return memo[t.id]
        deps = {}
        for op in t._graph:
            op_name = op[0]
            if op_name in ("relu", "sigmoid", "sum", "reshape"):
                inp = op[1]
                val = eval_(inp)
                if op_name == "relu":
                    deps[t.id] = CalculiArray([max(v, 0.0) for v in val._data])
                elif op_name == "sigmoid":
                    import math
                    deps[t.id] = CalculiArray([1.0/(1.0+math.exp(-v)) for v in val._data])
                elif op_name == "sum":
                    deps[t.id] = CalculiArray([sum(val._data)], dtype=val._dtype_name)
                elif op_name == "reshape":
                    deps[t.id] = val.reshape(*op[2])
            elif op_name == "matmul":
                from calculi.linalg import matmul
                a, b = eval_(op[1]), eval_(op[2])
                deps[t.id] = matmul(a, b)
        memo[t.id] = deps.get(t.id, CalculiArray([0.0]))
        return memo[t.id]

    return eval_(symbolic_tensor)


def export_symbolic_graph(symbolic_tensor, output_path):
    """Write a JSON serialisation of the symbolic graph."""
    import json
    builder = SymbolicBuilder()
    graph = builder.build(symbolic_tensor)
    with open(output_path, "w") as f:
        json.dump(graph, f, indent=2)

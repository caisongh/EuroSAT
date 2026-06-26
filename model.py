from __future__ import annotations

import numpy as np


def _ensure_tensor(value):
    if isinstance(value, Tensor):
        return value
    return Tensor(np.array(value, dtype=np.float32), requires_grad=False)


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    def __init__(self, data, requires_grad: bool = False, parents=(), op: str = ""):
        self.data = np.asarray(data, dtype=np.float32)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self.parents = parents
        self.op = op
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}, op='{self.op}')"

    def __add__(self, other):
        other = _ensure_tensor(other)
        out = Tensor(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad, parents=(self, other), op="+")

        def _backward():
            if self.requires_grad:
                grad_self = out.grad
                if grad_self is not None:
                    grad_self = _unbroadcast(grad_self, self.shape)
                    self.grad = grad_self if self.grad is None else self.grad + grad_self
            if other.requires_grad:
                grad_other = out.grad
                if grad_other is not None:
                    grad_other = _unbroadcast(grad_other, other.shape)
                    other.grad = grad_other if other.grad is None else other.grad + grad_other

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        other = _ensure_tensor(other)
        return self + (-other)

    def __rsub__(self, other):
        return _ensure_tensor(other) - self

    def __neg__(self):
        out = Tensor(-self.data, requires_grad=self.requires_grad, parents=(self,), op="neg")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = -out.grad
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = _ensure_tensor(other)
        out = Tensor(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad, parents=(self, other), op="*")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = out.grad * other.data
                grad_self = _unbroadcast(grad_self, self.shape)
                self.grad = grad_self if self.grad is None else self.grad + grad_self
            if other.requires_grad and out.grad is not None:
                grad_other = out.grad * self.data
                grad_other = _unbroadcast(grad_other, other.shape)
                other.grad = grad_other if other.grad is None else other.grad + grad_other

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = _ensure_tensor(other)
        return self * other.pow(-1)

    def pow(self, exponent):
        exponent = float(exponent)
        out = Tensor(self.data ** exponent, requires_grad=self.requires_grad, parents=(self,), op=f"pow({exponent})")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = out.grad * exponent * self.data ** (exponent - 1)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = _ensure_tensor(other)
        out = Tensor(self.data @ other.data, requires_grad=self.requires_grad or other.requires_grad, parents=(self, other), op="matmul")

        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                grad_self = out.grad @ other.data.T
                self.grad = grad_self if self.grad is None else self.grad + grad_self
            if other.requires_grad:
                grad_other = self.data.T @ out.grad
                other.grad = grad_other if other.grad is None else other.grad + grad_other

        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims: bool = False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad, parents=(self,), op="sum")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = out.grad
                if axis is None:
                    grad_self = np.ones_like(self.data, dtype=np.float32) * out.grad
                else:
                    grad_self = grad_self.reshape(
                        tuple(1 if i in (axis if isinstance(axis, tuple) else (axis,)) else s for i, s in enumerate(self.shape))
                    )
                    grad_self = np.broadcast_to(grad_self, self.shape)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False):
        numerator = self.sum(axis=axis, keepdims=keepdims)
        denom = float(np.prod(self.data.shape if axis is None else np.array(self.data.shape)[axis]))
        return numerator * (1.0 / denom)

    def exp(self):
        out = Tensor(np.exp(self.data), requires_grad=self.requires_grad, parents=(self,), op="exp")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = out.grad * out.data
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data + 1e-12), requires_grad=self.requires_grad, parents=(self,), op="log")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = out.grad / (self.data + 1e-12)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def max(self, axis=None, keepdims: bool = False):
        out_data = np.max(self.data, axis=axis, keepdims=keepdims)
        out = Tensor(out_data, requires_grad=self.requires_grad, parents=(self,), op="max")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = np.zeros_like(self.data, dtype=np.float32)
                grad = out.grad
                if not keepdims and axis is not None:
                    grad = np.expand_dims(grad, axis=axis)
                mask = self.data == out.data
                grad_self = grad * mask.astype(np.float32)
                if axis is not None:
                    grad_self = grad_self / np.sum(mask.astype(np.float32), axis=axis, keepdims=True)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), requires_grad=self.requires_grad, parents=(self,), op="reshape")

        def _backward():
            if self.requires_grad and out.grad is not None:
                self.grad = out.grad.reshape(self.shape) if self.grad is None else self.grad + out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    @property
    def T(self):
        out = Tensor(self.data.T, requires_grad=self.requires_grad, parents=(self,), op="transpose")

        def _backward():
            if self.requires_grad and out.grad is not None:
                self.grad = out.grad.T if self.grad is None else self.grad + out.grad.T

        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0.0, self.data), requires_grad=self.requires_grad, parents=(self,), op="relu")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = out.grad * (self.data > 0).astype(np.float32)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def tanh(self):
        out_data = np.tanh(self.data)
        out = Tensor(out_data, requires_grad=self.requires_grad, parents=(self,), op="tanh")

        def _backward():
            if self.requires_grad and out.grad is not None:
                grad_self = out.grad * (1.0 - out.data**2)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1):
        shifted = self - self.max(axis=axis, keepdims=True)
        exps = shifted.exp()
        partition = exps.sum(axis=axis, keepdims=True)
        return exps / partition

    def log_softmax(self, axis: int = -1):
        shifted = self - self.max(axis=axis, keepdims=True)
        log_partition = shifted.exp().sum(axis=axis, keepdims=True).log()
        return shifted - log_partition

    @staticmethod
    def one_hot(labels, num_classes: int):
        if isinstance(labels, Tensor):
            labels = labels.data
        labels = np.asarray(labels, dtype=np.int64)
        one_hot_data = np.eye(num_classes, dtype=np.float32)[labels]
        return Tensor(one_hot_data, requires_grad=False)

    def argmax(self, axis: int = -1) -> np.ndarray:
        return np.argmax(self.data, axis=axis)

    def backward(self, grad: np.ndarray | None = None):
        if not self.requires_grad:
            return
        if grad is None:
            grad = np.ones_like(self.data, dtype=np.float32)
        self.grad = grad
        topo: list[Tensor] = []
        visited = set()

        def build(node: Tensor):
            if id(node) not in visited:
                visited.add(id(node))
                for parent in node.parents:
                    build(parent)
                topo.append(node)

        build(self)
        for node in reversed(topo):
            node._backward()

    def zero_grad(self):
        self.grad = None


class Dense:
    def __init__(self, input_dim: int, output_dim: int):
        limit = np.sqrt(6.0 / (input_dim + output_dim))
        self.W = Tensor(np.random.uniform(-limit, limit, size=(input_dim, output_dim)).astype(np.float32), requires_grad=True)
        self.b = Tensor(np.zeros((output_dim,), dtype=np.float32), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.W + self.b

    def state_dict(self) -> dict:
        return {"W": self.W.data.copy(), "b": self.b.data.copy()}

    def load_state_dict(self, state: dict) -> None:
        self.W.data = np.asarray(state["W"], dtype=np.float32)
        self.b.data = np.asarray(state["b"], dtype=np.float32)


class MLP:
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = "relu",
    ):
        self.activation = activation
        dims = [input_dim] + hidden_dims + [output_dim]
        self.layers = [Dense(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]

    def __call__(self, x: Tensor) -> Tensor:
        out = x
        for idx, layer in enumerate(self.layers):
            out = layer(out)
            if idx < len(self.layers) - 1:
                out = out.relu() if self.activation == "relu" else out.tanh()
        return out

    def parameters(self) -> list[Tensor]:
        params = []
        for layer in self.layers:
            params.append(layer.W)
            params.append(layer.b)
        return params

    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()

    def state_dict(self) -> dict:
        state = {}
        for idx, layer in enumerate(self.layers):
            state[f"layer_{idx}.W"] = layer.W.data.copy()
            state[f"layer_{idx}.b"] = layer.b.data.copy()
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        for idx, layer in enumerate(self.layers):
            layer_state = {
                "W": state_dict[f"layer_{idx}.W"],
                "b": state_dict[f"layer_{idx}.b"],
            }
            layer.load_state_dict(layer_state)


class CrossEntropyLoss:
    def __call__(self, logits: Tensor, labels) -> Tensor:
        if isinstance(labels, Tensor):
            labels = labels.data
        batch_size, num_classes = logits.shape
        log_probs = logits.log_softmax(axis=1)
        one_hot = Tensor.one_hot(labels, num_classes)
        loss = -(one_hot * log_probs).sum(axis=1).mean()
        return loss

    @staticmethod
    def accuracy(logits: Tensor, labels) -> float:
        if isinstance(labels, Tensor):
            labels = labels.data
        predictions = np.argmax(logits.data, axis=1)
        return float((predictions == labels).mean())

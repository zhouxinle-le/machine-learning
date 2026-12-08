"""Configurable CNN and manual derivatives, implemented with NumPy."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv2D:
    """Stride-one 2-D cross-correlation on NCHW arrays."""

    def __init__(self, in_channels, out_channels, size, rng, dtype, padding=0):
        fan_in = in_channels * size * size
        shape = (out_channels, in_channels, size, size)
        self.weight = (rng.standard_normal(shape) * np.sqrt(2 / fan_in)).astype(dtype)
        self.bias = np.zeros(out_channels, dtype=dtype)
        self.size = size
        self.padding = padding

    def forward(self, x, training):
        pad = self.padding
        if pad:
            x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        windows = sliding_window_view(x, (self.size, self.size), axis=(2, 3))
        batch, _, height, width, _, _ = windows.shape
        columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(batch * height * width, -1)
        filters = self.weight.reshape(len(self.bias), -1)
        output = columns @ filters.T + self.bias
        if training:
            self.columns = columns
            self.input_shape = x.shape
        return output.reshape(batch, height, width, -1).transpose(0, 3, 1, 2)

    def backward(self, grad_output):
        batch, channels, height, width = grad_output.shape
        delta = grad_output.transpose(0, 2, 3, 1).reshape(-1, channels)
        self.grad_weight = (delta.T @ self.columns).reshape(self.weight.shape)
        self.grad_bias = delta.sum(axis=0)
        del self.columns

        filters = self.weight.reshape(channels, -1)
        grad_windows = (delta @ filters).reshape(
            batch, height, width, self.input_shape[1], self.size, self.size
        )
        grad_input = np.zeros(self.input_shape, dtype=delta.dtype)
        # Different windows overlap, so add each offset's contributions.
        for row in range(self.size):
            for col in range(self.size):
                block = grad_windows[..., row, col].transpose(0, 3, 1, 2)
                grad_input[:, :, row:row + height, col:col + width] += block
        pad = self.padding
        if pad:
            return grad_input[:, :, pad:-pad, pad:-pad]
        return grad_input


class AveragePool2D:
    """Nonoverlapping 2-by-2 average pooling."""

    def forward(self, x, training):
        batch, channels, height, width = x.shape
        if training:
            self.input_shape = x.shape
        pooled_height, pooled_width = height // 2, width // 2
        cropped = x[:, :, :2 * pooled_height, :2 * pooled_width]
        blocks = cropped.reshape(batch, channels, pooled_height, 2, pooled_width, 2)
        return blocks.mean(axis=(3, 5))

    def backward(self, grad_output):
        repeated = (grad_output * 0.25).repeat(2, axis=2).repeat(2, axis=3)
        if repeated.shape == self.input_shape:
            return repeated
        gradient = np.zeros(self.input_shape, dtype=grad_output.dtype)
        gradient[:, :, :repeated.shape[2], :repeated.shape[3]] = repeated
        return gradient


class ReLU:
    def forward(self, x, training):
        if training:
            self.positive = x > 0
        return np.maximum(x, 0)

    def backward(self, grad_output):
        return grad_output * self.positive


class LeakyReLU:
    slope = 0.01

    def forward(self, x, training):
        positive = x > 0
        if training:
            self.positive = positive
        return np.where(positive, x, self.slope * x)

    def backward(self, grad_output):
        return grad_output * np.where(self.positive, 1, self.slope).astype(grad_output.dtype)


class Tanh:
    def forward(self, x, training):
        output = np.tanh(x)
        if training:
            self.output = output
        return output

    def backward(self, grad_output):
        return grad_output * (1 - self.output ** 2)


ACTIVATIONS = {"relu": ReLU, "leaky_relu": LeakyReLU, "tanh": Tanh}


@dataclass(frozen=True)
class CNNConfig:
    channels: tuple[int, ...] = (8, 16, 24)
    activation: str = "relu"
    pool_after: tuple[int, ...] = (1, 2)

    def __post_init__(self):
        if not self.channels or any(channel < 1 for channel in self.channels):
            raise ValueError("Specify at least one convolution with positive channel counts.")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {self.activation}")
        if len(set(self.pool_after)) != len(self.pool_after) or any(
            not 1 <= index <= len(self.channels) for index in self.pool_after
        ):
            raise ValueError("Pool positions must be unique convolution indices starting at 1.")
        if 28 // 2 ** len(self.pool_after) < 1:
            raise ValueError("Too many pooling stages for 28x28 images.")


class Flatten:
    def forward(self, x, training):
        if training:
            self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, grad_output):
        return grad_output.reshape(self.shape)


class Linear:
    def __init__(self, in_features, out_features, rng, dtype):
        shape = (in_features, out_features)
        self.weight = (
            rng.standard_normal(shape) * np.sqrt(1 / in_features)
        ).astype(dtype)
        self.bias = np.zeros(out_features, dtype=dtype)

    def forward(self, x, training):
        if training:
            self.input = x
        return x @ self.weight + self.bias

    def backward(self, grad_output):
        self.grad_weight = self.input.T @ grad_output
        self.grad_bias = grad_output.sum(axis=0)
        return grad_output @ self.weight.T


def cross_entropy(logits, labels, backward=False):
    """Return mean cross-entropy and, on request, its logit gradient."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponents = np.exp(shifted)
    normalizer = exponents.sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    loss = float((np.log(normalizer[:, 0]) - shifted[rows, labels]).mean())
    gradient = None
    if backward:
        gradient = exponents / normalizer
        gradient[rows, labels] -= 1
        gradient /= len(labels)
    return loss, gradient


class CNN:
    def __init__(self, config=CNNConfig(), seed=42, dtype=np.float32):
        self.config = config
        rng = np.random.default_rng(seed)
        self.layers = []
        self.trainable = {}
        in_channels, side = 1, 28
        for index, out_channels in enumerate(config.channels, start=1):
            conv = Conv2D(in_channels, out_channels, 3, rng, dtype, padding=1)
            self.trainable[f"conv{index}"] = conv
            self.layers.extend((conv, ACTIVATIONS[config.activation]()))
            if index in config.pool_after:
                self.layers.append(AveragePool2D())
                side //= 2
            in_channels = out_channels
        classifier = Linear(in_channels * side * side, 10, rng, dtype)
        self.layers.extend((Flatten(), classifier))
        self.trainable["classifier"] = classifier

    def forward(self, x, training=False):
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, gradient):
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient

    def step(self, learning_rate):
        for layer in self.trainable.values():
            layer.weight -= learning_rate * layer.grad_weight
            layer.bias -= learning_rate * layer.grad_bias

    def state_dict(self):
        return {
            f"{name}_{parameter}": getattr(layer, parameter)
            for name, layer in self.trainable.items()
            for parameter in ("weight", "bias")
        }

    @property
    def parameter_count(self):
        return sum(parameter.size for parameter in self.state_dict().values())

    def save(self, path):
        np.savez(
            path, channels=self.config.channels, activation=self.config.activation,
            pool_after=np.array(self.config.pool_after, dtype=int), **self.state_dict(),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            config = CNNConfig(
                tuple(data["channels"].tolist()), data["activation"].item(),
                tuple(data["pool_after"].tolist()),
            )
            model = cls(config, dtype=data["conv1_weight"].dtype)
            for name, parameter in model.state_dict().items():
                parameter[...] = data[name]
        return model

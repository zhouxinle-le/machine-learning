"""Numerical gradient checks and a small Fashion-MNIST overfitting check."""

import numpy as np

from experiment import evaluate, train_epoch
from fashion_mnist import load_fashion_mnist, stratified_split
from model import ACTIVATIONS, CNN, CNNConfig, Conv2D, cross_entropy


def check_gradients():
    rng = np.random.default_rng(7)
    conv = Conv2D(2, 1, 2, rng, np.float64)
    conv.weight.fill(1)
    image = np.arange(18, dtype=np.float64).reshape(1, 2, 3, 3)
    expected = np.array([[[[52, 60], [76, 84]]]])
    np.testing.assert_allclose(conv.forward(image, training=False), expected)

    for activation in ACTIVATIONS:
        config = CNNConfig(channels=(3, 4, 5), activation=activation, pool_after=(1, 2, 3))
        error = check_model_gradient(CNN(config, dtype=np.float64), rng)
        print(f"{activation}: maximum absolute gradient error {error:.2e}", flush=True)
    print("Forward and gradient checks passed.", flush=True)


def check_model_gradient(model, rng):
    x = rng.standard_normal((2, 1, 28, 28))
    labels = np.array([3, 7])
    scores = model.forward(x, training=True)
    assert scores.shape == (2, 10)
    _, delta = cross_entropy(scores, labels, backward=True)
    input_gradient = model.backward(delta)
    gradients = {"input": (x, input_gradient)}
    for name, layer in model.trainable.items():
        gradients[f"{name}.weight"] = (layer.weight, layer.grad_weight)
        gradients[f"{name}.bias"] = (layer.bias, layer.grad_bias)

    epsilon = 1e-6
    max_error = 0.0
    for name, (values, analytical) in gradients.items():
        # Check both random coordinates and those with the largest gradients.
        random_ids = rng.choice(values.size, min(6, values.size), replace=False)
        strongest_ids = np.argsort(np.abs(analytical), axis=None)[-3:]
        for flat_id in np.union1d(random_ids, strongest_ids):
            index = np.unravel_index(flat_id, values.shape)
            original = values[index]
            try:
                values[index] = original + epsilon
                plus, _ = cross_entropy(model.forward(x), labels)
                values[index] = original - epsilon
                minus, _ = cross_entropy(model.forward(x), labels)
            finally:
                values[index] = original
            numeric = (plus - minus) / (2 * epsilon)
            np.testing.assert_allclose(
                analytical[index], numeric, rtol=1e-4, atol=2e-7,
                err_msg=f"Gradient mismatch for {name}{index}",
            )
            max_error = max(max_error, abs(analytical[index] - numeric))
    return max_error


def check_overfit(data_dir):
    rng = np.random.default_rng(42)
    images, labels = load_fashion_mnist(data_dir)
    ids, _ = stratified_split(labels, 32, rng)
    data = images[ids], labels[ids]
    model = CNN(seed=42)
    initial_loss, _, _ = evaluate(model, data, 32)
    for epoch in range(1, 101):
        train_epoch(model, data, 8, 0.05, rng)
        loss, accuracy, _ = evaluate(model, data, 32)
        if accuracy >= 0.95 and loss < initial_loss * 0.25:
            print(
                f"32-image overfit check passed after {epoch} epochs: "
                f"loss {initial_loss:.4f} -> {loss:.4f}, accuracy {accuracy:.2%}.",
                flush=True,
            )
            return
    raise RuntimeError(f"Overfit check failed: loss {loss:.4f}, accuracy {accuracy:.2%}.")

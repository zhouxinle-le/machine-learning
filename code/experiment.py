"""Training, validation-based model selection, and test-set analysis."""

import csv
from dataclasses import asdict
import json
from time import perf_counter

import numpy as np

from fashion_mnist import CLASSES, load_fashion_mnist, prepare_training_data
from model import CNN, CNNConfig, cross_entropy


MODELS = {
    "base": CNNConfig(),
    "shallow": CNNConfig(channels=(8, 16)),
    "wide": CNNConfig(channels=(12, 24, 32)),
    "leaky_relu": CNNConfig(activation="leaky_relu"),
    "tanh": CNNConfig(activation="tanh"),
}


def normalize(images):
    return images.astype(np.float32) / np.float32(255)


def train_epoch(model, data, batch_size, learning_rate, rng):
    images, labels = data
    order = rng.permutation(len(labels))
    loss_sum, hits = 0.0, 0
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        targets = labels[ids]
        logits = model.forward(normalize(images[ids]), training=True)
        loss, gradient = cross_entropy(logits, targets, backward=True)
        if not np.isfinite(loss):
            raise FloatingPointError("Training loss diverged. Try a smaller learning rate.")
        model.backward(gradient)
        model.step(learning_rate)
        loss_sum += loss * len(ids)
        hits += np.count_nonzero(logits.argmax(axis=1) == targets)
    return loss_sum / len(labels), hits / len(labels)


def evaluate(model, data, batch_size):
    images, labels = data
    loss_sum = 0.0
    predictions = np.empty(len(labels), dtype=np.int64)
    for start in range(0, len(labels), batch_size):
        batch = slice(start, start + batch_size)
        logits = model.forward(normalize(images[batch]))
        loss, _ = cross_entropy(logits, labels[batch])
        loss_sum += loss * len(labels[batch])
        predictions[batch] = logits.argmax(axis=1)
    return loss_sum / len(labels), float(np.mean(predictions == labels)), predictions


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(model_name, config, seed, args, train, validation):
    out = args.out
    model = CNN(config, seed)
    rng = np.random.default_rng(seed)
    run_dir = out / f"{model_name}_seed_{seed}"
    run_dir.mkdir()
    checkpoint = run_dir / "best_model.npz"
    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        train_loss, train_acc = train_epoch(model, train, args.batch_size, args.lr, rng)
        train_seconds = perf_counter() - started
        val_loss, val_acc, _ = evaluate(model, validation, args.batch_size)
        row = {
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
            "val_loss": val_loss, "val_accuracy": val_acc, "train_seconds": train_seconds,
        }
        history.append(row)
        if best is None or (val_acc, -val_loss) > (best["val_accuracy"], -best["val_loss"]):
            best = row
            model.save(checkpoint)
        write_csv(run_dir / "history.csv", history)
        print(
            f"{model_name}/{seed} epoch {epoch:02d}/{args.epochs}  "
            f"train loss {train_loss:.4f} acc {train_acc:.2%}  "
            f"val loss {val_loss:.4f} acc {val_acc:.2%}  train {train_seconds:.2f}s",
            flush=True,
        )
    return {
        "model": model_name, "seed": seed, "parameters": model.parameter_count,
        "best_epoch": best["epoch"], "best_val_accuracy": best["val_accuracy"],
        "best_val_loss": best["val_loss"],
        "train_seconds": sum(row["train_seconds"] for row in history),
        "checkpoint": checkpoint.relative_to(out).as_posix(),
    }, history


def plot_history(path, histories, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, runs in histories.items():
        epochs = [row["epoch"] for row in runs[0]]
        for axis, metric in zip(axes, ("train_loss", "val_accuracy")):
            values = np.mean([[row[metric] for row in history] for history in runs], axis=0)
            axis.plot(epochs, values, ".-", label=name)
    for axis, label in zip(axes, ("Training loss", "Validation accuracy")):
        axis.set(xlabel="Epoch", ylabel=label, xticks=epochs)
        axis.legend()
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze_test(out, chosen, data, batch_size, plt):
    images, labels = data
    model = CNN.load(out / chosen["checkpoint"])
    loss, accuracy, predictions = evaluate(model, data, batch_size)
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (labels, predictions), 1)
    with (out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("true/predicted", *CLASSES))
        writer.writerows((name, *row) for name, row in zip(CLASSES, confusion))

    fig, axis = plt.subplots(figsize=(6.5, 5.8), layout="constrained")
    image = axis.imshow(confusion, cmap="Blues")
    for truth in range(10):
        for prediction in range(10):
            count = confusion[truth, prediction]
            color = "white" if count > confusion.max() / 2 else "black"
            axis.text(prediction, truth, str(count), ha="center", va="center", color=color)
    axis.set(xlabel="Predicted class", ylabel="True class")
    axis.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    axis.set_yticks(range(10), CLASSES)
    fig.colorbar(image, ax=axis, label="Test images")
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    errors = np.flatnonzero(predictions != labels)
    with (out / "misclassified.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("test_index", "true_class", "predicted_class"))
        writer.writerows((index, CLASSES[labels[index]], CLASSES[predictions[index]]) for index in errors)
    if errors.size:
        rng = np.random.default_rng(chosen["seed"])
        examples = rng.choice(errors, size=min(len(errors), 16), replace=False)
        fig, axes = plt.subplots(4, 4, figsize=(8, 8), layout="constrained")
        for axis in axes.flat:
            axis.axis("off")
        for axis, index in zip(axes.flat, examples):
            axis.imshow(images[index, 0], cmap="gray", vmin=0, vmax=255)
            axis.set_title(
                f"True: {CLASSES[labels[index]]}\nPred: {CLASSES[predictions[index]]}", fontsize=9,
            )
        fig.savefig(out / "misclassified.png", dpi=160)
        plt.close(fig)

    return {
        "model": chosen["model"], "seed": chosen["seed"], "checkpoint": chosen["checkpoint"],
        "samples": len(labels), "loss": loss, "accuracy": accuracy, "errors": len(errors),
    }


def run_experiment(args, configs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train, validation = prepare_training_data(args.data_dir, args.split_seed, quick=args.quick)
    if args.quick:
        print("Quick run: 2,048 training and 512 validation images.", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "split_seed": args.split_seed, "seeds": args.seeds,
        "models": {name: asdict(model_config) for name, model_config in configs.items()},
        "quick": args.quick, "train_samples": len(train[1]), "val_samples": len(validation[1]),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    runs, comparison = [], []
    histories = {}
    for model_name, model_config in configs.items():
        model_runs = []
        histories[model_name] = []
        for seed in args.seeds:
            result, history = fit(model_name, model_config, seed, args, train, validation)
            histories[model_name].append(history)
            model_runs.append(result)
        runs.extend(model_runs)
        accuracies = [row["best_val_accuracy"] for row in model_runs]
        comparison.append({
            "model": model_name, "layers": len(model_config.channels),
            "channels": "-".join(map(str, model_config.channels)),
            "activation": model_config.activation,
            "parameters": model_runs[0]["parameters"], "runs": len(accuracies),
            "mean_best_val_accuracy": float(np.mean(accuracies)),
            "std_best_val_accuracy": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else "",
            "mean_train_seconds": float(np.mean([row["train_seconds"] for row in model_runs])),
        })
    write_csv(args.out / "runs.csv", runs)
    write_csv(args.out / "comparison.csv", comparison)
    plot_history(args.out / "curves.png", histories, plt)

    best_config = max(comparison, key=lambda row: row["mean_best_val_accuracy"])
    # Evaluate the first predeclared seed of the winning configuration.
    chosen = next(row for row in runs if row["model"] == best_config["model"])
    test_data = load_fashion_mnist(args.data_dir, test=True)
    test_metrics = analyze_test(args.out, chosen, test_data, args.batch_size, plt)
    (args.out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(
        f"Test ({chosen['model']}/{chosen['seed']}): "
        f"{test_metrics['accuracy']:.2%} accuracy, {test_metrics['errors']} errors. "
        f"Outputs: {args.out}",
        flush=True,
    )

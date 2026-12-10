"""Inspect errors of the trained baseline CNN without updating its weights."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from experiment import MODELS, normalize, write_csv
from fashion_mnist import CLASSES, load_fashion_mnist
from main import DEFAULT_DATA
from model import AveragePool2D, CNN, ReLU, cross_entropy


BATCH_SIZE = 64
PATCH_SIZE = 8
GRID_STEP = 4
FOCUS_COLOR = "#d35325"
CONTROL_COLOR = "#159078"


def predict(model, images):
    return np.concatenate([
        model.forward(images[i:i + BATCH_SIZE])
        for i in range(0, len(images), BATCH_SIZE)
    ])


def trace_features(model, inputs):
    features = []
    for layer in model.layers:
        inputs = layer.forward(inputs, training=False)
        if isinstance(layer, (ReLU, AveragePool2D)):
            features.append(inputs)
    return features, inputs


def contribution_map(classifier, features, truth, wrong, logits):
    """Decompose the wrong-minus-true logit margin over the final feature grid."""
    weight_difference = classifier.weight[:, wrong] - classifier.weight[:, truth]
    contributions = (features * weight_difference.reshape(features.shape[1:])).sum(axis=1)
    bias_difference = classifier.bias[wrong] - classifier.bias[truth]
    np.testing.assert_allclose(
        contributions.sum(axis=(1, 2)) + bias_difference,
        logits[:, wrong] - logits[:, truth], rtol=1e-4, atol=3e-5,
    )
    return contributions


def choose_patches(images, contributions):
    """Choose a high-contribution patch and a nonoverlapping brightness-matched control."""
    side = images.shape[-1]
    starts = np.arange(0, side - PATCH_SIZE + 1, GRID_STEP)
    rows, columns = np.meshgrid(starts, starts, indexing="ij")
    locations = np.column_stack((rows.ravel(), columns.ravel()))

    # Each input-space window is assigned the corresponding nominal final-grid cells.
    cells = PATCH_SIZE // GRID_STEP
    scores = sliding_window_view(contributions, (cells, cells), axis=(1, 2))
    scores = scores.sum(axis=(-1, -2)).reshape(len(images), -1)
    brightness = sliding_window_view(images[:, 0], (PATCH_SIZE, PATCH_SIZE), axis=(1, 2))
    brightness = brightness[:, ::GRID_STEP, ::GRID_STEP].mean(axis=(-1, -2)).reshape(scores.shape)

    focus = locations[scores.argmax(axis=1)]
    controls = []
    for row, (target, relevance, intensities) in enumerate(zip(focus, scores, brightness)):
        disjoint = np.any(np.abs(locations - target) >= PATCH_SIZE, axis=1)
        available = np.flatnonzero(disjoint)
        ordered = available[np.argsort(np.abs(relevance[available]), kind="stable")]
        low_relevance = ordered[:(len(ordered) + 1) // 2]
        focus_intensity = intensities[scores[row].argmax()]
        best = low_relevance[np.argmin(np.abs(intensities[low_relevance] - focus_intensity))]
        controls.append(locations[best])
    return focus, np.asarray(controls)


def masked_images(images, positions):
    masked = images.copy()
    for image, (row, col) in zip(masked, positions):
        image[:, row:row + PATCH_SIZE, col:col + PATCH_SIZE] = 0
    return masked


def representative_ids(indices, margins):
    """Choose samples near the 20th, 50th and 80th percentiles of a group's margin."""
    order = indices[np.argsort(margins[indices], kind="stable")]
    ranks = np.unique(np.floor((len(order) - 1) * np.array([0.2, 0.5, 0.8])).astype(int))
    return order[ranks] if len(order) else order


def save_figure(fig, path):
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_confusion(matrix, path):
    fig, axis = plt.subplots(figsize=(7, 6.2), layout="constrained")
    display = axis.imshow(matrix, cmap="Blues")
    for truth, row in enumerate(matrix):
        for prediction, count in enumerate(row):
            color = "white" if count > matrix.max() / 2 else "black"
            axis.text(prediction, truth, str(count), ha="center", va="center", color=color)
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=90, va="center", ha="right", rotation_mode="anchor")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set(xlabel="Predicted class", ylabel="True class", title="Baseline CNN on Fashion-MNIST")
    fig.colorbar(display, ax=axis, label="Test images", shrink=0.82)
    save_figure(fig, path)


def plot_features(model, inputs, labels, predicted, true_class, wrong_class, path):
    features, _ = trace_features(model, inputs)
    # Select channels using pooled sample energy, shared across all three sample groups.
    channels = [int(np.argmax((features[i] ** 2).mean(axis=(0, 2, 3)))) for i in (0, 2, 4)]
    layer_ids = (0, 0, 1, 1, 2)
    maxima = [float(features[i][:, ch].max()) or 1.0 for i, ch in zip((0, 2, 4), channels)]
    stages = ("ReLU 1", "Pool 1", "ReLU 2", "Pool 2", "ReLU 3")
    headings = ["Input"] + [
        f"{stage}\n{maps.shape[2]}×{maps.shape[3]}, ch {channels[layer] + 1}"
        for stage, maps, layer in zip(stages, features, layer_ids)
    ]
    fig, axes = plt.subplots(len(inputs), 6, figsize=(9.4, 1.2 * len(inputs) + 0.85), squeeze=False)
    fig.subplots_adjust(left=0.195, right=0.987, top=1 - 0.9 / fig.get_figheight(), bottom=0.025,
                        wspace=0.33, hspace=0.13)
    fig.suptitle(f"Feature maps: {true_class} → {wrong_class}", y=0.985)
    for column, heading in enumerate(headings):
        axes[0, column].set_title(heading)
    for row, (image, true_label, pred_label) in enumerate(zip(inputs, labels, predicted)):
        axes[row, 0].imshow(image[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[row, 0].text(-0.14, 0.5, f"True: {CLASSES[true_label]}\nPred: {CLASSES[pred_label]}",
                          transform=axes[row, 0].transAxes, ha="right", va="center")
        for axis, maps, layer in zip(axes[row, 1:], features, layer_ids):
            axis.imshow(maps[row, channels[layer]], cmap="viridis", vmin=0, vmax=maxima[layer],
                        interpolation="nearest")
        for axis in axes[row]:
            axis.set_axis_off()
    save_figure(fig, path)


def plot_occlusion(images, maps, focus, control, margins, focus_delta, control_delta, ids, pair_label, path):
    point_count = len(ids)
    fig, axes = plt.subplots(point_count, 4, figsize=(8.6, 1.65 * point_count + 1.6), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.965, top=0.86, bottom=0.18, wspace=0.10, hspace=0.37)
    fig.suptitle(f"Occlusion: {pair_label}", y=0.977)
    titles = ("Input and patches", "Logit contribution", "Focus masked", "Control masked")
    limit = float(np.abs(maps[ids]).max()) or 1.0
    focus_masks = masked_images(images[ids], focus[ids])
    control_masks = masked_images(images[ids], control[ids])
    for row, index in enumerate(ids):
        panels = axes[row]
        for axis, data in zip(panels[[0, 2, 3]], (images[index], focus_masks[row], control_masks[row])):
            axis.imshow(data[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        display = panels[1].imshow(maps[index], cmap="RdBu_r", vmin=-limit, vmax=limit,
                                   interpolation="nearest", extent=(-0.5, 27.5, 27.5, -0.5))
        for color, locations in ((FOCUS_COLOR, focus), (CONTROL_COLOR, control)):
            y, x = locations[index]
            panels[0].add_patch(Rectangle((x - 0.5, y - 0.5), PATCH_SIZE, PATCH_SIZE,
                                          fill=False, edgecolor=color, linewidth=1.4))
        panels[0].set_xlabel(f"Original margin {margins[index]:+.2f}")
        panels[2].set_xlabel(f"Margin drop {focus_delta[index]:+.2f}", color=FOCUS_COLOR)
        panels[3].set_xlabel(f"Margin drop {control_delta[index]:+.2f}", color=CONTROL_COLOR)
        for axis in panels:
            axis.set(xticks=[], yticks=[])
    for axis, title in zip(axes[0], titles):
        axis.set_title(title)
    color_axis = fig.add_axes((0.35, 0.079, 0.30, 0.024), label="<colorbar contribution>")
    fig.colorbar(display, cax=color_axis, orientation="horizontal").set_label("Spatial contribution to wrong-minus-true logit")
    save_figure(fig, path)


def analyze_pair(model, images, labels, scores, predictions, truth, wrong, prefix):
    margins = scores[:, wrong] - scores[:, truth]
    error_ids = np.flatnonzero((labels == truth) & (predictions == wrong))
    errors = images[error_ids]
    features, traced_scores = trace_features(model, errors)
    contributions = contribution_map(model.trainable["classifier"], features[-1], truth, wrong, traced_scores)
    focus, control = choose_patches(errors, contributions)
    focus_scores = predict(model, masked_images(errors, focus))
    control_scores = predict(model, masked_images(errors, control))
    original_scores = scores[error_ids]
    focus_score_changes = focus_scores - original_scores
    control_score_changes = control_scores - original_scores
    original = margins[error_ids]
    focus_delta = focus_score_changes[:, truth] - focus_score_changes[:, wrong]
    control_delta = control_score_changes[:, truth] - control_score_changes[:, wrong]
    focus_predictions, control_predictions = focus_scores.argmax(axis=1), control_scores.argmax(axis=1)

    true_name, wrong_name = CLASSES[truth], CLASSES[wrong]
    correct = labels == predictions
    error_examples = representative_ids(error_ids, margins)
    selected = np.concatenate((
        representative_ids(np.flatnonzero(correct & (labels == truth)), margins),
        error_examples,
        representative_ids(np.flatnonzero(correct & (labels == wrong)), margins),
    ))
    plot_features(model, images[selected], labels[selected], predictions[selected], true_name, wrong_name,
                  prefix.with_name(prefix.name + "_features.png"))
    plot_occlusion(errors, contributions, focus, control, original, focus_delta, control_delta,
                   np.searchsorted(error_ids, error_examples), f"{true_name} → {wrong_name}",
                   prefix.with_name(prefix.name + "_occlusion.png"))

    rows = []
    for i, index in enumerate(error_ids):
        rows.append({
            "test_index": int(index), "true_class": true_name, "wrong_class": wrong_name,
            "original_margin": float(original[i]),
            "focus_row": int(focus[i, 0]), "focus_column": int(focus[i, 1]),
            "control_row": int(control[i, 0]), "control_column": int(control[i, 1]),
            "focus_margin_drop": float(focus_delta[i]), "control_margin_drop": float(control_delta[i]),
            "focus_true_logit_change": float(focus_score_changes[i, truth]),
            "focus_wrong_logit_change": float(focus_score_changes[i, wrong]),
            "control_true_logit_change": float(control_score_changes[i, truth]),
            "control_wrong_logit_change": float(control_score_changes[i, wrong]),
            "focus_prediction": CLASSES[focus_predictions[i]], "control_prediction": CLASSES[control_predictions[i]],
        })
    summary = {
        "true_class": true_name, "wrong_class": wrong_name, "errors": len(error_ids),
        "focus_median_drop": float(np.median(focus_delta)), "control_median_drop": float(np.median(control_delta)),
        "median_paired_drop_difference": float(np.median(focus_delta - control_delta)),
        "focus_median_true_logit_change": float(np.median(focus_score_changes[:, truth])),
        "focus_median_wrong_logit_change": float(np.median(focus_score_changes[:, wrong])),
        "focus_drop_larger": int(np.count_nonzero(focus_delta > control_delta)),
        "focus_restored_true_class": int(np.count_nonzero(focus_predictions == truth)),
        "control_restored_true_class": int(np.count_nonzero(control_predictions == truth)),
        "example_test_indices": " ".join(map(str, error_examples)),
    }
    return summary, rows


def run(args):
    model = CNN.load(args.checkpoint)
    if model.config != MODELS["base"]:
        raise ValueError("The checkpoint must use the baseline CNN configuration.")
    images, labels = load_fashion_mnist(args.data_dir, test=True)
    images = normalize(images)
    scores = predict(model, images)
    predictions = scores.argmax(axis=1)
    loss, _ = cross_entropy(scores, labels)
    classes = len(CLASSES)
    confusion = np.bincount(classes * labels.astype(int) + predictions, minlength=classes ** 2)
    confusion = confusion.reshape(classes, classes)
    pairs = [(i, j) for i, j in zip(*np.nonzero(confusion)) if i != j]
    pairs.sort(key=lambda pair: (-confusion[pair], *pair))
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = {
        "checkpoint": str(args.checkpoint), "samples": len(labels), "test_loss": loss,
        "test_accuracy": float(np.mean(predictions == labels)), "errors": int(np.count_nonzero(predictions != labels)),
        "occlusion_patch_size": PATCH_SIZE, "occlusion_fill": 0, "nominal_grid_step": GRID_STEP,
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out / "confusion_matrix.csv", [
        {"true_class": name, **{label: int(count) for label, count in zip(CLASSES, row)}}
        for name, row in zip(CLASSES, confusion)
    ])
    plot_confusion(confusion, args.out / "confusion_matrix.png")
    print(f"Baseline: {metrics['test_accuracy']:.2%} accuracy, {metrics['errors']} errors.", flush=True)
    summaries, observations = [], []
    for rank, (truth, wrong) in enumerate(pairs[:args.pairs], 1):
        summary, rows = analyze_pair(model, images, labels, scores, predictions, truth, wrong,
                                     args.out / f"pair_{rank:02d}")
        summaries.append(summary)
        observations.extend(rows)
        print(f"{summary['true_class']} -> {summary['wrong_class']}: {summary['errors']} errors.", flush=True)
    if summaries:
        write_csv(args.out / "pair_summary.csv", summaries)
        write_csv(args.out / "occlusion_samples.csv", observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Baseline best_model.npz path.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, required=True, help="New directory for analysis output.")
    parser.add_argument("--pairs", type=int, default=3, help="Number of directed confusions to analyze.")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive.")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    run(args)


if __name__ == "__main__":
    main()

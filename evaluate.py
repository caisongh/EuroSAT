import numpy as np
from typing import Dict, Tuple

from data import batch_iterator
from model import CrossEntropyLoss, MLP, Tensor


def evaluate_model(model: MLP, features: np.ndarray, labels: np.ndarray, batch_size: int = 128) -> Dict[str, float]:
    loss_fn = CrossEntropyLoss()
    losses = []
    correct = 0
    total = 0

    for X_batch, y_batch in batch_iterator(features, labels, batch_size, shuffle=False):
        x = Tensor(X_batch, requires_grad=False)
        logits = model(x)
        loss = loss_fn(logits, y_batch)
        losses.append(float(loss.data))
        predictions = np.argmax(logits.data, axis=1)
        correct += int((predictions == y_batch).sum())
        total += len(y_batch)

    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(correct / total),
    }


def confusion_matrix(model: MLP, features: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int32)
    for X_batch, y_batch in batch_iterator(features, labels, 128, shuffle=False):
        x = Tensor(X_batch, requires_grad=False)
        logits = model(x)
        predictions = np.argmax(logits.data, axis=1)
        for true_label, predicted_label in zip(y_batch, predictions):
            matrix[true_label, predicted_label] += 1
    return matrix


def classification_report(model: MLP, features: np.ndarray, labels: np.ndarray, class_names: list[str]) -> str:
    matrix = confusion_matrix(model, features, labels, len(class_names))
    lines = ["confusion_matrix"]
    lines.append("\t" + "\t".join(class_names))
    for idx, cls in enumerate(class_names):
        row = "\t".join(str(x) for x in matrix[idx])
        lines.append(f"{cls}\t{row}")
    return "\n".join(lines)


def save_confusion_matrix(
    matrix: np.ndarray, class_names: list[str], output_dir: str, basename: str = "confusion_matrix"
) -> dict:
    """Save confusion matrix to .npy, .csv and a heatmap png. Returns paths."""
    import os
    import csv
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    npy_path = os.path.join(output_dir, f"{basename}.npy")
    csv_path = os.path.join(output_dir, f"{basename}.csv")
    png_path = os.path.join(output_dir, f"{basename}.png")

    # save .npy
    np.save(npy_path, matrix)

    # save .csv with header
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([""] + class_names)
        for idx, cls in enumerate(class_names):
            writer.writerow([cls] + matrix[idx].tolist())

    # save heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)), xticklabels=class_names, yticklabels=class_names, xlabel="Predicted", ylabel="True", title="Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, format(matrix[i, j], "d"), ha="center", va="center", color="white" if matrix[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    return {"npy": npy_path, "csv": csv_path, "png": png_path}

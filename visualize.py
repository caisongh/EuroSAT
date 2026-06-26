import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history: Dict[str, list], output_dir: str, show: bool = False) -> str:
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["train_loss"], label="train loss", marker="o")
    axes[0].plot(history["val_loss"], label="val loss", marker="o")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history["val_accuracy"], label="val accuracy", marker="o", color="tab:green")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    path = os.path.join(output_dir, "training_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


def visualize_first_layer_weights(
    model,
    image_size: Tuple[int, int],
    output_dir: str,
    num_visualize: int = 16,
    show: bool = False,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    first_layer = model.layers[0]
    weights = first_layer.W.data

    height, width = image_size
    input_dim, output_dim = weights.shape
    expected_dim = height * width * 3
    if input_dim != expected_dim:
        raise ValueError(
            f"Expected first layer input dimension {expected_dim}, got {input_dim}."
        )

    num_vis = min(num_visualize, output_dim)
    feature_images = []
    for idx in range(num_vis):
        kernel = weights[:, idx].reshape(3, height, width).transpose(1, 2, 0)
        kernel = kernel - kernel.min()
        kernel = kernel / (kernel.max() + 1e-8)
        feature_images.append(kernel)

    grid_size = int(np.ceil(np.sqrt(num_vis)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 2.5, grid_size * 2.5))
    axes = axes.flatten()
    for axis_idx, axis in enumerate(axes):
        axis.axis("off")
        if axis_idx < num_vis:
            axis.imshow(feature_images[axis_idx])
            axis.set_title(f"unit {axis_idx}", fontsize=8)
    path = os.path.join(output_dir, "first_layer_weights.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path

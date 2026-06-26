import os
import random
from typing import Iterator, List, Optional, Tuple

import numpy as np
try:
    from PIL import Image
except ImportError as exc:
    raise ImportError(
        "Pillow is required to load EuroSAT images. Install it with `pip install pillow`."
    ) from exc


class EuroSATDataset:
    def __init__(
        self,
        root_dir: str,
        image_size: Tuple[int, int] = (64, 64),
        normalize: bool = True,
        seed: int = 42,
    ):
        self.root_dir = root_dir
        self.image_size = image_size
        self.normalize = normalize
        self.seed = seed
        self.features: List[np.ndarray] = []
        self.labels: List[int] = []
        self.class_names: List[str] = []

    def load(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        self.features = []
        self.labels = []
        self.class_names = sorted(
            [name for name in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, name))]
        )
        for class_index, class_name in enumerate(self.class_names):
            class_folder = os.path.join(self.root_dir, class_name)
            image_files = sorted(
                [os.path.join(class_folder, f) for f in os.listdir(class_folder) if os.path.isfile(os.path.join(class_folder, f))]
            )
            for image_path in image_files:
                self.features.append(self._load_image(image_path))
                self.labels.append(class_index)

        if self.normalize:
            self.features = [x.astype(np.float32) / 255.0 for x in self.features]

        return self.get_data()

    def _load_image(self, path: str) -> np.ndarray:
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != self.image_size:
                image = image.resize(self.image_size, Image.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32)
            return pixels.reshape(-1)

    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.stack(self.features).astype(np.float32), np.array(self.labels, dtype=np.int64)

    def split(
        self,
        train_fraction: float = 0.7,
        val_fraction: float = 0.15,
        test_fraction: float = 0.15,
        shuffle: bool = True,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        if not self.features or not self.labels:
            self.load()

        if not np.isclose(train_fraction + val_fraction + test_fraction, 1.0):
            raise ValueError("train_fraction, val_fraction, and test_fraction must sum to 1.0")

        rng = np.random.RandomState(self.seed)
        indices = np.arange(len(self.features))
        if shuffle:
            rng.shuffle(indices)

        train_end = int(train_fraction * len(indices))
        val_end = train_end + int(val_fraction * len(indices))

        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]

        X = np.stack(self.features)
        y = np.array(self.labels, dtype=np.int64)

        return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx]), (X[test_idx], y[test_idx])


def batch_iterator(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    if shuffle:
        order = np.random.permutation(len(features))
    else:
        order = np.arange(len(features))

    for start in range(0, len(features), batch_size):
        batch_indices = order[start : start + batch_size]
        yield features[batch_indices], labels[batch_indices]

from typing import Tuple

import numpy as np

import time
from data import batch_iterator
from model import CrossEntropyLoss, MLP, Tensor


class Trainer:
    def __init__(
        self,
        model: MLP,
        learning_rate: float = 0.01,
        batch_size: int = 64,
        num_epochs: int = 15,
        weight_decay: float = 0.0,
        early_stopping: bool = False,
        patience: int = 5,
        min_delta: float = 1e-4,
        min_epochs: int = 5,
        time_limit_minutes: float = 0.0,
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.weight_decay = weight_decay
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs
        self.time_limit_minutes = time_limit_minutes
        self.loss_fn = CrossEntropyLoss()
        self.best_state = None
        self.best_epoch = 0

    def _step(self):
        for param in self.model.parameters():
            if param.grad is None:
                continue
            param.data -= self.learning_rate * (param.grad + self.weight_decay * param.data)

    def train_epoch(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: np.ndarray,
        val_labels: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        train_losses = []
        train_accuracy = []

        for X_batch, y_batch in batch_iterator(train_features, train_labels, self.batch_size, shuffle=True):
            x = Tensor(X_batch, requires_grad=False)
            logits = self.model(x)
            loss = self.loss_fn(logits, y_batch)
            self.model.zero_grad()
            loss.backward()
            self._step()
            train_losses.append(float(loss.data))
            train_accuracy.append(self.loss_fn.accuracy(logits, y_batch))

        val_loss, val_accuracy = self.evaluate(val_features, val_labels)
        return float(np.mean(train_losses)), float(np.mean(train_accuracy)), val_loss, val_accuracy

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: np.ndarray,
        val_labels: np.ndarray,
        verbose: bool = True,
    ) -> Tuple[dict, dict]:
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }
        best_val_loss = float("inf")
        best_val_accuracy = -1.0
        best_state = None
        best_epoch = 0
        patience_counter = 0

        start_time = time.monotonic()
        time_limit_seconds = self.time_limit_minutes * 60.0

        for epoch in range(1, self.num_epochs + 1):
            train_loss, train_acc, val_loss, val_acc = self.train_epoch(
                train_features, train_labels, val_features, val_labels
            )
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_acc)

            improved = val_loss + self.min_delta < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_val_accuracy = val_acc
                best_state = self.model.state_dict()
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose:
                print(
                    f"Epoch {epoch}/{self.num_epochs}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
                )

            elapsed = time.monotonic() - start_time
            if self.time_limit_minutes > 0 and elapsed >= time_limit_seconds:
                if verbose:
                    print(
                        f"Time limit reached at epoch {epoch}. "
                        f"Elapsed {elapsed/60:.2f} minutes, limit {self.time_limit_minutes:.2f} minutes."
                    )
                break

            if self.early_stopping and epoch >= self.min_epochs and patience_counter >= self.patience:
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch}. "
                        f"No validation loss improvement for {patience_counter} epochs."
                    )
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.best_state = best_state
            self.best_epoch = best_epoch

        return history, {
            "final_train_loss": history["train_loss"][-1],
            "final_train_accuracy": history["train_accuracy"][-1],
            "final_val_loss": history["val_loss"][-1],
            "final_val_accuracy": history["val_accuracy"][-1],
            "best_val_accuracy": best_val_accuracy,
            "best_epoch": best_epoch,
        }

    def save_best_model(self, path: str) -> None:
        if self.best_state is None:
            raise ValueError("No best model has been saved because fit() has not completed or no best state was found.")
        np.savez(path, **self.best_state)

    def evaluate(self, features: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
        loss_values = []
        correct = 0
        total = 0

        for X_batch, y_batch in batch_iterator(features, labels, self.batch_size, shuffle=False):
            x = Tensor(X_batch, requires_grad=False)
            logits = self.model(x)
            loss = self.loss_fn(logits, y_batch)
            loss_values.append(float(loss.data))
            correct += int((logits.argmax(axis=1) == y_batch).sum())
            total += len(y_batch)

        return float(np.mean(loss_values)), float(correct / total)

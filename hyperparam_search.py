import itertools
from typing import Any, Dict, Iterable, List, Tuple
import numpy as np
from train import Trainer
from model import MLP


class HyperparameterSearch:
    def __init__(self, parameter_grid: Dict[str, Iterable[Any]]):
        self.parameter_grid = parameter_grid

    def grid_search(
        self,
        input_dim: int,
        output_dim: int,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: np.ndarray,
        val_labels: np.ndarray,
        hidden_dims: List[int],
        num_epochs: int = 6,
        batch_size: int = 64,
    ) -> Tuple[Dict[str, Any], float]:
        best_score = -1.0
        best_config: Dict[str, Any] = {}

        keys = list(self.parameter_grid.keys())
        for values in itertools.product(*(self.parameter_grid[key] for key in keys)):
            params = dict(zip(keys, values))
            model = MLP(input_dim=input_dim, hidden_dims=hidden_dims, output_dim=output_dim, activation=params.get("activation", "relu"))
            trainer = Trainer(
                model=model,
                learning_rate=params["learning_rate"],
                batch_size=params["batch_size"],
                num_epochs=num_epochs,
            )
            trainer.fit(train_features, train_labels, val_features, val_labels, verbose=False)
            metrics = trainer.evaluate(val_features, val_labels)
            val_accuracy = metrics[1]
            print(
                f"grid_search config={params} val_acc={val_accuracy:.4f} val_loss={metrics[0]:.4f}"
            )
            if val_accuracy > best_score:
                best_score = val_accuracy
                best_config = params.copy()

        return best_config, best_score

import argparse
import json
import os
from pprint import pprint

from data import EuroSATDataset
from evaluate import evaluate_model, classification_report
from hyperparam_search import HyperparameterSearch
from model import MLP
from train import Trainer
from visualize import plot_training_history, visualize_first_layer_weights


def parse_args():
    parser = argparse.ArgumentParser(description="EuroSAT MLP classifier from scratch")
    parser.add_argument("--data-dir", type=str, default="EuroSAT_RGB", help="Path to the EuroSAT_RGB folder")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 128], help="Hidden layer sizes")
    parser.add_argument("--learning-rate", type=float, default=0.005, help="Learning rate for SGD")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="L2 weight decay")
    parser.add_argument("--search", action="store_true", help="Run grid search for hyperparameters")
    parser.add_argument(
        "--best-hyperparams",
        type=str,
        default="best_hyperparameters.json",
        help="Path to save or load the best hyperparameters",
    )
    parser.add_argument(
        "--load-best-hyperparams",
        action="store_true",
        help="Load hyperparameters from file instead of searching or using defaults",
    )
    parser.add_argument(
        "--early-stopping",
        action="store_true",
        help="Enable early stopping when validation loss stops improving",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Number of epochs with no improvement before stopping",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum improvement in validation loss to reset early stopping",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=5,
        help="Minimum number of epochs to train before early stopping can trigger",
    )
    parser.add_argument(
        "--time-limit-minutes",
        type=float,
        default=0.0,
        help="Maximum total training time in minutes (0 means no limit)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = os.path.abspath(args.data_dir)

    dataset = EuroSATDataset(root_dir=root, image_size=(64, 64), normalize=True)
    (train_X, train_y), (val_X, val_y), (test_X, test_y) = dataset.split(
        train_fraction=0.7, val_fraction=0.15, test_fraction=0.15, shuffle=True
    )

    input_dim = train_X.shape[1]
    output_dim = len(dataset.class_names)

    best_config = None
    best_config_path = os.path.abspath(args.best_hyperparams)

    if args.load_best_hyperparams:
        if not os.path.exists(best_config_path):
            raise FileNotFoundError(
                f"Hyperparameter file not found: {best_config_path}. Run with --search first or provide a valid file."
            )
        with open(best_config_path, "r", encoding="utf-8") as f:
            best_config = json.load(f)
        print(f"Loaded best hyperparameters from {best_config_path}")
    elif args.search:
        search_space = {
            "learning_rate": [0.01, 0.005, 0.001],
            "batch_size": [64, 128],
            "activation": ["relu", "tanh"],
        }
        searcher = HyperparameterSearch(search_space)
        best_config, best_score = searcher.grid_search(
            input_dim=input_dim,
            output_dim=output_dim,
            train_features=train_X,
            train_labels=train_y,
            val_features=val_X,
            val_labels=val_y,
            hidden_dims=args.hidden_dims,
            num_epochs=6,
            batch_size=args.batch_size,
        )
        print("Best hyperparameter configuration:")
        pprint(best_config)
        print(f"Best validation accuracy: {best_score:.4f}")
        with open(best_config_path, "w", encoding="utf-8") as f:
            json.dump(best_config, f, indent=2, ensure_ascii=False)
        print(f"Saved best hyperparameters to {best_config_path}")
    elif os.path.exists(best_config_path):
        print(
            f"Best hyperparameter file exists at {best_config_path}. Use --load-best-hyperparams to apply it."
        )

    if best_config is not None:
        args.learning_rate = best_config.get("learning_rate", args.learning_rate)
        args.batch_size = best_config.get("batch_size", args.batch_size)
        args.activation = best_config.get("activation", "relu")
    else:
        args.activation = "relu"

    model = MLP(
        input_dim=input_dim,
        hidden_dims=args.hidden_dims,
        output_dim=output_dim,
        activation=getattr(args, "activation", "relu"),
    )
    trainer = Trainer(
        model=model,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        weight_decay=args.weight_decay,
        early_stopping=args.early_stopping,
        patience=args.patience,
        min_delta=args.min_delta,
        min_epochs=args.min_epochs,
        time_limit_minutes=args.time_limit_minutes,
    )

    print("Training model...")
    history, results = trainer.fit(train_X, train_y, val_X, val_y, verbose=True)
    checkpoint_path = os.path.join(os.getcwd(), "best_model.npz")
    trainer.save_best_model(checkpoint_path)
    print(f"Saved best model parameters to {checkpoint_path}, best validation accuracy={results['best_val_accuracy']:.4f} at epoch {results['best_epoch']}")

    print("Evaluating on test set...")
    metrics = evaluate_model(model, test_X, test_y, batch_size=args.batch_size)
    print(f"Test loss: {metrics['loss']:.4f}, Test accuracy: {metrics['accuracy']:.4f}")
    print("Classification report:")
    print(classification_report(model, test_X, test_y, dataset.class_names))

    viz_dir = os.path.join(os.getcwd(), "visualizations")
    curves_path = plot_training_history(history, viz_dir)
    weights_path = visualize_first_layer_weights(model, image_size=(64, 64), output_dir=viz_dir)
    print(f"Saved training curves to {curves_path}")
    print(f"Saved first-layer weight visualizations to {weights_path}")
    # save confusion matrix
    from evaluate import confusion_matrix, save_confusion_matrix

    cm = confusion_matrix(model, test_X, test_y, len(dataset.class_names))
    cm_paths = save_confusion_matrix(cm, dataset.class_names, viz_dir)
    print(f"Saved confusion matrix files: {cm_paths}")


if __name__ == "__main__":
    main()

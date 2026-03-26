"""
Main training script for the Iris ML pipeline with MLflow tracking.

This script:
- Loads the Iris dataset
- Builds a preprocessing pipeline
- Trains multiple models (Logistic Regression, Random Forest)
- Logs parameters, metrics, and models to MLflow
- Prints a comparison of model performance
"""

import os
from typing import Dict

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from .data import load_data
from .models import create_models
from .preprocessing import create_preprocessor


def evaluate_model(y_true, y_pred) -> Dict[str, float]:
    """
    Compute basic classification metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary of metric_name -> value.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }
    return metrics


def log_model_params(model_name: str, model) -> None:
    """
    Log model hyperparameters to MLflow.

    Args:
        model_name: Name of the model (used as prefix).
        model: Instantiated scikit-learn estimator.
    """
    mlflow.log_param("model_name", model_name)

    params = model.get_params()
    for param_name, param_value in params.items():
        mlflow.log_param(f"{model_name}__{param_name}", param_value)


def train_and_log_model(
    model_name: str,
    model,
    preprocessor: Pipeline,
    X_train,
    X_test,
    y_train,
    y_test,
    experiment_name: str = "iris_classification",
) -> Dict[str, float]:
    """
    Train a single model and log to MLflow.

    Args:
        model_name: Name of the model.
        model: Instantiated estimator.
        preprocessor: Preprocessing pipeline.
        X_train, X_test, y_train, y_test: Train/test splits.
        experiment_name: MLflow experiment name.

    Returns:
        Dictionary of evaluation metrics for this model.
    """
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=model_name):
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model),
            ]
        )

        # Log generic configuration parameters
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        # Log model-specific parameters
        log_model_params(model_name, model)

        # Train the model
        pipeline.fit(X_train, y_train)

        # Evaluate on the test set
        y_pred = pipeline.predict(X_test)
        metrics = evaluate_model(y_test, y_pred)

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        # Log the full pipeline as an MLflow model
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
        )

        return metrics


def main() -> None:
    """
    Orchestrate the full training and evaluation workflow.
    """
    # Configure MLflow to use a local directory (mlruns) for tracking.
    tracking_dir = os.path.abspath("mlruns")
    mlflow.set_tracking_uri(f"file:{tracking_dir}")

    experiment_name = "iris_classification"

    # Load data
    X_train, X_test, y_train, y_test = load_data()

    # Create preprocessing pipeline
    preprocessor = create_preprocessor()

    # Define candidate models
    models = create_models()

    all_results: Dict[str, Dict[str, float]] = {}

    # Train and log each model
    for model_name, model in models.items():
        print(f"\n=== Training model: {model_name} ===")
        metrics = train_and_log_model(
            model_name=model_name,
            model=model,
            preprocessor=preprocessor,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            experiment_name=experiment_name,
        )
        all_results[model_name] = metrics

    # Compare models by accuracy
    print("\n=== Model comparison (sorted by accuracy) ===")
    sorted_models = sorted(
        all_results.items(), key=lambda kv: kv[1]["accuracy"], reverse=True
    )
    for rank, (model_name, metrics) in enumerate(sorted_models, start=1):
        print(
            f"{rank}. {model_name} -> "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"precision_macro={metrics['precision_macro']:.4f}, "
            f"recall_macro={metrics['recall_macro']:.4f}, "
            f"f1_macro={metrics['f1_macro']:.4f}"
        )

    print(
        "\nTraining complete. "
        "Run 'mlflow ui --backend-store-uri file:mlruns' to inspect experiments."
    )


if __name__ == "__main__":
    main()


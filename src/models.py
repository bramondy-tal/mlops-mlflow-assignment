"""
Model definitions for the Iris ML pipeline.

Provides a simple factory that returns a dictionary of model
instances to train and compare under MLflow.
"""

from typing import Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def create_models() -> Dict[str, object]:
    """
    Define and return candidate models.

    Returns:
        A mapping from model name to an instantiated scikit-learn estimator.
    """
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=200,
            C=1.0,
            solver="lbfgs",
            multi_class="auto",
            n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
    }
    return models


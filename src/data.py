"""
Data loading and splitting utilities.

Uses the Iris dataset from scikit-learn for a simple,
reproducible classification problem.
"""

from typing import Tuple

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple:
    """
    Load the Iris dataset and split into train and test sets.

    Args:
        test_size: Proportion of the dataset to include in the test split.
        random_state: Seed for reproducible shuffling before splitting.

    Returns:
        X_train, X_test, y_train, y_test
    """
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


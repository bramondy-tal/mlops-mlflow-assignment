"""
Preprocessing utilities for the Iris ML pipeline.

For this dataset we only need feature scaling, but using a separate
preprocessing module keeps the code modular and closer to
real-world MLOps practices.
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_preprocessor() -> Pipeline:
    """
    Create a preprocessing pipeline.

    Returns:
        A scikit-learn Pipeline that scales numeric features.
    """
    preprocessor = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    return preprocessor


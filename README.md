## Iris ML pipeline with MLflow

This repository contains a simple but solid machine learning pipeline built for an MLOps/DevOps style assignment.

**Key features**:
- Uses the Iris public dataset from scikit-learn.
- Preprocessing with `scikit-learn` pipelines.
- Trains and compares two models: Logistic Regression and Random Forest.
- Tracks experiments with MLflow (parameters, metrics, and models).

### Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run training (this will create local MLflow runs in the `mlruns` folder):

```bash
python -m src.train
```

4. Start the MLflow UI to inspect experiments:

```bash
mlflow ui --backend-store-uri file:mlruns
```

Then open the printed URL in your browser.

### Project structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── (optional Jupyter notebooks for EDA)
├── src/
│   ├── __init__.py
│   ├── data.py          # data loading and splitting
│   ├── preprocessing.py # preprocessing pipeline
│   ├── models.py        # model definitions
│   └── train.py         # main MLflow training script
└── mlruns/              # MLflow tracking data (auto-created, gitignored)
```


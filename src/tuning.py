"""Reproducible StreamLoop churn baseline and two-stage tuning workflow."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import randint

RANDOM_STATE = 42
TARGET = "Churn"
DROP_COLUMNS = ["customerID"]
SCORING = "recall"


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load source data and do only structural, non-target-driven cleanup."""
    data = pd.read_csv(path)
    data = data.drop(columns=[c for c in DROP_COLUMNS if c in data.columns])
    data[TARGET] = data[TARGET].astype("string").str.strip().map({"No": 0, "Yes": 1})
    if data[TARGET].isna().any():
        raise ValueError("Target Churn must contain only Yes/No")
    if "TotalCharges" in data:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
    return data


def build_pipeline(X: pd.DataFrame, *, random_state: int = RANDOM_STATE) -> Pipeline:
    """Build preprocessing + default RandomForest classifier in one Pipeline."""
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessor", preprocess),
        ("classifier", RandomForestClassifier(random_state=random_state, n_jobs=1)),
    ])


def evaluate(y_true, y_pred, probabilities) -> dict[str, Any]:
    return {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def run_experiment(data_path: str | Path, *, random_state: int = RANDOM_STATE):
    """Split once; baseline test once, tune on train only, final test once."""
    data = load_dataset(data_path)
    X, y = data.drop(columns=[TARGET]), data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    pipeline = build_pipeline(X_train, random_state=random_state)

    # First test access: default-parameter baseline.
    baseline = pipeline.fit(X_train, y_train)
    baseline_metrics = evaluate(y_test, baseline.predict(X_test), baseline.predict_proba(X_test)[:, 1])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    broad_space = {
        "classifier__n_estimators": randint(100, 501),
        "classifier__max_depth": [None, 5, 8, 12, 16, 20, 30],
        "classifier__min_samples_split": randint(2, 21),
        "classifier__min_samples_leaf": randint(1, 11),
        "classifier__max_features": ["sqrt", "log2", 0.5, 0.8],
        "classifier__class_weight": [None, "balanced", "balanced_subsample"],
    }
    randomized = RandomizedSearchCV(
        pipeline, broad_space, n_iter=18, scoring=SCORING, cv=cv,
        n_jobs=-1, random_state=random_state, refit=True, return_train_score=False,
    )
    randomized.fit(X_train, y_train)

    candidates = pd.DataFrame(randomized.cv_results_).sort_values(
        ["rank_test_score", "std_test_score"], ascending=[True, True]
    )
    top = candidates.head(3)
    # Refine around the randomized best region; random search's best categorical values retained.
    best = randomized.best_params_
    def nearby_int(key: str, low: int, high: int, step: int):
        value = int(best[key])
        return sorted(set(max(low, min(high, value + offset)) for offset in (-step, 0, step)))
    grid_space = {
        "classifier__n_estimators": nearby_int("classifier__n_estimators", 100, 500, 100),
        "classifier__max_depth": [best["classifier__max_depth"]],
        "classifier__min_samples_split": nearby_int("classifier__min_samples_split", 2, 20, 2),
        "classifier__min_samples_leaf": nearby_int("classifier__min_samples_leaf", 1, 10, 1),
        "classifier__max_features": [best["classifier__max_features"]],
        "classifier__class_weight": [best["classifier__class_weight"]],
    }
    grid = GridSearchCV(
        pipeline, grid_space, scoring=SCORING, cv=cv, n_jobs=-1,
        refit=True, return_train_score=False,
    )
    grid.fit(X_train, y_train)
    grid_results = pd.DataFrame(grid.cv_results_).sort_values(
        ["rank_test_score", "std_test_score"], ascending=[True, True]
    )

    # Second and final test access: selected estimator refit by GridSearchCV.
    final = grid.best_estimator_
    final_metrics = evaluate(y_test, final.predict(X_test), final.predict_proba(X_test)[:, 1])
    return {
        "data": data, "split": (X_train, X_test, y_train, y_test),
        "baseline": baseline, "baseline_metrics": baseline_metrics,
        "randomized": randomized, "randomized_top": top,
        "grid": grid, "grid_results": grid_results,
        "final": final, "final_metrics": final_metrics,
        "scoring": SCORING,
    }

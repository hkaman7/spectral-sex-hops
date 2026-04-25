from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit

from .models import build_random_forest


def build_tuned_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 3,
    random_state: int = 42,
) -> tuple[RandomForestClassifier, dict]:
    """Tune Random Forest hyperparameters using GridSearchCV.
    
    Returns:
        Tuple of (fitted model, param_grid used)
    """
    base_model = build_random_forest(random_state)
    rf_model = base_model.named_steps["model"]
    
    param_grid = {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [5, 10, 15, 20, None],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__min_samples_split": [2, 5, 10],
        "model__max_features": ["sqrt", "log2", None],
    }
    
    cv_splitter = StratifiedShuffleSplit(n_splits=cv_splits, test_size=0.2, random_state=random_state)
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv_splitter,
        scoring="balanced_accuracy",
        n_jobs=-1,
        verbose=1,
    )
    
    grid_search.fit(x_train, y_train)
    return grid_search.best_estimator_, param_grid


def build_conservative_random_forest(random_state: int = 42):
    """Build Random Forest with regularization to reduce overfitting."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=4,
                    min_samples_split=5,
                    max_features="sqrt",
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_aggressive_random_forest(random_state: int = 42):
    """Build Random Forest with less regularization (baseline for comparison)."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=600,
                    max_depth=15,
                    min_samples_leaf=2,
                    min_samples_split=2,
                    max_features="log2",
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def get_model_variants() -> dict[str, callable]:
    """Return different Random Forest variants for comparison."""
    return {
        "baseline": lambda rs: build_random_forest(rs),
        "conservative": lambda rs: build_conservative_random_forest(rs),
        "aggressive": lambda rs: build_aggressive_random_forest(rs),
    }

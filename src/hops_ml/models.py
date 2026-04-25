from __future__ import annotations

from typing import Callable

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_random_forest(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=None,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _with_feature_variant(base_pipeline: Pipeline, feature_set: str) -> Pipeline:
    model_step = base_pipeline.steps[-1]
    if feature_set == "full_spectrum":
        return base_pipeline

    if feature_set == "pca_95":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("feature_transform", PCA(n_components=0.95, svd_solver="full")),
                model_step,
            ]
        )

    if feature_set == "band_selection_k128":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("feature_transform", SelectKBest(score_func=f_classif, k=128)),
                model_step,
            ]
        )

    raise ValueError(f"Unsupported feature set: {feature_set}")


def get_feature_sets() -> tuple[str, ...]:
    return ("full_spectrum", "pca_95", "band_selection_k128")


def get_model_builders() -> dict[str, Callable[[int], Pipeline]]:
    return {
        "random_forest": build_random_forest,
    }


def build_model(model_name: str, feature_set: str, random_state: int = 42) -> Pipeline:
    model_builders = get_model_builders()
    if model_name not in model_builders:
        available = ", ".join(sorted(model_builders))
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available}")
    return _with_feature_variant(model_builders[model_name](random_state), feature_set)
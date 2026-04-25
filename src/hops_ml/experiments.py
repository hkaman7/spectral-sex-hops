from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedShuffleSplit

from .data import FEATURE_COLUMNS, GROUP_COLUMN, LABEL_COLUMN
from .models import build_model, get_feature_sets, get_model_builders
from .splits import SplitBundle, leave_one_group_out_bundles, random_split_bundle, within_group_split_bundle


@dataclass(frozen=True)
class ExperimentArtifacts:
    split_name: str
    model_name: str
    feature_set: str
    metrics: dict[str, float | str]
    learning_curve: pd.DataFrame
    confusion_matrices: pd.DataFrame
    class_report: pd.DataFrame
    feature_importance: pd.DataFrame
    split_details: dict[str, int | str]


def _class_probabilities(model, features: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(features)
    if probabilities.shape[1] != 2:
        raise ValueError("Expected binary classification probabilities with two columns")
    return probabilities


def _evaluate_model(model, x_frame: pd.DataFrame, y_true: pd.Series, split_label: str) -> dict[str, float]:
    predictions = model.predict(x_frame)
    probabilities = _class_probabilities(model, x_frame)
    return {
        f"{split_label}_accuracy": accuracy_score(y_true, predictions),
        f"{split_label}_balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        f"{split_label}_f1": f1_score(y_true, predictions, pos_label="Male"),
        f"{split_label}_log_loss": log_loss(y_true, probabilities, labels=model.classes_),
    }


def _confusion_matrix_frame(model, x_frame: pd.DataFrame, y_true: pd.Series, split_label: str) -> pd.DataFrame:
    predictions = model.predict(x_frame)
    labels = list(model.classes_)
    matrix = confusion_matrix(y_true, predictions, labels=labels)
    rows: list[dict[str, int | str]] = []
    for actual_index, actual_label in enumerate(labels):
        for predicted_index, predicted_label in enumerate(labels):
            rows.append(
                {
                    "split_label": split_label,
                    "actual_label": actual_label,
                    "predicted_label": predicted_label,
                    "count": int(matrix[actual_index, predicted_index]),
                }
            )
    return pd.DataFrame(rows)


def _classification_report_frame(model, x_frame: pd.DataFrame, y_true: pd.Series, split_label: str) -> pd.DataFrame:
    predictions = model.predict(x_frame)
    report = classification_report(y_true, predictions, output_dict=True, zero_division=0)
    rows: list[dict[str, float | str]] = []
    for class_name, values in report.items():
        if isinstance(values, dict):
            row = {"split_label": split_label, "class_name": class_name}
            row.update({metric_name: float(metric_value) for metric_name, metric_value in values.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def _get_feature_labels(model, input_feature_names: list[str]) -> list[str]:
    feature_transform = model.named_steps.get("feature_transform")
    if feature_transform is None:
        return input_feature_names

    if hasattr(feature_transform, "get_support"):
        support_mask = feature_transform.get_support()
        return [feature_name for feature_name, selected in zip(input_feature_names, support_mask, strict=False) if selected]

    if hasattr(feature_transform, "n_components_"):
        component_count = int(feature_transform.n_components_)
        return [f"PC{i + 1}" for i in range(component_count)]

    return input_feature_names


def _feature_importance_frame(model, feature_set: str, input_feature_names: list[str]) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["feature_name", "importance", "feature_rank", "feature_set"])

    feature_names = _get_feature_labels(model, input_feature_names)
    importances = np.asarray(estimator.feature_importances_, dtype=float)
    importance_frame = pd.DataFrame(
        {
            "feature_name": feature_names,
            "importance": importances,
        }
    )
    importance_frame = importance_frame.sort_values("importance", ascending=False).reset_index(drop=True)
    importance_frame["feature_rank"] = np.arange(1, len(importance_frame) + 1)
    importance_frame["feature_set"] = feature_set
    return importance_frame


def _learning_curve_for_split(
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int,
    fractions: tuple[float, ...] = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0),
    repeats: int = 5,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []

    if len(x_train) < 20:
        fractions = (1.0,)

    for repeat in range(repeats):
        for fraction in fractions:
            if fraction >= 1.0:
                subset_indices = np.arange(len(x_train))
            else:
                split = StratifiedShuffleSplit(
                    n_splits=1,
                    train_size=max(2, int(round(len(x_train) * fraction))),
                    random_state=random_state + (repeat * 31) + int(fraction * 100),
                )
                subset_indices, _ = next(split.split(x_train, y_train))

            x_subset = x_train.iloc[subset_indices]
            y_subset = y_train.iloc[subset_indices]
            sampled_model = clone(model)
            sampled_model.fit(x_subset, y_subset)

            train_metrics = _evaluate_model(sampled_model, x_subset, y_subset, "train")
            val_metrics = _evaluate_model(sampled_model, x_val, y_val, "val")
            rows.append(
                {
                    "train_fraction": float(fraction),
                    "train_size": int(len(x_subset)),
                    "repeat": int(repeat),
                    "train_accuracy": float(train_metrics["train_accuracy"]),
                    "val_accuracy": float(val_metrics["val_accuracy"]),
                    "train_log_loss": float(train_metrics["train_log_loss"]),
                    "val_log_loss": float(val_metrics["val_log_loss"]),
                }
            )

    return pd.DataFrame(rows)


def _run_single_split(
    data: pd.DataFrame,
    split_bundle: SplitBundle,
    model_name: str,
    feature_set: str,
    random_state: int,
) -> ExperimentArtifacts:
    x_frame = data[FEATURE_COLUMNS]
    y_series = data[LABEL_COLUMN]

    x_train = x_frame.iloc[split_bundle.train_indices]
    y_train = y_series.iloc[split_bundle.train_indices]
    x_val = x_frame.iloc[split_bundle.val_indices]
    y_val = y_series.iloc[split_bundle.val_indices]
    x_test = x_frame.iloc[split_bundle.test_indices]
    y_test = y_series.iloc[split_bundle.test_indices]

    model = build_model(model_name=model_name, feature_set=feature_set, random_state=random_state)
    model.fit(x_train, y_train)

    metrics: dict[str, float | str] = {
        "split_name": split_bundle.name,
        "model_name": model_name,
        "feature_set": feature_set,
        "holdout_group": split_bundle.holdout_group or "mixed",
        "train_size": len(x_train),
        "val_size": len(x_val),
        "test_size": len(x_test),
        "train_leaf_positions": ", ".join(sorted(data.iloc[split_bundle.train_indices][GROUP_COLUMN].unique())),
        "val_leaf_positions": ", ".join(sorted(data.iloc[split_bundle.val_indices][GROUP_COLUMN].unique())),
        "test_leaf_positions": ", ".join(sorted(data.iloc[split_bundle.test_indices][GROUP_COLUMN].unique())),
    }
    metrics.update(_evaluate_model(model, x_train, y_train, "train"))
    metrics.update(_evaluate_model(model, x_val, y_val, "val"))
    metrics.update(_evaluate_model(model, x_test, y_test, "test"))
    metrics["overfit_gap_accuracy"] = float(metrics["train_accuracy"] - metrics["val_accuracy"])
    metrics["overfit_gap_log_loss"] = float(metrics["val_log_loss"] - metrics["train_log_loss"])

    learning_curve = _learning_curve_for_split(
        model=model,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        random_state=random_state,
    )

    confusion_matrices = pd.concat(
        [
            _confusion_matrix_frame(model, x_train, y_train, "train"),
            _confusion_matrix_frame(model, x_val, y_val, "val"),
            _confusion_matrix_frame(model, x_test, y_test, "test"),
        ],
        ignore_index=True,
    )
    class_report = pd.concat(
        [
            _classification_report_frame(model, x_train, y_train, "train"),
            _classification_report_frame(model, x_val, y_val, "val"),
            _classification_report_frame(model, x_test, y_test, "test"),
        ],
        ignore_index=True,
    )
    feature_importance = _feature_importance_frame(model, feature_set=feature_set, input_feature_names=FEATURE_COLUMNS)

    split_details = {
        "train_size": len(split_bundle.train_indices),
        "val_size": len(split_bundle.val_indices),
        "test_size": len(split_bundle.test_indices),
    }
    if split_bundle.holdout_group is not None:
        split_details["holdout_group"] = split_bundle.holdout_group

    return ExperimentArtifacts(
        split_name=split_bundle.name,
        model_name=model_name,
        feature_set=feature_set,
        metrics=metrics,
        learning_curve=learning_curve,
        confusion_matrices=confusion_matrices,
        class_report=class_report,
        feature_importance=feature_importance,
        split_details=split_details,
    )


def _aggregate_fold_metrics(
    artifacts: list[ExperimentArtifacts],
    experiment_name: str,
    model_name: str,
    feature_set: str,
) -> dict[str, float | str]:
    metrics_frame = pd.DataFrame([artifact.metrics for artifact in artifacts])
    numeric_columns = metrics_frame.select_dtypes(include=[np.number]).columns
    aggregated = metrics_frame[numeric_columns].mean().to_dict()
    aggregated_stds = metrics_frame[numeric_columns].std(ddof=0).add_suffix("_std").to_dict()
    aggregated.update(aggregated_stds)
    aggregated["split_name"] = experiment_name
    aggregated["model_name"] = model_name
    aggregated["feature_set"] = feature_set
    aggregated["holdout_group"] = "average"
    return aggregated


def _aggregate_feature_importance(artifacts: list[ExperimentArtifacts], model_name: str, feature_set: str) -> pd.DataFrame:
    available = [artifact.feature_importance for artifact in artifacts if not artifact.feature_importance.empty]
    if not available:
        return pd.DataFrame(columns=["feature_name", "importance", "feature_rank", "feature_set", "model_name", "split_name"])

    summary = (
        pd.concat(available, ignore_index=True)
        .groupby(["feature_name", "feature_set"], as_index=False)
        .agg(importance=("importance", "mean"))
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    summary["feature_rank"] = np.arange(1, len(summary) + 1)
    summary["model_name"] = model_name
    summary["split_name"] = "leave_one_leaf_position_out_cv_mean"
    return summary


def _aggregate_class_report(artifacts: list[ExperimentArtifacts], model_name: str, feature_set: str) -> pd.DataFrame:
    report = pd.concat([artifact.class_report for artifact in artifacts], ignore_index=True)
    numeric_columns = [column for column in report.columns if column not in {"split_label", "class_name"}]
    summary = report.groupby(["split_label", "class_name"], as_index=False)[numeric_columns].mean()
    summary["model_name"] = model_name
    summary["feature_set"] = feature_set
    summary["split_name"] = "leave_one_leaf_position_out_cv_mean"
    return summary


def _aggregate_confusion_matrices(artifacts: list[ExperimentArtifacts], model_name: str, feature_set: str) -> pd.DataFrame:
    matrix = pd.concat([artifact.confusion_matrices for artifact in artifacts], ignore_index=True)
    summary = (
        matrix.groupby(["split_label", "actual_label", "predicted_label"], as_index=False)["count"]
        .mean()
        .rename(columns={"count": "mean_count"})
    )
    summary["model_name"] = model_name
    summary["feature_set"] = feature_set
    summary["split_name"] = "leave_one_leaf_position_out_cv_mean"
    return summary


def run_all_experiments(data: pd.DataFrame, random_state: int = 42) -> dict[str, pd.DataFrame]:
    model_names = ("random_forest",)
    feature_sets = get_feature_sets()
    split_bundles = [
        random_split_bundle(data=data, random_state=random_state),
        within_group_split_bundle(data=data, random_state=random_state),
    ]
    loo_bundles = leave_one_group_out_bundles(data=data, random_state=random_state)

    metric_rows: list[dict[str, float | str]] = []
    learning_curve_frames: list[pd.DataFrame] = []
    confusion_matrix_frames: list[pd.DataFrame] = []
    class_report_frames: list[pd.DataFrame] = []
    feature_importance_frames: list[pd.DataFrame] = []

    for feature_set in feature_sets:
        for model_name in model_names:
            for split_bundle in split_bundles:
                artifact = _run_single_split(
                    data=data,
                    split_bundle=split_bundle,
                    model_name=model_name,
                    feature_set=feature_set,
                    random_state=random_state,
                )
                metric_rows.append(artifact.metrics)
                learning_frame = artifact.learning_curve.copy()
                learning_frame["split_name"] = artifact.split_name
                learning_frame["model_name"] = artifact.model_name
                learning_frame["feature_set"] = artifact.feature_set
                learning_curve_frames.append(learning_frame)
                confusion_frame = artifact.confusion_matrices.copy()
                confusion_frame["split_name"] = artifact.split_name
                confusion_frame["model_name"] = artifact.model_name
                confusion_frame["feature_set"] = artifact.feature_set
                confusion_matrix_frames.append(confusion_frame)
                report_frame = artifact.class_report.copy()
                report_frame["split_name"] = artifact.split_name
                report_frame["model_name"] = artifact.model_name
                report_frame["feature_set"] = artifact.feature_set
                class_report_frames.append(report_frame)
                importance_frame = artifact.feature_importance.copy()
                if not importance_frame.empty:
                    importance_frame["split_name"] = artifact.split_name
                    importance_frame["model_name"] = artifact.model_name
                    feature_importance_frames.append(importance_frame)

            fold_artifacts: list[ExperimentArtifacts] = []
            for split_bundle in loo_bundles:
                artifact = _run_single_split(
                    data=data,
                    split_bundle=split_bundle,
                    model_name=model_name,
                    feature_set=feature_set,
                    random_state=random_state,
                )
                fold_artifacts.append(artifact)
                metric_rows.append(artifact.metrics)
                learning_frame = artifact.learning_curve.copy()
                learning_frame["split_name"] = artifact.split_name
                learning_frame["model_name"] = artifact.model_name
                learning_frame["feature_set"] = artifact.feature_set
                learning_curve_frames.append(learning_frame)
                confusion_frame = artifact.confusion_matrices.copy()
                confusion_frame["split_name"] = artifact.split_name
                confusion_frame["model_name"] = artifact.model_name
                confusion_frame["feature_set"] = artifact.feature_set
                confusion_matrix_frames.append(confusion_frame)
                report_frame = artifact.class_report.copy()
                report_frame["split_name"] = artifact.split_name
                report_frame["model_name"] = artifact.model_name
                report_frame["feature_set"] = artifact.feature_set
                class_report_frames.append(report_frame)
                importance_frame = artifact.feature_importance.copy()
                if not importance_frame.empty:
                    importance_frame["split_name"] = artifact.split_name
                    importance_frame["model_name"] = artifact.model_name
                    feature_importance_frames.append(importance_frame)

            aggregate_metrics = _aggregate_fold_metrics(
                artifacts=fold_artifacts,
                experiment_name="leave_one_leaf_position_out_cv_mean",
                model_name=model_name,
                feature_set=feature_set,
            )
            metric_rows.append(aggregate_metrics)

            cv_learning_curve = pd.concat(
                [artifact.learning_curve.assign(fold=artifact.split_name) for artifact in fold_artifacts],
                ignore_index=True,
            )
            cv_summary = (
                cv_learning_curve.groupby("train_size", as_index=False)
                .agg(
                    train_fraction=("train_fraction", "mean"),
                    train_accuracy=("train_accuracy", "mean"),
                    val_accuracy=("val_accuracy", "mean"),
                    train_log_loss=("train_log_loss", "mean"),
                    val_log_loss=("val_log_loss", "mean"),
                )
                .assign(split_name="leave_one_leaf_position_out_cv_mean", model_name=model_name, feature_set=feature_set)
            )
            learning_curve_frames.append(cv_summary)
            class_report_frames.append(_aggregate_class_report(fold_artifacts, model_name=model_name, feature_set=feature_set))
            confusion_matrix_frames.append(_aggregate_confusion_matrices(fold_artifacts, model_name=model_name, feature_set=feature_set))
            feature_importance_frames.append(
                _aggregate_feature_importance(fold_artifacts, model_name=model_name, feature_set=feature_set)
            )

    metrics_frame = pd.DataFrame(metric_rows)
    learning_curves_frame = pd.concat(learning_curve_frames, ignore_index=True)
    confusion_matrices_frame = pd.concat(confusion_matrix_frames, ignore_index=True)
    class_report_frame = pd.concat(class_report_frames, ignore_index=True)
    feature_importance_frame = pd.concat(feature_importance_frames, ignore_index=True)
    return {
        "metrics": metrics_frame.sort_values(["feature_set", "model_name", "split_name"]).reset_index(drop=True),
        "learning_curves": learning_curves_frame.reset_index(drop=True),
        "confusion_matrices": confusion_matrices_frame.reset_index(drop=True),
        "classification_report": class_report_frame.reset_index(drop=True),
        "feature_importance": feature_importance_frame.reset_index(drop=True),
    }
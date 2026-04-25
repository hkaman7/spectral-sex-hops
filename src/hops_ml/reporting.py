from __future__ import annotations

import pandas as pd


def summarize_overfitting(metrics: pd.DataFrame) -> pd.DataFrame:
    summary = metrics.loc[
        ~metrics["split_name"].str.startswith("leave_") | metrics["split_name"].eq("leave_one_leaf_position_out_cv_mean"),
        [
            "feature_set",
            "model_name",
            "split_name",
            "train_accuracy",
            "val_accuracy",
            "test_accuracy",
            "overfit_gap_accuracy",
            "train_log_loss",
            "val_log_loss",
            "test_log_loss",
            "overfit_gap_log_loss",
        ],
    ].copy()

    def label_gap(value: float) -> str:
        if value >= 0.15:
            return "high"
        if value >= 0.08:
            return "moderate"
        return "low"

    summary["overfitting_risk"] = summary["overfit_gap_accuracy"].apply(label_gap)
    return summary.sort_values(["feature_set", "model_name", "split_name"]).reset_index(drop=True)


def summarize_classification_report(classification_report_frame: pd.DataFrame) -> pd.DataFrame:
    summary = classification_report_frame.loc[
        classification_report_frame["split_label"].eq("test")
        & classification_report_frame["class_name"].isin(["Female", "Male", "macro avg", "weighted avg"])
    ].copy()
    return summary.sort_values(["feature_set", "model_name", "split_name", "class_name"]).reset_index(drop=True)
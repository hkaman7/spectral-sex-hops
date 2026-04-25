from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_metric_overview(metrics: pd.DataFrame) -> plt.Figure:
    summary = metrics.loc[
        ~metrics["split_name"].str.startswith("leave_") | metrics["split_name"].eq("leave_one_leaf_position_out_cv_mean"),
        ["feature_set", "model_name", "split_name", "train_accuracy", "val_accuracy", "test_accuracy", "overfit_gap_accuracy"],
    ].copy()
    summary = summary.melt(
        id_vars=["feature_set", "model_name", "split_name"],
        value_vars=["train_accuracy", "val_accuracy", "test_accuracy", "overfit_gap_accuracy"],
        var_name="metric",
        value_name="value",
    )

    fig, ax = plt.subplots(figsize=(16, 7))
    summary["experiment_label"] = summary["feature_set"] + " | " + summary["split_name"]
    sns.barplot(data=summary, x="experiment_label", y="value", hue="metric", ax=ax)
    ax.set_title("Performance and Overfitting Summary", fontsize=14, fontweight="bold")
    ax.set_xlabel("Feature set and experiment", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.tick_params(axis="x", rotation=45, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(title="Metric", fontsize=10, title_fontsize=11)
    fig.tight_layout()
    return fig


def plot_learning_curves(learning_curves: pd.DataFrame, metric: str = "accuracy") -> plt.Figure:
    if metric == "accuracy":
        train_column = "train_accuracy"
        val_column = "val_accuracy"
        y_label = "Accuracy"
        title = "Bias-Variance Style Learning Curves (Accuracy)"
    else:
        train_column = "train_log_loss"
        val_column = "val_log_loss"
        y_label = "Log loss"
        title = "Bias-Variance Style Learning Curves (Log loss)"

    plot_frame = (
        learning_curves.groupby(["feature_set", "model_name", "split_name", "train_size"], as_index=False)
        .agg(
            train_score=(train_column, "mean"),
            val_score=(val_column, "mean"),
        )
        .sort_values(["feature_set", "model_name", "split_name", "train_size"])
    )

    unique_feature_sets = sorted(plot_frame["feature_set"].unique())
    unique_models = sorted(plot_frame["model_name"].unique())
    fig, axes = plt.subplots(
        len(unique_models),
        len(unique_feature_sets),
        figsize=(7 * len(unique_feature_sets), 5 * len(unique_models)),
        sharex=False,
        sharey=True,
    )
    axes = np.atleast_2d(axes)

    all_handles_labels = []
    for row_index, model_name in enumerate(unique_models):
        for column_index, feature_set in enumerate(unique_feature_sets):
            axis = axes[row_index, column_index]
            model_frame = plot_frame.loc[
                (plot_frame["model_name"] == model_name) & (plot_frame["feature_set"] == feature_set)
            ]
            for split_name, split_frame in model_frame.groupby("split_name"):
                axis.plot(split_frame["train_size"], split_frame["train_score"], marker="o", label=f"{split_name} train", linewidth=2, markersize=6)
                axis.plot(split_frame["train_size"], split_frame["val_score"], marker="s", linestyle="--", label=f"{split_name} val", linewidth=2, markersize=6)
            axis.set_title(f"{model_name.replace('_', ' ').title()} | {feature_set}", fontsize=11, fontweight="bold")
            axis.set_xlabel("Training samples", fontsize=10)
            if column_index == 0:
                axis.set_ylabel(y_label, fontsize=10)
            axis.grid(True, alpha=0.3)
            if row_index == 0 and column_index == 0:
                handles, labels = axis.get_legend_handles_labels()
                all_handles_labels = list(zip(handles, labels))
            axis.legend().remove() if axis.get_legend() else None

    if all_handles_labels:
        handles, labels = zip(*all_handles_labels)
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.08), frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0.08, 1, 0.98])
    return fig


def plot_top_feature_importances(feature_importance: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    plot_frame = feature_importance.loc[feature_importance["feature_rank"] <= top_n].copy()
    if plot_frame.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No feature importances available", ha="center", va="center")
        ax.axis("off")
        return fig

    unique_feature_sets = sorted(plot_frame["feature_set"].unique())
    unique_models = sorted(plot_frame["model_name"].unique())
    fig, axes = plt.subplots(
        len(unique_models),
        len(unique_feature_sets),
        figsize=(6 * len(unique_feature_sets), 5 * len(unique_models)),
        sharex=False,
        sharey=False,
    )
    axes = np.atleast_2d(axes)

    for row_index, model_name in enumerate(unique_models):
        for column_index, feature_set in enumerate(unique_feature_sets):
            axis = axes[row_index, column_index]
            subset = plot_frame.loc[
                (plot_frame["model_name"] == model_name)
                & (plot_frame["feature_set"] == feature_set)
                & (plot_frame["split_name"] == "leave_one_leaf_position_out_cv_mean")
            ].sort_values("importance", ascending=True)
            if subset.empty:
                axis.text(0.5, 0.5, "No importance data", ha="center", va="center")
                axis.axis("off")
                continue
            sns.barplot(data=subset, x="importance", y="feature_name", ax=axis, orient="h")
            axis.set_title(f"{model_name.replace('_', ' ').title()} | {feature_set}")
            axis.set_xlabel("Importance")
            axis.set_ylabel("Feature")

    fig.tight_layout()
    return fig


def plot_confusion_matrices(confusion_matrices: pd.DataFrame, split_label: str = "test") -> plt.Figure:
    plot_frame = confusion_matrices.loc[
        (confusion_matrices["split_label"] == split_label)
        & (confusion_matrices["split_name"] == "leave_one_leaf_position_out_cv_mean")
    ].copy()
    if plot_frame.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No confusion matrix data available", ha="center", va="center")
        ax.axis("off")
        return fig

    count_column = "count" if "count" in plot_frame.columns else "mean_count"
    unique_feature_sets = sorted(plot_frame["feature_set"].unique())
    unique_models = sorted(plot_frame["model_name"].unique())
    fig, axes = plt.subplots(
        len(unique_models),
        len(unique_feature_sets),
        figsize=(5 * len(unique_feature_sets), 4.5 * len(unique_models)),
        sharex=False,
        sharey=False,
    )
    axes = np.atleast_2d(axes)

    for row_index, model_name in enumerate(unique_models):
        for column_index, feature_set in enumerate(unique_feature_sets):
            axis = axes[row_index, column_index]
            subset = plot_frame.loc[
                (plot_frame["model_name"] == model_name) & (plot_frame["feature_set"] == feature_set)
            ]
            if subset.empty:
                axis.text(0.5, 0.5, "No matrix data", ha="center", va="center")
                axis.axis("off")
                continue
            matrix = subset.pivot(index="actual_label", columns="predicted_label", values=count_column)
            sns.heatmap(matrix, annot=True, fmt=".1f", cmap="Blues", cbar=False, ax=axis)
            axis.set_title(f"{model_name.replace('_', ' ').title()} | {feature_set}")
            axis.set_xlabel("Predicted")
            axis.set_ylabel("Actual")

    fig.tight_layout()
    return fig


def plot_test_accuracy_heatmap(metrics: pd.DataFrame) -> plt.Figure:
    plot_frame = metrics.loc[
        metrics["split_name"].isin(
            ["random_split", "within_leaf_position_split", "leave_one_leaf_position_out_cv_mean"]
        ),
        ["feature_set", "model_name", "split_name", "test_accuracy"],
    ].copy()
    plot_frame["column_label"] = plot_frame["model_name"] + " | " + plot_frame["split_name"]
    heatmap_data = plot_frame.pivot(index="feature_set", columns="column_label", values="test_accuracy")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlGnBu", cbar_kws={"label": "Test accuracy"}, ax=ax)
    ax.set_title("Test Accuracy Across Feature Sets and Experiments")
    ax.set_xlabel("Model and experiment")
    ax.set_ylabel("Feature set")
    fig.tight_layout()
    return fig


def plot_precision_recall_summary(classification_report_frame: pd.DataFrame) -> plt.Figure:
    plot_frame = classification_report_frame.loc[
        classification_report_frame["split_label"].eq("test")
        & classification_report_frame["class_name"].isin(["Female", "Male"])
        & classification_report_frame["split_name"].isin(
            ["random_split", "within_leaf_position_split", "leave_one_leaf_position_out_cv_mean"]
        ),
        ["feature_set", "model_name", "split_name", "class_name", "precision", "recall"],
    ].copy()
    plot_frame = plot_frame.melt(
        id_vars=["feature_set", "model_name", "split_name", "class_name"],
        value_vars=["precision", "recall"],
        var_name="metric",
        value_name="value",
    )
    plot_frame["experiment_label"] = plot_frame["feature_set"] + " | " + plot_frame["split_name"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
    for axis, class_name in zip(axes, ["Female", "Male"]):
        class_frame = plot_frame.loc[plot_frame["class_name"] == class_name]
        sns.barplot(data=class_frame, x="experiment_label", y="value", hue="metric", ax=axis)
        axis.set_title(f"{class_name} precision and recall")
        axis.set_xlabel("Feature set and experiment")
        axis.set_ylabel("Score")
        axis.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig
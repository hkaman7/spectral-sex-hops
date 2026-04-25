from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .data import GROUP_COLUMN, LABEL_COLUMN


@dataclass(frozen=True)
class SplitBundle:
    name: str
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    holdout_group: str | None = None


def _split_train_val(
    data: pd.DataFrame,
    train_pool_indices: np.ndarray,
    val_fraction_of_pool: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    train_pool_indices = np.asarray(train_pool_indices)
    val_size = max(1, int(round(len(train_pool_indices) * val_fraction_of_pool)))
    val_size = min(val_size, len(train_pool_indices) - 1)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    labels = data.iloc[train_pool_indices][LABEL_COLUMN].to_numpy()
    relative_train, relative_val = next(splitter.split(train_pool_indices, labels))
    return train_pool_indices[relative_train], train_pool_indices[relative_val]


def random_split_bundle(
    data: pd.DataFrame,
    train_size: float = 0.6,
    val_size: float = 0.2,
    random_state: int = 42,
) -> SplitBundle:
    test_size = 1.0 - train_size - val_size
    if test_size <= 0:
        raise ValueError("train_size + val_size must be less than 1.0")

    indices = np.arange(len(data))
    labels = data[LABEL_COLUMN].to_numpy()

    outer_split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_rel, test_rel = next(outer_split.split(indices, labels))
    train_val_indices = indices[train_val_rel]
    test_indices = indices[test_rel]

    val_fraction_of_pool = val_size / (train_size + val_size)
    train_indices, val_indices = _split_train_val(
        data=data,
        train_pool_indices=train_val_indices,
        val_fraction_of_pool=val_fraction_of_pool,
        random_state=random_state + 1,
    )

    return SplitBundle(
        name="random_split",
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
    )


def within_group_split_bundle(
    data: pd.DataFrame,
    train_size: float = 0.6,
    val_size: float = 0.2,
    random_state: int = 42,
) -> SplitBundle:
    test_size = 1.0 - train_size - val_size
    if test_size <= 0:
        raise ValueError("train_size + val_size must be less than 1.0")

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for group_offset, group in enumerate(sorted(data[GROUP_COLUMN].unique())):
        group_indices = np.flatnonzero(data[GROUP_COLUMN].to_numpy() == group)
        group_labels = data.iloc[group_indices][LABEL_COLUMN].to_numpy()

        outer_split = StratifiedShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state + group_offset,
        )
        train_val_rel, test_rel = next(outer_split.split(group_indices, group_labels))
        train_val_indices = group_indices[train_val_rel]
        test_indices = group_indices[test_rel]

        val_fraction_of_pool = val_size / (train_size + val_size)
        train_indices, val_indices = _split_train_val(
            data=data,
            train_pool_indices=train_val_indices,
            val_fraction_of_pool=val_fraction_of_pool,
            random_state=random_state + 100 + group_offset,
        )

        train_parts.append(train_indices)
        val_parts.append(val_indices)
        test_parts.append(test_indices)

    return SplitBundle(
        name="within_leaf_position_split",
        train_indices=np.concatenate(train_parts),
        val_indices=np.concatenate(val_parts),
        test_indices=np.concatenate(test_parts),
    )


def leave_one_group_out_bundles(
    data: pd.DataFrame,
    val_fraction_of_train_pool: float = 0.25,
    random_state: int = 42,
) -> list[SplitBundle]:
    bundles: list[SplitBundle] = []
    groups = sorted(data[GROUP_COLUMN].unique())
    all_groups = data[GROUP_COLUMN].to_numpy()

    for group_offset, held_out_group in enumerate(groups):
        test_indices = np.flatnonzero(all_groups == held_out_group)
        train_pool_indices = np.flatnonzero(all_groups != held_out_group)
        train_indices, val_indices = _split_train_val(
            data=data,
            train_pool_indices=train_pool_indices,
            val_fraction_of_pool=val_fraction_of_train_pool,
            random_state=random_state + group_offset,
        )
        bundles.append(
            SplitBundle(
                name=f"leave_{held_out_group}_out",
                train_indices=train_indices,
                val_indices=val_indices,
                test_indices=test_indices,
                holdout_group=held_out_group,
            )
        )

    return bundles
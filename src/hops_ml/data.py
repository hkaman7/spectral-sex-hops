from __future__ import annotations

from pathlib import Path

import pandas as pd

LABEL_COLUMN = "sex"
LABEL_NUMERIC_COLUMN = "sex_numeric"
GROUP_COLUMN = "leaf position"
FEATURE_COLUMNS = [f"Band_{index}" for index in range(1, 1025)]


def _normalize_sex_labels(labels: pd.Series) -> pd.Series:
    normalized = labels.astype(str).str.strip().str.upper()
    mapping = {
        "M": "Male",
        "MALE": "Male",
        "F": "Female",
        "FEMALE": "Female",
    }
    return normalized.map(mapping)


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    expected_columns = set(FEATURE_COLUMNS + [LABEL_COLUMN, GROUP_COLUMN])
    missing_columns = expected_columns.difference(data.columns)
    if missing_columns:
        missing_str = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing expected columns: {missing_str}")

    data = data.copy()
    data[GROUP_COLUMN] = data[GROUP_COLUMN].astype(str).str.strip()
    data[LABEL_COLUMN] = _normalize_sex_labels(data[LABEL_COLUMN])
    data[LABEL_NUMERIC_COLUMN] = data[LABEL_COLUMN].map({"Female": 0, "Male": 1})
    data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")

    invalid_rows = data[FEATURE_COLUMNS + [LABEL_COLUMN, LABEL_NUMERIC_COLUMN, GROUP_COLUMN]].isna().any(axis=1)
    if invalid_rows.any():
        data = data.loc[~invalid_rows].reset_index(drop=True)

    return data
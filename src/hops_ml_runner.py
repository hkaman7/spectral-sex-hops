from __future__ import annotations

from pathlib import Path

from hops_ml.data import load_dataset
from hops_ml.experiments import run_all_experiments


DATASET_DIRNAME = "specteral_sex_hops_project_2024_2025"


def resolve_dataset_csv(base_dir: str | Path) -> Path:
    base_path = Path(base_dir)
    candidates = [
        base_path / "dataset.csv",
        base_path / DATASET_DIRNAME / "dataset.csv",
        base_path / "spectra_dataset_primary_2024.csv",
        base_path / DATASET_DIRNAME / "spectra_dataset_primary_2024.csv",
        base_path / "spectra_dataset__sex_determination_2024.csv",
        base_path / DATASET_DIRNAME / "spectra_dataset__sex_determination_2024.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched_paths = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not find dataset CSV. Checked: {searched_paths}")


def run_project(base_dir: str | Path) -> dict:
    data = load_dataset(resolve_dataset_csv(base_dir))
    return run_all_experiments(data)
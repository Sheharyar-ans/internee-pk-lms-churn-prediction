"""Centralized paths, modeling hyperparameters, and risk tier thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ChurnConfig:
    """Configuration for dataset split, risk tier thresholds, and project paths."""

    random_seed: int = 42
    test_size: float = 0.20
    cv_folds: int = 5

    # Churn probability risk tier boundaries
    critical_risk_threshold: float = 0.75
    high_risk_threshold: float = 0.55
    medium_risk_threshold: float = 0.35

    # Conservative expected save rates from personalized interventions
    critical_save_rate: float = 0.38
    high_save_rate: float = 0.48
    medium_save_rate: float = 0.30

    # Directories
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "outputs" / "models"
    charts_dir: Path = PROJECT_ROOT / "outputs" / "charts"
    tables_dir: Path = PROJECT_ROOT / "outputs" / "tables"
    reports_dir: Path = PROJECT_ROOT / "outputs" / "reports"

    def ensure_directories(self) -> None:
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.models_dir,
            self.charts_dir,
            self.tables_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

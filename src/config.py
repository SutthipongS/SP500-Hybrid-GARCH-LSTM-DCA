"""Central configuration, constants, output paths, and reproducibility utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable configuration for the Hybrid GARCH-LSTM Volatility Targeting pipeline."""

    # Reproducibility
    seed: int = 42

    # Date boundaries (aligned with yfinance download & chronological splits)
    start_date: str = "2016-01-01"
    end_date: str = "2026-06-30"
    train_val_end: str = "2022-12-31"
    train_ratio: float = 0.90
    test_start: str = "2023-01-01"
    test_end: str = "2025-12-31"
    live_start: str = "2026-01-01"
    live_end: str = "2026-06-30"

    # Market tickers & price fields (Euro Stoxx 50 uses Open for US-close causality)
    tickers: Dict[str, str] = field(
        default_factory=lambda: {
            "SP500": "^GSPC",
            "VIX": "^VIX",
            "EuroStoxx50": "^STOXX50E",
        }
    )
    price_fields: Dict[str, str] = field(
        default_factory=lambda: {
            "SP500": "Close",
            "VIX": "Close",
            "EuroStoxx50": "Open",
        }
    )

    # Feature & target schema
    base_features: Tuple[str, ...] = (
        "SP500_Return",
        "VIX_Change",
        "EuroStoxx50_Return",
    )
    hybrid_features: Tuple[str, ...] = (
        "SP500_Return",
        "VIX_Change",
        "EuroStoxx50_Return",
        "GARCH_Vol_5d",
    )
    garch_col: str = "GARCH_Vol_5d"
    target_col: str = "Target_Vol_5d"

    # Sequence, horizon & embargo parameters
    lookback_days: int = 21
    forecast_horizon: int = 5
    embargo_days: int = 5

    # LSTM training hyperparameters
    lstm_units: int = 50
    lstm_dropout: float = 0.2
    max_epochs: int = 50
    early_stopping_patience: int = 5
    batch_size: int = 32

    # Volatility targeting & DCA backtest parameters
    target_vol: float = 0.15
    min_vol_floor: float = 1e-6
    monthly_dca: float = 10_000.0
    exit_fee_rate: float = 0.00107
    annual_mmf_rate: float = 0.015
    annual_rf_rate: float = 0.02
    settlement_days: int = 3
    trading_days_per_year: int = 252

    # Output directories
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def outputs_dir(self) -> Path:
        return self.base_dir / "outputs"

    @property
    def figures_dir(self) -> Path:
        return self.outputs_dir / "figures"

    @property
    def models_dir(self) -> Path:
        return self.outputs_dir / "models"

    @property
    def daily_mmf_rate(self) -> float:
        return self.annual_mmf_rate / self.trading_days_per_year

    @property
    def daily_rf_rate(self) -> float:
        return self.annual_rf_rate / self.trading_days_per_year


def set_seeds(seed: int = 42, set_tf: bool = True) -> None:
    """Lock random seeds across Python, NumPy, and optionally TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if set_tf:
        import tensorflow as tf

        tf.random.set_seed(seed)

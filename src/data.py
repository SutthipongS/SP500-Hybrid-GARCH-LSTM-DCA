"""Data acquisition, native per-asset return computation, and S&P 500 calendar alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import ProjectConfig


@dataclass(frozen=True)
class SplitBoundaries:
    """Chronological date boundaries shared across GARCH and LSTM pipelines."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: Optional[pd.Timestamp]
    test_end: Optional[pd.Timestamp]
    live_start: Optional[pd.Timestamp]
    live_end: Optional[pd.Timestamp]


def _extract_price_series(data: pd.DataFrame, field: str, name: str) -> pd.Series:
    """Safely extract a 1D tz-naive Series from yfinance output (handling MultiIndex)."""
    if data.empty:
        raise ValueError(f"Downloaded DataFrame for '{name}' is empty.")

    if isinstance(data.columns, pd.MultiIndex):
        if field not in data.columns.get_level_values(0):
            raise KeyError(f"Field '{field}' not found in downloaded columns for '{name}'.")
        series = data[field].squeeze()
    else:
        if field not in data.columns:
            raise KeyError(f"Field '{field}' not found in downloaded columns for '{name}'.")
        series = data[field].squeeze()

    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]

    series = pd.Series(series, name=name, dtype=float)
    series.index = pd.to_datetime(series.index)
    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    return series.sort_index()


def download_raw_prices(config: ProjectConfig) -> Dict[str, pd.Series]:
    """Download raw price series for S&P 500 (Close), VIX (Close), and Euro Stoxx 50 (Open)."""
    raw_series: Dict[str, pd.Series] = {}
    for name, ticker in config.tickers.items():
        field = config.price_fields[name]
        data = yf.download(
            ticker,
            start=config.start_date,
            end=config.end_date,
            progress=False,
            auto_adjust=False,
        )
        raw_series[name] = _extract_price_series(data, field=field, name=name)
    return raw_series


def compute_aligned_returns(raw_series: Dict[str, pd.Series]) -> pd.DataFrame:
    """Compute native per-asset returns/changes first, then align to the S&P 500 calendar.

    Calculating returns on each asset's own trading calendar BEFORE alignment prevents
    foreign market holidays from dropping US trading days or turning 1-day S&P 500 returns
    into multi-day cumulative returns. Missing non-US sessions on US trading days are
    filled with 0.0 (no new market return occurred while closed).
    """
    required = ("SP500", "VIX", "EuroStoxx50")
    missing = [key for key in required if key not in raw_series]
    if missing:
        raise KeyError(f"Missing required asset series: {missing}")

    sp500 = raw_series["SP500"].dropna().sort_index()
    vix = raw_series["VIX"].dropna().sort_index()
    euro = raw_series["EuroStoxx50"].dropna().sort_index()

    sp500_ret = np.log(sp500 / sp500.shift(1)).dropna()
    euro_ret = np.log(euro / euro.shift(1)).dropna()
    vix_chg = (vix - vix.shift(1)).dropna()

    # Align onto the S&P 500 trading calendar
    calendar_idx = sp500_ret.index
    df = pd.DataFrame(index=calendar_idx)
    df.index.name = "Date"
    df["SP500_Return"] = sp500_ret
    df["VIX_Change"] = vix_chg.reindex(calendar_idx).fillna(0.0)
    df["EuroStoxx50_Return"] = euro_ret.reindex(calendar_idx).fillna(0.0)

    return df


def load_and_prepare_data(config: ProjectConfig) -> pd.DataFrame:
    """Download market data and return the clean, S&P 500 calendar-aligned feature DataFrame."""
    raw_series = download_raw_prices(config)
    return compute_aligned_returns(raw_series)


def get_split_boundaries(index: pd.DatetimeIndex, config: ProjectConfig) -> SplitBoundaries:
    """Compute chronological Train / Val / Test / Live boundaries on the aligned trading index."""
    idx = pd.DatetimeIndex(index).sort_values()

    dev_idx = idx[idx <= pd.Timestamp(config.train_val_end)]
    if len(dev_idx) < 2:
        raise ValueError("Development dataset (<= train_val_end) is too short to split.")

    split_pos = int(len(dev_idx) * config.train_ratio)
    train_idx = dev_idx[:split_pos]
    val_idx = dev_idx[split_pos:]

    test_idx = idx[
        (idx >= pd.Timestamp(config.test_start)) & (idx <= pd.Timestamp(config.test_end))
    ]
    live_idx = idx[
        (idx >= pd.Timestamp(config.live_start)) & (idx <= pd.Timestamp(config.live_end))
    ]

    return SplitBoundaries(
        train_start=train_idx[0],
        train_end=train_idx[-1],
        val_start=val_idx[0],
        val_end=val_idx[-1],
        test_start=test_idx[0] if len(test_idx) > 0 else None,
        test_end=test_idx[-1] if len(test_idx) > 0 else None,
        live_start=live_idx[0] if len(live_idx) > 0 else None,
        live_end=live_idx[-1] if len(live_idx) > 0 else None,
    )

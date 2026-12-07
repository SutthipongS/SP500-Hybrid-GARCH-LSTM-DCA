"""Unit tests for Step 1: per-asset return computation and S&P 500 calendar alignment."""

import numpy as np
import pandas as pd

from src.data import compute_aligned_returns


def test_eu_holiday_preserves_us_trading_day_and_single_day_return():
    """EU market holiday must NOT drop US trading days or create 2-day S&P 500 returns."""
    dates = pd.bdate_range("2024-01-01", periods=5)
    sp500 = pd.Series([100.0, 102.0, 104.0, 103.0, 105.0], index=dates)
    vix = pd.Series([15.0, 14.5, 14.0, 15.2, 14.8], index=dates)
    # Euro Stoxx 50 closed on Day 3 (index 2)
    euro = pd.Series([4000.0, 4040.0, np.nan, 4080.0, 4100.0], index=dates)

    df = compute_aligned_returns({"SP500": sp500, "VIX": vix, "EuroStoxx50": euro})

    # All 4 US return days (Days 2..5) must be preserved
    assert len(df) == 4
    assert dates[2] in df.index

    # Day 3 EU holiday filled with 0.0
    assert df.loc[dates[2], "EuroStoxx50_Return"] == 0.0

    # S&P 500 returns on Day 3 and Day 4 are exact 1-day log returns (not 2-day cumulative)
    assert np.isclose(df.loc[dates[2], "SP500_Return"], np.log(104.0 / 102.0))
    assert np.isclose(df.loc[dates[3], "SP500_Return"], np.log(103.0 / 104.0))

    # Day 4 EU return is computed natively between its open sessions (Day 4 / Day 2)
    assert np.isclose(df.loc[dates[3], "EuroStoxx50_Return"], np.log(4080.0 / 4040.0))


def test_us_holiday_dropped_and_eu_return_computed_before_align():
    """Alignment follows the S&P 500 trading calendar while preserving native EU returns."""
    dates = pd.bdate_range("2024-02-01", periods=5)
    # US closed on Day 3 (index 2)
    sp500 = pd.Series([200.0, 202.0, np.nan, 206.0, 208.0], index=dates)
    vix = pd.Series([18.0, 17.5, np.nan, 16.5, 16.0], index=dates)
    euro = pd.Series([4500.0, 4520.0, 4550.0, 4580.0, 4600.0], index=dates)

    df = compute_aligned_returns({"SP500": sp500, "VIX": vix, "EuroStoxx50": euro})

    assert dates[2] not in df.index
    assert list(df.index) == [dates[1], dates[3], dates[4]]
    # Day 4 EU return uses Day 4 vs Day 3 (its true native prior trading day)
    assert np.isclose(df.loc[dates[3], "EuroStoxx50_Return"], np.log(4580.0 / 4550.0))
    assert np.isclose(df.loc[dates[3], "VIX_Change"], 16.5 - 17.5)


def test_no_nans_remain_after_alignment():
    """Aligned DataFrame must have zero NaNs and exact expected feature columns."""
    dates = pd.bdate_range("2024-03-01", periods=10)
    rng = np.random.default_rng(7)
    raw = {
        "SP500": pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 10))), index=dates),
        "VIX": pd.Series(20.0 + np.cumsum(rng.normal(0, 0.5, 10)), index=dates),
        "EuroStoxx50": pd.Series(4000.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 10))), index=dates),
    }

    df = compute_aligned_returns(raw)

    assert list(df.columns) == ["SP500_Return", "VIX_Change", "EuroStoxx50_Return"]
    assert not df.isna().any().any()

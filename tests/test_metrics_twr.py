"""Unit tests for Step 7: cashflow-adjusted TWR, Sharpe, Reset-Peak MDD, and DCA summary."""

import numpy as np
import pandas as pd

from src.backtest import run_dca_backtest
from src.config import ProjectConfig
from src.metrics import (
    attach_twr_curves,
    compute_period_metrics,
    compute_twr_series,
)


def test_flat_market_with_monthly_dca_has_zero_twr_and_zero_mdd():
    """Flat 0% market with 10,000 THB monthly DCA must yield 0% TWR return, 0% MDD, 0 Sharpe."""
    dates = pd.bdate_range("2023-01-01", "2023-12-31")
    cfg = ProjectConfig(monthly_dca=10_000.0, annual_mmf_rate=0.0, exit_fee_rate=0.0)
    forecasts = pd.DataFrame(
        {
            "SP500_Return": np.zeros(len(dates)),
            "GARCH_Forecast_Vol": np.full(len(dates), 0.005),
            "Base_Forecast_Vol": np.full(len(dates), 0.005),
            "Hybrid_Forecast_Vol": np.full(len(dates), 0.005),
        },
        index=dates,
    )

    bt = attach_twr_curves(run_dca_backtest(forecasts, cfg))
    m = compute_period_metrics(bt, strategy_prefix="Naive", config=cfg, is_overall=True)

    assert np.isclose(m["TWR_Total_Return_Pct"], 0.0, atol=1e-10)
    assert np.isclose(m["TWR_CAGR_Pct"], 0.0, atol=1e-10)
    assert np.isclose(m["Max_Drawdown_Pct"], 0.0, atol=1e-10)
    assert np.isclose(m["Sharpe_Ratio"], 0.0, atol=1e-10)
    assert np.isclose(m["New_Capital_THB"], 120_000.0)
    assert np.isclose(m["Ending_Value_THB"], 120_000.0)
    assert np.isclose(m["Net_Profit_THB"], 0.0, atol=1e-10)


def test_subperiod_dca_no_double_subtraction_of_day1():
    """Sub-period slice must NOT double-subtract Month 1's DCA already embedded in start_val."""
    dates = pd.bdate_range("2022-01-01", "2023-12-31")
    cfg = ProjectConfig(monthly_dca=10_000.0, annual_mmf_rate=0.0, exit_fee_rate=0.0)
    forecasts = pd.DataFrame(
        {
            "SP500_Return": np.zeros(len(dates)),
            "GARCH_Forecast_Vol": np.full(len(dates), 0.005),
            "Base_Forecast_Vol": np.full(len(dates), 0.005),
            "Hybrid_Forecast_Vol": np.full(len(dates), 0.005),
        },
        index=dates,
    )

    bt = attach_twr_curves(run_dca_backtest(forecasts, cfg))
    year2 = bt.loc["2023-01-01":"2023-12-31"]
    m = compute_period_metrics(year2, strategy_prefix="Naive", config=cfg, is_overall=False)

    # Day 1 of 2023 already holds 120k (2022) + 10k (Jan 2023) = 130k
    assert np.isclose(m["Start_Value_THB"], 130_000.0)
    # Subsequent 2023 deposits: Feb..Dec = 11 * 10k = 110k (NOT 120k)
    assert np.isclose(m["New_Capital_THB"], 110_000.0)
    assert np.isclose(m["Ending_Value_THB"], 240_000.0)
    assert np.isclose(m["Net_Profit_THB"], 0.0, atol=1e-10)
    assert np.isclose(m["Profit_on_Capital_Pct"], 0.0, atol=1e-10)


def test_subperiod_mdd_resets_peak_independently():
    """Sub-period Max Drawdown must reset its peak to the start of the slice."""
    dates = pd.bdate_range("2022-01-01", periods=6)
    # Year 1 (days 0..2): rises to 2.0 then drops to 1.0 -> -50% drawdown
    # Year 2 (days 3..5): rises monotonically 1.0 -> 1.25 -> 1.5 -> 0% drawdown
    nav = pd.Series([1.0, 2.0, 1.0, 1.0, 1.25, 1.5], index=dates)
    df = pd.DataFrame(
        {
            "Hybrid_Value": nav * 10_000.0,
            "Hybrid_TWR_NAV": nav,
            "Cashflow": [10_000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=dates,
    )

    cfg = ProjectConfig()
    full_m = compute_period_metrics(df, strategy_prefix="Hybrid", config=cfg, is_overall=True)
    sub_m = compute_period_metrics(df.iloc[3:], strategy_prefix="Hybrid", config=cfg, is_overall=False)

    assert np.isclose(full_m["Max_Drawdown_Pct"], -50.0)
    assert np.isclose(sub_m["Max_Drawdown_Pct"], 0.0)
    assert np.isclose(sub_m["TWR_Total_Return_Pct"], 50.0)


def test_known_twr_return_and_sharpe_match_analytical_values():
    """Verify TWR series and annualized Sharpe against exact hand-calculated values."""
    dates = pd.bdate_range("2024-01-01", periods=5)
    # True market daily returns: Day 0 = init, Day 1 = +2%, Day 2 = -1%, Day 3 = +3%, Day 4 = +1%
    # Add an external 5,000 THB cashflow at end of Day 2
    true_rets = [0.0, 0.02, -0.01, 0.03, 0.01]
    cashflows = pd.Series([10_000.0, 0.0, 5_000.0, 0.0, 0.0], index=dates)

    vals = [10_000.0]
    for i in range(1, 5):
        vals.append(vals[-1] * (1.0 + true_rets[i]) + float(cashflows.iloc[i]))
    values = pd.Series(vals, index=dates)

    twr_ret, twr_nav = compute_twr_series(values, cashflows)
    np.testing.assert_allclose(twr_ret.to_numpy(), true_rets, rtol=1e-12, atol=1e-12)

    cfg = ProjectConfig(annual_rf_rate=0.02, trading_days_per_year=252)
    df = pd.DataFrame(
        {"Naive_Value": values, "Naive_TWR_NAV": twr_nav, "Cashflow": cashflows},
        index=dates,
    )
    m = compute_period_metrics(df, strategy_prefix="Naive", config=cfg, is_overall=True)

    r_arr = np.array(true_rets[1:])
    expected_total = (np.prod(1.0 + r_arr) - 1.0) * 100.0
    excess = r_arr - (0.02 / 252.0)
    expected_sharpe = (excess.mean() / excess.std(ddof=1)) * np.sqrt(252.0)

    assert np.isclose(m["TWR_Total_Return_Pct"], expected_total, rtol=1e-10)
    assert np.isclose(m["Sharpe_Ratio"], expected_sharpe, rtol=1e-10)

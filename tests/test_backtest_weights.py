"""Unit tests for Step 6: safe weight clipping, t->t+1 causality, exit fee, and T+3 queue."""

import numpy as np
import pandas as pd

from src.backtest import compute_target_weights, rebalance, run_dca_backtest
from src.config import ProjectConfig


def test_weight_clipping_and_negative_vol_protection():
    """Negative, zero, tiny, normal, and huge predicted vols must yield finite weights in [0, 1]."""
    dates = pd.bdate_range("2024-01-01", periods=6)
    vols = pd.Series([-0.02, 0.0, 1e-9, 0.005, 0.015, 0.10], index=dates)

    weights = compute_target_weights(vols, target_vol=0.15, min_vol_floor=1e-6)

    assert np.all(np.isfinite(weights))
    assert (weights >= 0.0).all()
    assert (weights <= 1.0).all()

    # Negative/zero/tiny vols hit floor -> annualized vol << 0.15 -> clipped cleanly to 1.0 (not negative/inf)
    assert weights.iloc[0] == 1.0
    assert weights.iloc[1] == 1.0
    assert weights.iloc[2] == 1.0

    # Normal high vol (0.015 * sqrt(252) ~= 0.2381) -> 0.15 / 0.2381 < 1.0
    expected_w4 = 0.15 / (0.015 * np.sqrt(252))
    assert np.isclose(weights.iloc[4], expected_w4)


def test_execution_causality_t_to_t_plus_1():
    """Weight decided at close of day t must govern return on day t+1, NOT day t."""
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    # Day 0: huge forecast vol -> weight ~ 0.0001 (almost 100% MMF)
    # Day 1: low forecast vol -> weight = 1.0 (100% S&P 500)
    # Day 1 has +10% log return; Day 2 has +0% return
    cfg = ProjectConfig(annual_mmf_rate=0.0, exit_fee_rate=0.0, monthly_dca=10_000.0)
    forecasts = pd.DataFrame(
        {
            "SP500_Return": [0.0, np.log(1.10), 0.0],
            "GARCH_Forecast_Vol": [100.0, 0.001, 0.001],  # w0 ~= 0, w1 = 1.0
            "Base_Forecast_Vol": [0.001, 0.001, 0.001],   # w0 = 1.0, w1 = 1.0
            "Hybrid_Forecast_Vol": [100.0, 0.001, 0.001],
        },
        index=dates,
    )

    bt = run_dca_backtest(forecasts, cfg)

    # Base held ~100% S&P 500 entering Day 1 -> earns full +10% (+1,000 THB)
    assert np.isclose(bt["Base_Value"].iloc[1], 11_000.0, atol=1e-6)
    # Hybrid held ~0% S&P 500 entering Day 1 (decided at close of Day 0) -> must NOT earn Day 1's +10%
    assert bt["Hybrid_Value"].iloc[1] < 10_005.0
    # After rebalancing to w1=1.0 at close of Day 1, Day 2 has 0% return -> unchanged
    assert np.isclose(bt["Hybrid_Value"].iloc[2], bt["Hybrid_Value"].iloc[1], atol=1e-6)


def test_exit_fee_and_t_plus_3_settlement_conservation():
    """Selling S&P 500 must deduct exact 0.107% fee and lock proceeds in T+3 queue for 3 days."""
    exit_fee = 0.00107
    sp500, mmf, queue = 10_000.0, 0.0, [0.0, 0.0, 0.0]

    # Day 0: Full sell (target_w = 0.0)
    sp500, mmf, queue = rebalance(sp500, mmf, queue, target_w=0.0, exit_fee_rate=exit_fee)
    expected_net = 10_000.0 * (1.0 - exit_fee)

    assert sp500 == 0.0
    assert mmf == 0.0
    assert queue == [0.0, 0.0, expected_net]

    # Day 1 & Day 2: funds still in transit -> unavailable in MMF for immediate buyback
    mmf += queue.pop(0)
    queue.append(0.0)
    assert mmf == 0.0
    assert queue == [0.0, expected_net, 0.0]

    mmf += queue.pop(0)
    queue.append(0.0)
    assert mmf == 0.0
    assert queue == [expected_net, 0.0, 0.0]

    # Day 3 (T+3): funds arrive in MMF
    mmf += queue.pop(0)
    queue.append(0.0)
    assert np.isclose(mmf, expected_net)
    assert queue == [0.0, 0.0, 0.0]


def test_monthly_dca_deposits_on_month_boundaries_only():
    """10,000 THB DCA cashflow must occur strictly on the first trading day of each month."""
    dates = pd.bdate_range("2024-01-01", "2024-03-31")
    cfg = ProjectConfig(monthly_dca=10_000.0)
    forecasts = pd.DataFrame(
        {
            "SP500_Return": np.zeros(len(dates)),
            "GARCH_Forecast_Vol": np.full(len(dates), 0.005),
            "Base_Forecast_Vol": np.full(len(dates), 0.005),
            "Hybrid_Forecast_Vol": np.full(len(dates), 0.005),
        },
        index=dates,
    )

    bt = run_dca_backtest(forecasts, cfg)

    deposit_days = bt.index[bt["Cashflow"] > 0]
    assert len(deposit_days) == 3  # Jan, Feb, Mar
    assert bt["Cashflow"].sum() == 30_000.0
    assert [d.month for d in deposit_days] == [1, 2, 3]
    # Naive portfolio in a 0% market equals exact cumulative DCA deposits
    assert np.isclose(bt["Naive_Value"].iloc[-1], 30_000.0)

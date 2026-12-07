"""Volatility-targeting weight calculation and realistic 3-bucket DCA backtesting engine."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import ProjectConfig


def compute_target_weights(
    forecast_vol_daily: pd.Series,
    target_vol: float = 0.15,
    min_vol_floor: float = 1e-6,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Convert daily-scale volatility forecasts to safe equity weights strictly in [0.0, 1.0].

    Applies a strictly positive floor (``min_vol_floor``) before annualization so linear
    neural network outputs <= 0 can never trigger division by zero or unintended short weights.
    """
    vol_arr = np.asarray(forecast_vol_daily, dtype=float)
    safe_daily_vol = np.maximum(vol_arr, min_vol_floor)
    annualized_vol = safe_daily_vol * np.sqrt(trading_days_per_year)
    raw_weights = target_vol / annualized_vol
    clipped = np.clip(raw_weights, 0.0, 1.0)
    return pd.Series(clipped, index=forecast_vol_daily.index, dtype=float)


def rebalance(
    sp500_val: float,
    mmf_val: float,
    queue: List[float],
    target_w: float,
    exit_fee_rate: float,
) -> Tuple[float, float, List[float]]:
    """Rebalance existing portfolio across S&P 500, MMF, and T+3 settlement queue.

    - Buying S&P 500 draws from available MMF with zero switch-in fee.
    - Selling S&P 500 deducts ``exit_fee_rate`` (0.107%) and places net proceeds into the
      back of the T+3 settlement queue.
    """
    q = list(queue)
    total_val = sp500_val + mmf_val + sum(q)
    target_sp500 = total_val * target_w

    if target_sp500 > sp500_val:
        buy_amount = min(target_sp500 - sp500_val, mmf_val)
        mmf_val -= buy_amount
        sp500_val += buy_amount
    elif target_sp500 < sp500_val:
        sell_amount = sp500_val - target_sp500
        sp500_val -= sell_amount
        net_sell = sell_amount * (1.0 - exit_fee_rate)
        q[-1] += net_sell

    return sp500_val, mmf_val, q


def run_dca_backtest(
    forecasts_df: pd.DataFrame,
    config: ProjectConfig,
) -> pd.DataFrame:
    """Run causal daily DCA backtest for Naive, GARCH Only, LSTM Only, and Hybrid strategies.

    Daily execution order on date t (ensuring w_t governs return r_{t+1}):
      1. Mark-to-market existing S&P 500 bucket by exp(r_t) and MMF bucket by (1 + daily_mmf).
      2. Settle T+3 queue slot arriving today into MMF.
      3. On the first trading day of each month, deposit monthly_dca split by w_t (0% entry fee).
      4. Rebalance existing portfolio toward target weight w_t (0.107% exit fee + T+3 on sells).
      5. Record end-of-day total portfolio values and external cashflows.
    """
    required_cols = (
        "SP500_Return",
        "GARCH_Forecast_Vol",
        "Base_Forecast_Vol",
        "Hybrid_Forecast_Vol",
    )
    missing = [c for c in required_cols if c not in forecasts_df.columns]
    if missing:
        raise KeyError(f"forecasts_df is missing required columns: {missing}")

    df = pd.DataFrame(index=forecasts_df.index)
    df.index.name = "Date"
    df["Actual_Return"] = forecasts_df["SP500_Return"].astype(float)

    ann_factor = np.sqrt(config.trading_days_per_year)
    df["GARCH_Forecast_Vol_Ann"] = (
        np.maximum(forecasts_df["GARCH_Forecast_Vol"].to_numpy(dtype=float), config.min_vol_floor)
        * ann_factor
    )
    df["Base_Forecast_Vol_Ann"] = (
        np.maximum(forecasts_df["Base_Forecast_Vol"].to_numpy(dtype=float), config.min_vol_floor)
        * ann_factor
    )
    df["Hybrid_Forecast_Vol_Ann"] = (
        np.maximum(forecasts_df["Hybrid_Forecast_Vol"].to_numpy(dtype=float), config.min_vol_floor)
        * ann_factor
    )

    df["W_Naive"] = 1.0
    df["W_GARCH"] = compute_target_weights(
        forecasts_df["GARCH_Forecast_Vol"],
        target_vol=config.target_vol,
        min_vol_floor=config.min_vol_floor,
        trading_days_per_year=config.trading_days_per_year,
    )
    df["W_Base"] = compute_target_weights(
        forecasts_df["Base_Forecast_Vol"],
        target_vol=config.target_vol,
        min_vol_floor=config.min_vol_floor,
        trading_days_per_year=config.trading_days_per_year,
    )
    df["W_Hybrid"] = compute_target_weights(
        forecasts_df["Hybrid_Forecast_Vol"],
        target_vol=config.target_vol,
        min_vol_floor=config.min_vol_floor,
        trading_days_per_year=config.trading_days_per_year,
    )

    daily_mmf = config.daily_mmf_rate
    exit_fee = config.exit_fee_rate
    monthly_dca = config.monthly_dca
    q_len = config.settlement_days

    # Initialize buckets for each strategy
    naive_val = 0.0
    buckets: Dict[str, Dict[str, object]] = {
        "GARCH": {"sp500": 0.0, "mmf": 0.0, "queue": [0.0] * q_len, "w_col": "W_GARCH"},
        "Base": {"sp500": 0.0, "mmf": 0.0, "queue": [0.0] * q_len, "w_col": "W_Base"},
        "Hybrid": {"sp500": 0.0, "mmf": 0.0, "queue": [0.0] * q_len, "w_col": "W_Hybrid"},
    }

    n = len(df)
    dates = df.index
    returns_arr = df["Actual_Return"].to_numpy(dtype=float)
    weights_arrs = {
        name: df[str(state["w_col"])].to_numpy(dtype=float)
        for name, state in buckets.items()
    }

    val_naive = np.empty(n, dtype=float)
    val_active = {name: np.empty(n, dtype=float) for name in buckets}
    cashflows = np.zeros(n, dtype=float)

    for i in range(n):
        ret_factor = float(np.exp(returns_arr[i]))
        is_first_day = (i == 0) or (dates[i].month != dates[i - 1].month) or (dates[i].year != dates[i - 1].year)
        deposit = monthly_dca if is_first_day else 0.0
        cashflows[i] = deposit

        # 1. Mark-to-market Naive DCA
        naive_val = naive_val * ret_factor + deposit
        val_naive[i] = naive_val

        # 2. Mark-to-market, T+3 settle, DCA deposit, and EOD rebalance for active strategies
        for name, state in buckets.items():
            sp500_v = float(state["sp500"]) * ret_factor
            mmf_v = float(state["mmf"]) * (1.0 + daily_mmf)
            q: List[float] = list(state["queue"])  # type: ignore[arg-type]

            # Settle funds arriving after T+3
            mmf_v += q.pop(0)
            q.append(0.0)

            w_t = float(weights_arrs[name][i])

            # Deposit monthly DCA according to today's target weight (zero entry fee)
            if deposit > 0.0:
                sp500_v += deposit * w_t
                mmf_v += deposit * (1.0 - w_t)

            # Rebalance existing holdings to w_t (takes effect for day t+1)
            sp500_v, mmf_v, q = rebalance(
                sp500_val=sp500_v,
                mmf_val=mmf_v,
                queue=q,
                target_w=w_t,
                exit_fee_rate=exit_fee,
            )

            state["sp500"] = sp500_v
            state["mmf"] = mmf_v
            state["queue"] = q
            val_active[name][i] = sp500_v + mmf_v + sum(q)

    df["Cashflow"] = cashflows
    df["Naive_Value"] = val_naive
    df["GARCH_Value"] = val_active["GARCH"]
    df["Base_Value"] = val_active["Base"]
    df["Hybrid_Value"] = val_active["Hybrid"]
    return df

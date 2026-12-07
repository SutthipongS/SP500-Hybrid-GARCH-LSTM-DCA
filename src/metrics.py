"""Cashflow-adjusted Time-Weighted Return (TWR) metrics and DCA performance summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import ProjectConfig

STRATEGY_SPECS: Tuple[Tuple[str, str], ...] = (
    ("Naive", "Naive DCA"),
    ("GARCH", "GARCH Only"),
    ("Base", "LSTM Only"),
    ("Hybrid", "Hybrid (GARCH+LSTM)"),
)


@dataclass(frozen=True)
class EvaluationPeriod:
    """Definition of a backtest evaluation window with explicit sample regime tag."""

    name: str
    sample_tag: str
    start: Optional[str] = None
    end: Optional[str] = None
    is_overall: bool = False


def compute_twr_series(
    values: pd.Series,
    cashflows: pd.Series,
) -> Tuple[pd.Series, pd.Series]:
    """Compute cashflow-adjusted daily Time-Weighted Returns (TWR) and Unitized NAV.

    Because DCA cashflows C_t occur at the end of day t (after mark-to-market):
        r_t^TWR = (V_t - C_t - V_{t-1}) / V_{t-1},   for t >= 1
        r_0^TWR = 0.0
        NAV_t   = prod_{k=0..t} (1 + r_k^TWR),       with NAV_0 = 1.0
    """
    vals = values.to_numpy(dtype=float)
    cfs = cashflows.to_numpy(dtype=float)
    n = len(vals)

    twr_ret = np.zeros(n, dtype=float)
    for i in range(1, n):
        prev_v = vals[i - 1]
        if prev_v > 0.0:
            twr_ret[i] = (vals[i] - cfs[i] - prev_v) / prev_v
        else:
            twr_ret[i] = 0.0

    twr_ret_series = pd.Series(twr_ret, index=values.index, dtype=float)
    twr_nav_series = (1.0 + twr_ret_series).cumprod()
    return twr_ret_series, twr_nav_series


def attach_twr_curves(
    backtest_df: pd.DataFrame,
    strategy_prefixes: Sequence[str] = ("Naive", "GARCH", "Base", "Hybrid"),
) -> pd.DataFrame:
    """Attach daily TWR returns, Unitized NAV, and full-sample TWR drawdown for every strategy."""
    df = backtest_df.copy()
    cashflows = df["Cashflow"]

    for prefix in strategy_prefixes:
        val_col = f"{prefix}_Value"
        twr_ret, twr_nav = compute_twr_series(df[val_col], cashflows)
        df[f"{prefix}_TWR_Return"] = twr_ret
        df[f"{prefix}_TWR_NAV"] = twr_nav
        peak = twr_nav.cummax()
        df[f"{prefix}_TWR_Drawdown"] = (twr_nav / peak) - 1.0

    return df


def compute_reset_peak_drawdown(nav_slice: pd.Series) -> pd.Series:
    """Compute drawdown series with peak reset to the start of ``nav_slice``."""
    rebased = nav_slice / float(nav_slice.iloc[0])
    return (rebased / rebased.cummax()) - 1.0


def compute_period_metrics(
    df_slice: pd.DataFrame,
    strategy_prefix: str,
    config: ProjectConfig,
    is_overall: bool = False,
) -> Dict[str, float]:
    """Compute standardized TWR metrics and non-double-counted DCA cashflow summary for one slice."""
    val_col = f"{strategy_prefix}_Value"
    nav_col = f"{strategy_prefix}_TWR_NAV"

    values = df_slice[val_col]
    cashflows = df_slice["Cashflow"]

    if nav_col in df_slice.columns:
        nav_sub = df_slice[nav_col]
    else:
        _, nav_sub = compute_twr_series(values, cashflows)

    # Rebase NAV to 1.0 at slice start -> period TWR return, CAGR, Sharpe, Reset-Peak MDD
    rebased_nav = nav_sub / float(nav_sub.iloc[0])
    daily_twr = rebased_nav.pct_change().dropna()

    twr_total_ret = (float(rebased_nav.iloc[-1]) - 1.0) * 100.0
    n_days = max(len(daily_twr), 1)
    years = n_days / config.trading_days_per_year
    if float(rebased_nav.iloc[-1]) > 0.0 and years > 0.0:
        twr_cagr = (float(rebased_nav.iloc[-1]) ** (1.0 / years) - 1.0) * 100.0
    else:
        twr_cagr = -100.0

    excess_ret = daily_twr - config.daily_rf_rate
    vol_daily = float(excess_ret.std(ddof=1)) if len(excess_ret) > 1 else 0.0
    if vol_daily > 1e-12:
        sharpe = (float(excess_ret.mean()) / vol_daily) * np.sqrt(config.trading_days_per_year)
    else:
        sharpe = 0.0

    ann_vol = (float(daily_twr.std(ddof=1)) * np.sqrt(config.trading_days_per_year) * 100.0) if len(daily_twr) > 1 else 0.0

    dd_sub = compute_reset_peak_drawdown(rebased_nav)
    max_dd = float(dd_sub.min()) * 100.0

    # Complementary DCA cashflow summary (strictly avoiding Day-1 double subtraction)
    end_val = float(values.iloc[-1])
    if is_overall:
        start_val = 0.0
        new_capital = float(cashflows.sum())
        capital_base = new_capital
        net_profit = end_val - new_capital
    else:
        # values.iloc[0] ALREADY embeds cashflows.iloc[0] -> only sum subsequent deposits
        start_val = float(values.iloc[0])
        new_capital = float(cashflows.iloc[1:].sum())
        capital_base = start_val + new_capital
        net_profit = end_val - start_val - new_capital

    profit_pct = (net_profit / capital_base) * 100.0 if capital_base > 0.0 else 0.0

    return {
        "TWR_Total_Return_Pct": twr_total_ret,
        "TWR_CAGR_Pct": twr_cagr,
        "Annualized_Vol_Pct": ann_vol,
        "Sharpe_Ratio": sharpe,
        "Max_Drawdown_Pct": max_dd,
        "Start_Value_THB": start_val,
        "New_Capital_THB": new_capital,
        "Ending_Value_THB": end_val,
        "Net_Profit_THB": net_profit,
        "Profit_on_Capital_Pct": profit_pct,
    }


def get_default_evaluation_periods(config: ProjectConfig) -> List[EvaluationPeriod]:
    """Return the 6 standard evaluation windows with explicit In-Sample / Out-of-Sample labels."""
    return [
        EvaluationPeriod(
            name="Overall History (2016-2026)",
            sample_tag="Full Sample: In-Sample + OOS",
            is_overall=True,
        ),
        EvaluationPeriod(
            name="COVID-19 Crash (2020)",
            sample_tag="In-Sample Stress Test",
            start="2020-01-01",
            end="2020-12-31",
        ),
        EvaluationPeriod(
            name="Inflation & Rate Hike Bear Market (2022)",
            sample_tag="In-Sample Stress Test",
            start="2022-01-01",
            end="2022-12-31",
        ),
        EvaluationPeriod(
            name="Out-of-Sample Test (2023-2025)",
            sample_tag="Out-of-Sample",
            start=config.test_start,
            end=config.test_end,
        ),
        EvaluationPeriod(
            name="Live Out-of-Sample Test (2026)",
            sample_tag="Live OOS",
            start=config.live_start,
            end=config.live_end,
        ),
        EvaluationPeriod(
            name="Combined Out-of-Sample (2023-2026)",
            sample_tag="OOS + Live",
            start=config.test_start,
            end=config.live_end,
        ),
    ]


def build_summary_tables(
    portfolio_df: pd.DataFrame,
    config: ProjectConfig,
    periods: Optional[Sequence[EvaluationPeriod]] = None,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Build TWR Metrics and DCA Cashflow Summary tables for every evaluation period."""
    eval_periods = list(periods) if periods is not None else get_default_evaluation_periods(config)
    df_with_twr = portfolio_df if "Naive_TWR_NAV" in portfolio_df.columns else attach_twr_curves(portfolio_df)

    results: Dict[str, Dict[str, pd.DataFrame]] = {}
    for period in eval_periods:
        if period.start is None and period.end is None:
            df_slice = df_with_twr
        else:
            df_slice = df_with_twr.loc[period.start : period.end]

        if df_slice.empty or len(df_slice) < 2:
            continue

        twr_rows = []
        dca_rows = []
        for prefix, label in STRATEGY_SPECS:
            m = compute_period_metrics(
                df_slice=df_slice,
                strategy_prefix=prefix,
                config=config,
                is_overall=period.is_overall,
            )
            twr_rows.append(
                {
                    "Strategy": label,
                    "TWR Return (%)": m["TWR_Total_Return_Pct"],
                    "TWR CAGR (%)": m["TWR_CAGR_Pct"],
                    "Ann. Vol (%)": m["Annualized_Vol_Pct"],
                    "Sharpe Ratio": m["Sharpe_Ratio"],
                    "Max Drawdown (%)": m["Max_Drawdown_Pct"],
                }
            )
            dca_rows.append(
                {
                    "Strategy": label,
                    "Start Value (THB)": m["Start_Value_THB"],
                    "New Capital (THB)": m["New_Capital_THB"],
                    "Ending Value (THB)": m["Ending_Value_THB"],
                    "Net Profit (THB)": m["Net_Profit_THB"],
                    "Profit / Capital (%)": m["Profit_on_Capital_Pct"],
                }
            )

        key = f"{period.name} [{period.sample_tag}]"
        results[key] = {
            "twr": pd.DataFrame(twr_rows),
            "dca": pd.DataFrame(dca_rows),
        }

    return results

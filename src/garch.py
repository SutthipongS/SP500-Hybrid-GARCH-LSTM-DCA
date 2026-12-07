"""Leakage-free quarterly expanding-window GARCH(1,1) volatility modeling."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from arch import arch_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GarchParams:
    """Extracted GARCH(1,1) parameters on percentage-scaled (x100) returns."""

    mu: float
    omega: float
    alpha: float
    beta: float


@dataclass(frozen=True)
class RefitRecord:
    """Audit record for a single GARCH fit or quarterly refit event."""

    label: str
    refit_start_date: pd.Timestamp
    fit_data_end_date: pd.Timestamp
    n_obs: int
    converged: bool
    fallback_used: bool
    reason: str
    params: GarchParams


@dataclass
class ExpandingGarchResult:
    """Outputs from quarterly expanding-window GARCH(1,1) estimation."""

    garch_vol_5d: pd.Series
    latest_fitted_model: Any
    refit_log: List[RefitRecord]


def _validate_and_extract_params(fitted_res: Any) -> Tuple[bool, Optional[GarchParams], str]:
    """Check convergence flag, parameter finiteness, positivity, and covariance stationarity."""
    conv_flag = int(getattr(fitted_res, "convergence_flag", -1))
    if conv_flag != 0:
        return False, None, f"Non-zero convergence_flag={conv_flag}"

    try:
        p = fitted_res.params
        mu = float(p["mu"])
        omega = float(p["omega"])
        alpha = float(p["alpha[1]"])
        beta = float(p["beta[1]"])
    except Exception as exc:  # pragma: no cover - defensive extraction
        return False, None, f"Failed to extract GARCH parameters: {exc}"

    vals = [mu, omega, alpha, beta]
    if not all(np.isfinite(vals)):
        return False, None, "Non-finite GARCH parameter values"
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0:
        return False, None, f"Invalid variance parameters (omega={omega}, alpha={alpha}, beta={beta})"
    if (alpha + beta) >= 1.0:
        return False, None, f"Non-stationary persistence alpha+beta={alpha + beta:.6f} >= 1.0"

    return True, GarchParams(mu=mu, omega=omega, alpha=alpha, beta=beta), "OK"


def _fit_garch_once(returns_scaled: pd.Series) -> Tuple[bool, Any, Optional[GarchParams], str]:
    """Fit GARCH(1,1) with constant mean and normal errors, catching any numerical failure."""
    try:
        model = arch_model(
            returns_scaled,
            vol="Garch",
            p=1,
            q=1,
            mean="Constant",
            dist="Normal",
        )
        fitted_res = model.fit(disp="off", show_warning=False)
    except Exception as exc:
        return False, None, None, f"Exception during GARCH fit: {exc}"

    ok, params, reason = _validate_and_extract_params(fitted_res)
    if not ok:
        return False, None, None, reason
    return True, fitted_res, params, "OK"


def compute_garch_5d_vol(
    params: GarchParams,
    returns_scaled: np.ndarray,
    init_var: float,
    horizon: int = 5,
    scale: float = 100.0,
) -> Tuple[np.ndarray, float]:
    """Recursively filter variance and compute causal H-day horizon daily-scale volatility.

    For each index i in ``returns_scaled``:
      1. ``curr_var`` is sigma^2_t | F_{t-1}.
      2. After observing r_t at close of day t, compute 1-step-ahead variance:
         sigma^2_{t+1|t} = omega + alpha * (r_t - mu)^2 + beta * sigma^2_t
      3. Propagate h = 2..H analytically:
         sigma^2_{t+h|t} = omega + (alpha + beta) * sigma^2_{t+h-1|t}
      4. Average the H variance forecasts and take sqrt / scale to match daily-scale
         forward realized volatility over [t+1 .. t+H].

    Returns:
        Tuple of (vol_5d_array, next_var_after_last_obs).
    """
    n = len(returns_scaled)
    vol_out = np.empty(n, dtype=float)
    persistence = params.alpha + params.beta
    curr_var = float(init_var)

    for i in range(n):
        eps = float(returns_scaled[i]) - params.mu
        h1_var = params.omega + params.alpha * (eps * eps) + params.beta * curr_var

        sum_var = h1_var
        prev_h_var = h1_var
        for _ in range(1, horizon):
            prev_h_var = params.omega + persistence * prev_h_var
            sum_var += prev_h_var

        vol_out[i] = np.sqrt(max(sum_var / horizon, 0.0)) / scale
        curr_var = h1_var

    return vol_out, curr_var


def _forecast_train_in_sample_5d(
    fitted_res: Any,
    params: GarchParams,
    returns_scaled_train: np.ndarray,
    horizon: int = 5,
    scale: float = 100.0,
) -> Tuple[np.ndarray, float]:
    """Compute causal H-day forecasts across the initial training window from fitted cond. vol."""
    cond_var = np.square(np.asarray(fitted_res.conditional_volatility, dtype=float))
    persistence = params.alpha + params.beta
    n = len(returns_scaled_train)
    vol_out = np.empty(n, dtype=float)

    last_h1_var = float(cond_var[-1])
    for i in range(n):
        eps = float(returns_scaled_train[i]) - params.mu
        h1_var = params.omega + params.alpha * (eps * eps) + params.beta * float(cond_var[i])

        sum_var = h1_var
        prev_h_var = h1_var
        for _ in range(1, horizon):
            prev_h_var = params.omega + persistence * prev_h_var
            sum_var += prev_h_var

        vol_out[i] = np.sqrt(max(sum_var / horizon, 0.0)) / scale
        last_h1_var = h1_var

    return vol_out, last_h1_var


def fit_expanding_quarterly_garch(
    returns_series: pd.Series,
    train_end_date: pd.Timestamp,
    horizon: int = 5,
    scale: float = 100.0,
) -> ExpandingGarchResult:
    """Fit GARCH(1,1) on train, then refit quarterly via expanding window with fallback.

    Procedure:
      1. Initial fit uses returns strictly <= ``train_end_date``.
      2. For post-train dates, any partial calendar quarter immediately following
         ``train_end_date`` is recursively filtered using the initial train parameters.
      3. At the first trading day t_Q of every subsequent calendar quarter (Q1–Q4),
         GARCH(1,1) is refitted on all returns strictly prior to t_Q (<= t_Q - 1).
      4. If a refit fails or does not converge (``convergence_flag != 0`` or exception),
         a warning is logged and the previous quarter's parameters are retained.
    """
    returns_clean = returns_series.dropna().sort_index()
    returns_scaled = returns_clean * scale
    train_end_ts = pd.Timestamp(train_end_date)

    train_mask = returns_scaled.index <= train_end_ts
    train_scaled = returns_scaled.loc[train_mask]
    if len(train_scaled) < 30:
        raise ValueError("Initial training series is too short to fit GARCH(1,1).")

    ok, latest_model, active_params, reason = _fit_garch_once(train_scaled)
    if not ok or active_params is None:
        raise RuntimeError(f"Initial GARCH(1,1) fit on training data failed: {reason}")

    refit_log: List[RefitRecord] = [
        RefitRecord(
            label="Initial_Train",
            refit_start_date=train_scaled.index[0],
            fit_data_end_date=train_scaled.index[-1],
            n_obs=len(train_scaled),
            converged=True,
            fallback_used=False,
            reason="OK",
            params=active_params,
        )
    ]

    # Compute causal 5-day forecasts over the training window
    train_vols, carry_next_var = _forecast_train_in_sample_5d(
        fitted_res=latest_model,
        params=active_params,
        returns_scaled_train=train_scaled.to_numpy(dtype=float),
        horizon=horizon,
        scale=scale,
    )

    vol_series = pd.Series(index=returns_scaled.index, dtype=float, name="GARCH_Vol_5d")
    vol_series.iloc[: len(train_scaled)] = train_vols

    # Post-train dates grouped by calendar quarter
    post_train = returns_scaled.loc[~train_mask]
    if post_train.empty:
        return ExpandingGarchResult(
            garch_vol_5d=vol_series,
            latest_fitted_model=latest_model,
            refit_log=refit_log,
        )

    train_end_quarter = train_scaled.index[-1].to_period("Q")
    post_quarters = post_train.index.to_period("Q")

    for quarter in post_quarters.unique():
        q_dates = post_train.index[post_quarters == quarter]
        q_start = q_dates[0]
        q_label = str(quarter)

        # If train ended mid-quarter, filter remaining days of that quarter with train params
        if quarter == train_end_quarter:
            q_vols, carry_next_var = compute_garch_5d_vol(
                params=active_params,
                returns_scaled=post_train.loc[q_dates].to_numpy(dtype=float),
                init_var=carry_next_var,
                horizon=horizon,
                scale=scale,
            )
            vol_series.loc[q_dates] = q_vols
            continue

        # Expanding history strictly prior to the quarter start (zero lookahead)
        history_scaled = returns_scaled.loc[returns_scaled.index < q_start]
        ok, cand_model, cand_params, cand_reason = _fit_garch_once(history_scaled)

        if ok and cand_params is not None and cand_model is not None:
            active_params = cand_params
            latest_model = cand_model
            # Derive exact entering variance for q_start from converged model
            last_cond_var = float(cand_model.conditional_volatility.iloc[-1]) ** 2
            last_eps = float(history_scaled.iloc[-1]) - active_params.mu
            init_var_q = (
                active_params.omega
                + active_params.alpha * (last_eps * last_eps)
                + active_params.beta * last_cond_var
            )
            refit_log.append(
                RefitRecord(
                    label=q_label,
                    refit_start_date=q_start,
                    fit_data_end_date=history_scaled.index[-1],
                    n_obs=len(history_scaled),
                    converged=True,
                    fallback_used=False,
                    reason="OK",
                    params=active_params,
                )
            )
        else:
            logger.warning(
                "GARCH refit failed for quarter %s (start=%s): %s. "
                "Falling back to previous converged parameters.",
                q_label,
                q_start.date(),
                cand_reason,
            )
            init_var_q = carry_next_var
            refit_log.append(
                RefitRecord(
                    label=q_label,
                    refit_start_date=q_start,
                    fit_data_end_date=history_scaled.index[-1],
                    n_obs=len(history_scaled),
                    converged=False,
                    fallback_used=True,
                    reason=cand_reason,
                    params=active_params,
                )
            )

        q_vols, carry_next_var = compute_garch_5d_vol(
            params=active_params,
            returns_scaled=post_train.loc[q_dates].to_numpy(dtype=float),
            init_var=init_var_q,
            horizon=horizon,
            scale=scale,
        )
        vol_series.loc[q_dates] = q_vols

    return ExpandingGarchResult(
        garch_vol_5d=vol_series,
        latest_fitted_model=latest_model,
        refit_log=refit_log,
    )

"""Unit tests for Step 4: leakage-free quarterly expanding-window GARCH(1,1) + fallback."""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.garch import (
    GarchParams,
    compute_garch_5d_vol,
    fit_expanding_quarterly_garch,
)


def _generate_synthetic_garch_returns(n_days: int = 750, seed: int = 123) -> pd.Series:
    """Simulate realistic GARCH(1,1) daily log returns across multiple years/quarters."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    omega, alpha, beta = 0.05, 0.10, 0.85
    rets = np.zeros(n_days)
    var = omega / (1.0 - alpha - beta)
    for t in range(n_days):
        rets[t] = np.sqrt(var) * rng.standard_normal()
        var = omega + alpha * (rets[t] ** 2) + beta * var
    return pd.Series(rets / 100.0, index=dates, name="SP500_Return")


def test_zero_lookahead_leakage_across_quarters():
    """Perturbing future returns in a later quarter must NOT change any earlier forecast."""
    returns = _generate_synthetic_garch_returns(n_days=600, seed=11)
    train_end = returns.index[350]  # ~1.4 years of train

    res_clean = fit_expanding_quarterly_garch(returns, train_end_date=train_end, horizon=5)

    # Identify a future quarter boundary after train_end
    post_refits = [r for r in res_clean.refit_log if r.label != "Initial_Train"]
    assert len(post_refits) >= 2
    shock_start = post_refits[1].refit_start_date

    # Apply a massive shock strictly from shock_start onward
    returns_shocked = returns.copy()
    returns_shocked.loc[shock_start:] = returns_shocked.loc[shock_start:] * 5.0 + 0.05

    res_shocked = fit_expanding_quarterly_garch(returns_shocked, train_end_date=train_end, horizon=5)

    before_mask = returns.index < shock_start
    np.testing.assert_allclose(
        res_clean.garch_vol_5d.loc[before_mask].to_numpy(),
        res_shocked.garch_vol_5d.loc[before_mask].to_numpy(),
        rtol=0.0,
        atol=0.0,
    )


def test_quarterly_refit_schedule_uses_strictly_prior_data():
    """Every quarterly refit must end strictly before the quarter's first trading day."""
    returns = _generate_synthetic_garch_returns(n_days=650, seed=22)
    train_end = returns.index[360]

    res = fit_expanding_quarterly_garch(returns, train_end_date=train_end, horizon=5)

    assert res.refit_log[0].label == "Initial_Train"
    assert res.refit_log[0].fit_data_end_date == train_end

    quarterly_records = res.refit_log[1:]
    assert len(quarterly_records) >= 3
    for rec in quarterly_records:
        assert rec.fit_data_end_date < rec.refit_start_date
        assert rec.n_obs >= res.refit_log[0].n_obs

    assert not res.garch_vol_5d.isna().any()
    assert (res.garch_vol_5d > 0.0).all()


def test_five_day_horizon_formula_matches_closed_form():
    """compute_garch_5d_vol must match hand-calculated analytical 5-day average variance."""
    params = GarchParams(mu=0.05, omega=0.04, alpha=0.10, beta=0.85)
    r_scaled = np.array([1.25])  # single day scaled return
    init_var = 1.0

    vol_arr, next_var = compute_garch_5d_vol(
        params=params,
        returns_scaled=r_scaled,
        init_var=init_var,
        horizon=5,
        scale=100.0,
    )

    eps = 1.25 - 0.05
    h1 = 0.04 + 0.10 * (eps ** 2) + 0.85 * 1.0
    h2 = 0.04 + 0.95 * h1
    h3 = 0.04 + 0.95 * h2
    h4 = 0.04 + 0.95 * h3
    h5 = 0.04 + 0.95 * h4
    expected_vol = np.sqrt((h1 + h2 + h3 + h4 + h5) / 5.0) / 100.0

    assert np.isclose(vol_arr[0], expected_vol, rtol=1e-12, atol=1e-12)
    assert np.isclose(next_var, h1, rtol=1e-12, atol=1e-12)


def test_convergence_failure_and_exception_fallback(caplog):
    """Non-zero convergence_flag and fit exceptions must fall back to previous params with warning."""
    returns = _generate_synthetic_garch_returns(n_days=580, seed=33)
    train_end = returns.index[320]

    from src.garch import _fit_garch_once as real_fit_once

    call_count = {"n": 0}

    def flaky_fit_once(series):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # Initial train fit succeeds normally
            return real_fit_once(series)
        if call_count["n"] == 2:
            # Simulate convergence_flag != 0 by returning a failed validation result
            fake_bad = SimpleNamespace(convergence_flag=4, params={})
            from src.garch import _validate_and_extract_params

            ok, params, reason = _validate_and_extract_params(fake_bad)
            return ok, None, params, reason
        if call_count["n"] == 3:
            # Simulate numerical exception during optimization
            return False, None, None, "Exception during GARCH fit: simulated LinAlgError"
        return real_fit_once(series)

    with caplog.at_level(logging.WARNING, logger="src.garch"):
        with patch("src.garch._fit_garch_once", side_effect=flaky_fit_once):
            res = fit_expanding_quarterly_garch(returns, train_end_date=train_end, horizon=5)

    initial_params = res.refit_log[0].params
    # Quarter 1 (call 2) and Quarter 2 (call 3) must both use fallback with initial_params
    assert res.refit_log[1].fallback_used is True
    assert res.refit_log[1].converged is False
    assert res.refit_log[1].params == initial_params

    assert res.refit_log[2].fallback_used is True
    assert res.refit_log[2].converged is False
    assert res.refit_log[2].params == initial_params

    # Warnings logged for both failed quarters
    warning_messages = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warning_messages) >= 2
    assert all(np.isfinite(res.garch_vol_5d))
    assert (res.garch_vol_5d > 0.0).all()

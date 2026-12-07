"""Unit tests for Step 5: 5-day forward RV target, embargoed splits, and sequence indexing."""

import numpy as np
import pandas as pd

from src.data import SplitBoundaries
from src.lstm import (
    build_sequences_with_context,
    compute_forward_realized_vol,
    create_embargoed_splits,
)


def test_forward_realized_vol_formula_and_tail_nans():
    """Target_Vol_5d[t] must equal sqrt(mean(r[t+1..t+5]^2)) with final 5 rows NaN."""
    dates = pd.bdate_range("2023-01-01", periods=10)
    rets = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02, 0.04, -0.03, 0.01, -0.02, 0.05], index=dates)

    rv = compute_forward_realized_vol(rets, horizon=5)

    expected_0 = np.sqrt(np.mean(np.square([-0.02, 0.03, -0.01, 0.02, 0.04])))
    expected_1 = np.sqrt(np.mean(np.square([0.03, -0.01, 0.02, 0.04, -0.03])))
    expected_4 = np.sqrt(np.mean(np.square([0.04, -0.03, 0.01, -0.02, 0.05])))

    assert np.isclose(rv.iloc[0], expected_0)
    assert np.isclose(rv.iloc[1], expected_1)
    assert np.isclose(rv.iloc[4], expected_4)
    assert rv.iloc[5:].isna().all()
    assert rv.iloc[:5].notna().all()


def test_five_day_embargo_prevents_label_overlap():
    """No 5-day forward label window [t+1..t+5] may overlap the subsequent split."""
    dates = pd.bdate_range("2020-01-01", periods=200)
    df = pd.DataFrame(
        {"SP500_Return": np.linspace(-0.01, 0.01, 200)},
        index=dates,
    )
    df["Target_Vol_5d"] = compute_forward_realized_vol(df["SP500_Return"], horizon=5)

    boundaries = SplitBoundaries(
        train_start=dates[0],
        train_end=dates[99],
        val_start=dates[100],
        val_end=dates[129],
        test_start=dates[130],
        test_end=dates[169],
        live_start=dates[170],
        live_end=dates[199],
    )

    splits = create_embargoed_splits(df, boundaries=boundaries, embargo_days=5)

    # Convert dates back to integer positions in full index
    pos = pd.Series(np.arange(len(dates)), index=dates)

    # Train max target day (last_train_pos + 5) must be strictly < val_start (100)
    assert pos[splits.train_dates[-1]] + 5 < pos[boundaries.val_start]
    # Val max target day must be strictly < test_start (130)
    assert pos[splits.val_dates[-1]] + 5 < pos[boundaries.test_start]
    # Test max target day must be strictly < live_start (170)
    assert pos[splits.test_dates[-1]] + 5 < pos[boundaries.live_start]


def test_sequence_indexing_fixes_two_day_shift_bug():
    """For target date t, X must span [t-20..t] and Y must be Target_Vol_5d[t] (not t+2)."""
    n = 60
    lookback = 21
    dates = pd.bdate_range("2022-01-01", periods=n)
    # Encode row index directly into features and target to verify exact alignment
    full_x = np.arange(n, dtype=float).reshape(-1, 1)
    full_y = (np.arange(n, dtype=float) * 10.0).reshape(-1, 1)

    target_dates = dates[30:40]
    xs, ys, valid_dates = build_sequences_with_context(
        full_scaled_x=full_x,
        full_index=dates,
        target_dates=target_dates,
        full_scaled_y=full_y,
        lookback=lookback,
    )

    assert len(xs) == 10
    assert list(valid_dates) == list(target_dates)

    # First requested sample is index 30 -> X covers [10..30], Y is full_y[30] = 300.0
    assert xs[0, 0, 0] == 10.0
    assert xs[0, -1, 0] == 30.0
    assert ys[0, 0] == 300.0

    # Last requested sample is index 39 -> X covers [19..39], Y is full_y[39] = 390.0
    assert xs[-1, 0, 0] == 19.0
    assert xs[-1, -1, 0] == 39.0
    assert ys[-1, 0] == 390.0


def test_boundary_prepending_preserves_first_split_day():
    """First trading day of Val/Test/Live must NOT be dropped when building lookback sequences."""
    n = 80
    lookback = 21
    dates = pd.bdate_range("2022-01-01", periods=n)
    full_x = np.ones((n, 4), dtype=float)
    full_y = np.ones((n, 1), dtype=float)

    test_dates = dates[50:70]  # 20 trading days starting at index 50
    xs, ys, valid_dates = build_sequences_with_context(
        full_scaled_x=full_x,
        full_index=dates,
        target_dates=test_dates,
        full_scaled_y=full_y,
        lookback=lookback,
    )

    # All 20 test days preserved, including test_dates[0]
    assert len(valid_dates) == len(test_dates)
    assert valid_dates[0] == test_dates[0]
    assert xs.shape == (20, lookback, 4)
    assert ys.shape == (20, 1)

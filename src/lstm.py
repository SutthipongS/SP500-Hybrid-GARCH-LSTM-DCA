"""5-day forward Realized Volatility target, embargoed splits, sequences, and LSTM ablation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from src.config import ProjectConfig, set_seeds
from src.data import SplitBoundaries, get_split_boundaries


@dataclass(frozen=True)
class EmbargoedSplits:
    """Supervised date indices for Train/Val/Test/Live after applying the forward-target embargo."""

    train_dates: pd.DatetimeIndex
    val_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    live_dates: pd.DatetimeIndex
    combined_oos_dates: pd.DatetimeIndex


@dataclass
class LSTMTrainingResult:
    """Complete artifacts, training histories, ablation tables, and full-period forecasts."""

    model_hybrid: Any
    model_base: Any
    scaler_x: MinMaxScaler
    scaler_x_base: MinMaxScaler
    scaler_y: MinMaxScaler
    history_hybrid: Dict[str, List[float]]
    history_base: Dict[str, List[float]]
    splits: EmbargoedSplits
    ablation_tables: Dict[str, pd.DataFrame]
    forecasts_df: pd.DataFrame


def compute_forward_realized_vol(
    returns: pd.Series,
    horizon: int = 5,
) -> pd.Series:
    """Compute daily-scale H-day forward Realized Volatility (RMS of returns[t+1 .. t+H]).

    Formula at row t:
        sigma_RV(t) = sqrt( (1 / H) * sum_{j=1..H} r_{t+j}^2 )

    The final ``horizon`` rows have NaN because future returns up to t + H do not exist.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    sq = returns.astype(float) ** 2
    fwd_mean_sq = sq.rolling(window=horizon, min_periods=horizon).mean().shift(-horizon)
    rv = np.sqrt(fwd_mean_sq)
    rv.name = f"Target_Vol_{horizon}d"
    return rv


def create_embargoed_splits(
    df_with_target: pd.DataFrame,
    boundaries: SplitBoundaries,
    target_col: str = "Target_Vol_5d",
    embargo_days: int = 5,
) -> EmbargoedSplits:
    """Split supervised observations chronologically with an embargo at every split boundary.

    Dropping the final ``embargo_days`` rows of Train, Val, and Test guarantees that no
    forward target window [t+1 .. t+H] overlaps the subsequent evaluation period.
    """
    valid = df_with_target.dropna(subset=[target_col])
    idx = valid.index

    train_idx = idx[(idx >= boundaries.train_start) & (idx <= boundaries.train_end)]
    val_idx = idx[(idx >= boundaries.val_start) & (idx <= boundaries.val_end)]

    if boundaries.test_start is not None and boundaries.test_end is not None:
        test_idx = idx[(idx >= boundaries.test_start) & (idx <= boundaries.test_end)]
    else:
        test_idx = pd.DatetimeIndex([])

    if boundaries.live_start is not None and boundaries.live_end is not None:
        live_idx = idx[(idx >= boundaries.live_start) & (idx <= boundaries.live_end)]
    else:
        live_idx = pd.DatetimeIndex([])

    if embargo_days > 0:
        if len(val_idx) > 0:
            train_idx = train_idx[:-embargo_days] if len(train_idx) > embargo_days else pd.DatetimeIndex([])
        if len(test_idx) > 0:
            val_idx = val_idx[:-embargo_days] if len(val_idx) > embargo_days else pd.DatetimeIndex([])
        if len(live_idx) > 0:
            test_idx = test_idx[:-embargo_days] if len(test_idx) > embargo_days else pd.DatetimeIndex([])

    if boundaries.test_start is not None:
        combined_oos_idx = idx[idx >= boundaries.test_start]
    else:
        combined_oos_idx = pd.DatetimeIndex([])

    return EmbargoedSplits(
        train_dates=train_idx,
        val_dates=val_idx,
        test_dates=test_idx,
        live_dates=live_idx,
        combined_oos_dates=combined_oos_idx,
    )


def build_sequences_with_context(
    full_scaled_x: np.ndarray,
    full_index: pd.DatetimeIndex,
    target_dates: pd.DatetimeIndex,
    full_scaled_y: Optional[np.ndarray] = None,
    lookback: int = 21,
) -> Tuple[np.ndarray, Optional[np.ndarray], pd.DatetimeIndex]:
    """Construct lookback sequences ending at exact date t, pulling prior context across boundaries.

    For each requested date t in ``target_dates`` (located at position ``pos`` in ``full_index``):
      - Input sequence X_t covers rows ``[pos - lookback + 1 .. pos]`` (length = ``lookback``).
      - Target value Y_t is ``full_scaled_y[pos]`` (the forward RV over ``[t+1 .. t+H]``).

    Because prior rows are read from ``full_scaled_x``, the first trading days of Val, Test,
    and Live are preserved without dropping a 21-day warm-up gap inside those splits.
    """
    if len(full_scaled_x) != len(full_index):
        raise ValueError("full_scaled_x and full_index must have identical length.")

    n_features = full_scaled_x.shape[1]
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    valid_dates: List[pd.Timestamp] = []

    pos_lookup = pd.Series(np.arange(len(full_index)), index=full_index)
    for dt in target_dates:
        if dt not in pos_lookup.index:
            continue
        pos = int(pos_lookup.loc[dt])
        if pos < lookback - 1:
            continue
        xs.append(full_scaled_x[pos - lookback + 1 : pos + 1])
        if full_scaled_y is not None:
            ys.append(full_scaled_y[pos])
        valid_dates.append(dt)

    if len(xs) == 0:
        empty_x = np.empty((0, lookback, n_features), dtype=float)
        empty_y = np.empty((0, 1), dtype=float) if full_scaled_y is not None else None
        return empty_x, empty_y, pd.DatetimeIndex([])

    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float) if full_scaled_y is not None else None
    return x_arr, y_arr, pd.DatetimeIndex(valid_dates)


def build_lstm_model(
    input_shape: Tuple[int, int],
    units: int = 50,
    dropout: float = 0.2,
    seed: int = 42,
) -> Any:
    """Create a 2-layer stacked LSTM architecture with deterministic seed initialization."""
    set_seeds(seed, set_tf=True)
    from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
    from tensorflow.keras.models import Sequential

    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(units=units, return_sequences=True),
            Dropout(dropout),
            LSTM(units=units, return_sequences=False),
            Dropout(dropout),
            Dense(units=1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def compute_forecast_metrics(
    actual: np.ndarray,
    predictions_map: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compute RMSE and MAE for all forecasting models on identical actual targets."""
    actual_1d = np.asarray(actual, dtype=float).reshape(-1)
    rows = []
    for model_name, pred in predictions_map.items():
        pred_1d = np.asarray(pred, dtype=float).reshape(-1)
        rmse = float(np.sqrt(mean_squared_error(actual_1d, pred_1d)))
        mae = float(mean_absolute_error(actual_1d, pred_1d))
        rows.append({"Model": model_name, "RMSE": rmse, "MAE": mae})
    return pd.DataFrame(rows)


def train_and_evaluate_models(
    df: pd.DataFrame,
    config: ProjectConfig,
    verbose: int = 0,
) -> LSTMTrainingResult:
    """Train Hybrid (GARCH+LSTM) and Baseline (LSTM Only) fairly and evaluate against GARCH Only."""
    from tensorflow.keras.callbacks import EarlyStopping

    work_df = df.copy()
    work_df[config.target_col] = compute_forward_realized_vol(
        work_df["SP500_Return"],
        horizon=config.forecast_horizon,
    )

    boundaries = get_split_boundaries(work_df.index, config)
    splits = create_embargoed_splits(
        work_df,
        boundaries=boundaries,
        target_col=config.target_col,
        embargo_days=config.embargo_days,
    )

    hybrid_cols = list(config.hybrid_features)
    base_cols = list(config.base_features)

    # Fit scalers strictly on the embargoed training split
    scaler_x = MinMaxScaler(feature_range=(0, 1))
    scaler_x_base = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    scaler_x.fit(work_df.loc[splits.train_dates, hybrid_cols])
    scaler_x_base.fit(work_df.loc[splits.train_dates, base_cols])
    scaler_y.fit(work_df.loc[splits.train_dates, [config.target_col]])

    full_scaled_x = scaler_x.transform(work_df[hybrid_cols])
    full_scaled_x_base = scaler_x_base.transform(work_df[base_cols])

    # Transform target safely on rows where target is finite
    full_scaled_y = np.full((len(work_df), 1), np.nan, dtype=float)
    valid_target_mask = work_df[config.target_col].notna().to_numpy()
    full_scaled_y[valid_target_mask] = scaler_y.transform(
        work_df.loc[valid_target_mask, [config.target_col]]
    )

    # Build train and validation sequences (identical validation dates & targets for both models)
    x_train, y_train, _ = build_sequences_with_context(
        full_scaled_x, work_df.index, splits.train_dates, full_scaled_y, config.lookback_days
    )
    x_val, y_val, _ = build_sequences_with_context(
        full_scaled_x, work_df.index, splits.val_dates, full_scaled_y, config.lookback_days
    )

    x_train_base, y_train_base, _ = build_sequences_with_context(
        full_scaled_x_base, work_df.index, splits.train_dates, full_scaled_y, config.lookback_days
    )
    x_val_base, y_val_base, _ = build_sequences_with_context(
        full_scaled_x_base, work_df.index, splits.val_dates, full_scaled_y, config.lookback_days
    )

    # Train Hybrid (GARCH+LSTM)
    model_hybrid = build_lstm_model(
        input_shape=(config.lookback_days, len(hybrid_cols)),
        units=config.lstm_units,
        dropout=config.lstm_dropout,
        seed=config.seed,
    )
    early_stop_hybrid = EarlyStopping(
        monitor="val_loss",
        patience=config.early_stopping_patience,
        restore_best_weights=True,
    )
    hist_hybrid = model_hybrid.fit(
        x_train,
        y_train,
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        validation_data=(x_val, y_val),
        callbacks=[early_stop_hybrid],
        shuffle=False,
        verbose=verbose,
    )

    # Train Baseline (LSTM Only) with identical validation set & fresh seed reset
    model_base = build_lstm_model(
        input_shape=(config.lookback_days, len(base_cols)),
        units=config.lstm_units,
        dropout=config.lstm_dropout,
        seed=config.seed,
    )
    early_stop_base = EarlyStopping(
        monitor="val_loss",
        patience=config.early_stopping_patience,
        restore_best_weights=True,
    )
    hist_base = model_base.fit(
        x_train_base,
        y_train_base,
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        validation_data=(x_val_base, y_val_base),
        callbacks=[early_stop_base],
        shuffle=False,
        verbose=verbose,
    )

    # Generate continuous full-history predictions (daily-scale 5-day horizon volatility)
    inference_dates = work_df.index[config.lookback_days - 1 :]
    x_full_hybrid, _, full_dates = build_sequences_with_context(
        full_scaled_x, work_df.index, inference_dates, None, config.lookback_days
    )
    x_full_base, _, _ = build_sequences_with_context(
        full_scaled_x_base, work_df.index, inference_dates, None, config.lookback_days
    )

    pred_hybrid_daily = scaler_y.inverse_transform(
        model_hybrid.predict(x_full_hybrid, verbose=0)
    ).reshape(-1)
    pred_base_daily = scaler_y.inverse_transform(
        model_base.predict(x_full_base, verbose=0)
    ).reshape(-1)

    forecasts_df = pd.DataFrame(index=full_dates)
    forecasts_df.index.name = "Date"
    forecasts_df["SP500_Return"] = work_df.loc[full_dates, "SP500_Return"]
    forecasts_df["Target_Vol_5d"] = work_df.loc[full_dates, config.target_col]
    forecasts_df["GARCH_Forecast_Vol"] = work_df.loc[full_dates, config.garch_col]
    forecasts_df["Base_Forecast_Vol"] = pred_base_daily
    forecasts_df["Hybrid_Forecast_Vol"] = pred_hybrid_daily

    # Fair Ablation Study across Test (2023-2025), Live (2026), and Combined OOS
    eval_windows = {
        "Test (2023-2025)": splits.test_dates,
        "Live (2026)": splits.live_dates,
        "Combined OOS (2023-2026)": splits.combined_oos_dates,
    }
    ablation_tables: Dict[str, pd.DataFrame] = {}
    for label, dates in eval_windows.items():
        common_dates = forecasts_df.index.intersection(dates)
        if len(common_dates) == 0:
            ablation_tables[label] = pd.DataFrame(columns=["Model", "RMSE", "MAE"])
            continue
        sub = forecasts_df.loc[common_dates]
        ablation_tables[label] = compute_forecast_metrics(
            actual=sub["Target_Vol_5d"].to_numpy(),
            predictions_map={
                "GARCH Only": sub["GARCH_Forecast_Vol"].to_numpy(),
                "LSTM Only": sub["Base_Forecast_Vol"].to_numpy(),
                "Hybrid (GARCH+LSTM)": sub["Hybrid_Forecast_Vol"].to_numpy(),
            },
        )

    return LSTMTrainingResult(
        model_hybrid=model_hybrid,
        model_base=model_base,
        scaler_x=scaler_x,
        scaler_x_base=scaler_x_base,
        scaler_y=scaler_y,
        history_hybrid={k: [float(v) for v in vals] for k, vals in hist_hybrid.history.items()},
        history_base={k: [float(v) for v in vals] for k, vals in hist_base.history.items()},
        splits=splits,
        ablation_tables=ablation_tables,
        forecasts_df=forecasts_df,
    )

"""Standardized local persistence for production models and scalers."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict


def save_production_artifacts(
    lstm_model: Any,
    garch_model: Any,
    scaler_x: Any,
    scaler_y: Any,
    output_dir: Path,
) -> Dict[str, Path]:
    """Export production Hybrid LSTM (.keras), latest GARCH model (.pkl), and scalers (.pkl)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    lstm_path = out_path / "model_lstm_hybrid.keras"
    garch_path = out_path / "model_garch_latest.pkl"
    scaler_x_path = out_path / "scaler_X.pkl"
    scaler_y_path = out_path / "scaler_Y.pkl"

    lstm_model.save(lstm_path)

    with open(garch_path, "wb") as f:
        pickle.dump(garch_model, f)

    with open(scaler_x_path, "wb") as f:
        pickle.dump(scaler_x, f)

    with open(scaler_y_path, "wb") as f:
        pickle.dump(scaler_y, f)

    return {
        "lstm_model": lstm_path,
        "garch_model": garch_path,
        "scaler_x": scaler_x_path,
        "scaler_y": scaler_y_path,
    }

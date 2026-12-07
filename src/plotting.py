"""Unified visualization builders and local SVG/PNG figure export utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.metrics import compute_reset_peak_drawdown

STRATEGY_STYLES: Tuple[Tuple[str, str, str], ...] = (
    ("Naive", "Naive DCA", "#d62728"),
    ("GARCH", "GARCH Only", "#ff7f0e"),
    ("Base", "LSTM Only", "#2ca02c"),
    ("Hybrid", "Hybrid (GARCH+LSTM)", "#1f77b4"),
)


def plot_eda_grid(
    df: pd.DataFrame,
    features: Sequence[str] = ("SP500_Return", "VIX_Change", "EuroStoxx50_Return"),
) -> Tuple[plt.Figure, np.ndarray]:
    """Plot 3x2 time-series and distribution (histogram + KDE) EDA grid."""
    sns.set_theme(style="whitegrid")
    titles = {
        "SP500_Return": "S&P 500 Daily Log Returns",
        "VIX_Change": "VIX Daily Change",
        "EuroStoxx50_Return": "Euro Stoxx 50 Open Log Returns",
    }
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    fig, axes = plt.subplots(len(features), 2, figsize=(16, 4 * len(features)))
    fig.suptitle(
        "Exploratory Data Analysis: S&P 500, VIX, and Euro Stoxx 50 (2016–2026)",
        fontsize=16,
        fontweight="bold",
        y=1.01,
    )

    for idx, feat in enumerate(features):
        color = colors[idx % len(colors)]
        title = titles.get(feat, feat)

        axes[idx, 0].plot(df.index, df[feat], color=color, alpha=0.85, linewidth=0.9)
        axes[idx, 0].set_title(f"{title} — Time Series", fontsize=12, fontweight="bold")
        axes[idx, 0].set_ylabel("Value")

        sns.histplot(
            df[feat],
            bins=100,
            kde=True,
            ax=axes[idx, 1],
            color=color,
            edgecolor="black",
            alpha=0.7,
        )
        axes[idx, 1].set_title(f"{title} — Distribution", fontsize=12, fontweight="bold")
        axes[idx, 1].set_ylabel("Frequency")

    fig.tight_layout()
    return fig, axes


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Feature Correlation Matrix (Full Sample EDA)",
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot annotated correlation heatmap."""
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        fmt=".3f",
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig, ax


def plot_garch_vs_returns(
    df: pd.DataFrame,
    garch_col: str = "GARCH_Vol_5d",
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot S&P 500 daily log returns against quarterly expanding-window GARCH 5-day volatility."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(
        df.index,
        df["SP500_Return"],
        label="S&P 500 Daily Log Returns",
        alpha=0.45,
        color="#1f77b4",
        linewidth=0.9,
    )
    ax.plot(
        df.index,
        df[garch_col],
        label="Quarterly Expanding GARCH(1,1) 5-Day Vol Forecast (Daily Scale)",
        color="#d62728",
        linewidth=1.5,
    )
    ax.set_title(
        "S&P 500 Returns vs. Expanding-Window GARCH(1,1) Volatility Forecast",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylabel("Daily Return / Volatility")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig, ax


def plot_training_history(
    history_hybrid: Dict[str, List[float]],
    history_base: Dict[str, List[float]],
) -> Tuple[plt.Figure, np.ndarray]:
    """Plot side-by-side Training vs Validation MSE loss curves for Hybrid and LSTM-Only."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)

    axes[0].plot(history_hybrid["loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(history_hybrid["val_loss"], label="Validation Loss", linewidth=1.8)
    axes[0].set_title("Hybrid (GARCH+LSTM) Learning Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss (Scaled)")
    axes[0].legend()

    axes[1].plot(history_base["loss"], label="Train Loss", linewidth=1.8)
    axes[1].plot(history_base["val_loss"], label="Validation Loss", linewidth=1.8)
    axes[1].set_title("Baseline (LSTM Only) Learning Curve", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    return fig, axes


def plot_period_comparison(
    df_slice: pd.DataFrame,
    title: str,
    mode: str = "all_4",
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """Plot Portfolio Value (THB) and Reset-Peak TWR Drawdown (%) for an evaluation window.

    Args:
        df_slice: Backtest DataFrame slice with ``*_Value`` and ``*_TWR_NAV`` columns.
        title: Descriptive title (including sample regime tag).
        mode: ``'all_4'`` plots all 4 strategies; ``'presentation'`` highlights Naive vs Hybrid.
    """
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9.5), gridspec_kw={"height_ratios": [2, 1]}
    )

    if mode == "presentation":
        # Clean 2-line presentation view: Naive DCA vs Hybrid (GARCH+LSTM)
        ax1.plot(
            df_slice.index,
            df_slice["Naive_Value"],
            label="Naive DCA (Baseline)",
            color="gray",
            linestyle="--",
            linewidth=2.0,
            alpha=0.85,
        )
        ax1.plot(
            df_slice.index,
            df_slice["Hybrid_Value"],
            label="Smart DCA (Hybrid GARCH+LSTM)",
            color="#1f77b4",
            linewidth=2.8,
        )

        last_dt = df_slice.index[-1]
        naive_end = float(df_slice["Naive_Value"].iloc[-1])
        hyb_end = float(df_slice["Hybrid_Value"].iloc[-1])
        ax1.text(
            last_dt,
            naive_end,
            f"  THB {naive_end:,.0f}",
            color="dimgray",
            fontsize=10,
            fontweight="bold",
            va="center",
        )
        ax1.text(
            last_dt,
            hyb_end,
            f"  THB {hyb_end:,.0f}",
            color="#1f77b4",
            fontsize=10,
            fontweight="bold",
            va="center",
        )

        naive_dd = compute_reset_peak_drawdown(df_slice["Naive_TWR_NAV"]) * 100.0
        hyb_dd = compute_reset_peak_drawdown(df_slice["Hybrid_TWR_NAV"]) * 100.0

        ax2.fill_between(df_slice.index, naive_dd, 0, color="#d62728", alpha=0.14)
        ax2.plot(
            df_slice.index,
            naive_dd,
            label="Naive DCA TWR Drawdown",
            color="#d62728",
            linewidth=1.2,
            alpha=0.65,
        )
        ax2.fill_between(df_slice.index, hyb_dd, 0, color="#1f77b4", alpha=0.12)
        ax2.plot(
            df_slice.index,
            hyb_dd,
            label="Hybrid AI TWR Drawdown",
            color="#1f77b4",
            linewidth=2.2,
        )

        textstr = (
            f"Reset-Peak TWR Max Drawdown:\n"
            f"Naive DCA: {naive_dd.min():.2f}%\n"
            f"Hybrid AI: {hyb_dd.min():.2f}%"
        )
        ax2.text(
            0.015,
            0.06,
            textstr,
            transform=ax2.transAxes,
            fontsize=11,
            fontweight="bold",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", alpha=0.92, edgecolor="black"),
        )
    else:
        for prefix, label, color in STRATEGY_STYLES:
            is_hyb = prefix == "Hybrid"
            lw = 2.5 if is_hyb else 1.5
            alpha = 1.0 if is_hyb else 0.65
            ax1.plot(
                df_slice.index,
                df_slice[f"{prefix}_Value"],
                label=label,
                color=color,
                linewidth=lw,
                alpha=alpha,
            )

            dd_pct = compute_reset_peak_drawdown(df_slice[f"{prefix}_TWR_NAV"]) * 100.0
            ax2.plot(
                df_slice.index,
                dd_pct,
                label=label,
                color=color,
                linewidth=2.0 if is_hyb else 1.2,
                alpha=0.95 if is_hyb else 0.55,
            )
            if prefix == "Naive":
                ax2.fill_between(df_slice.index, dd_pct, 0, color=color, alpha=0.06)

    ax1.set_title(f"Portfolio Growth (THB): {title}", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Portfolio Value (THB)")
    ax1.legend(loc="upper left")
    ax1.set_xlim(df_slice.index.min(), df_slice.index.max())

    ax2.set_title("True Time-Weighted Drawdown Comparison (Reset-Peak %)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("TWR Drawdown (%)")
    ax2.legend(loc="lower right")
    ax2.set_xlim(df_slice.index.min(), df_slice.index.max())

    fig.tight_layout()
    return fig, (ax1, ax2)


def save_figure(
    fig: plt.Figure,
    filename_stem: str,
    output_dir: Path,
    formats: Sequence[str] = ("svg", "png"),
    dpi: int = 150,
    show: bool = False,
) -> List[Path]:
    """Persist figure to disk with opaque white background BEFORE optional display."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fig.patch.set_facecolor("white")
    fig.patch.set_alpha(1.0)
    for ax in fig.get_axes():
        ax.set_facecolor("white")

    saved_paths: List[Path] = []
    for fmt in formats:
        target = output_path / f"{filename_stem}.{fmt}"
        fig.savefig(
            target,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
            transparent=False,
        )
        saved_paths.append(target)

    if show:
        plt.show()
    plt.close(fig)
    return saved_paths

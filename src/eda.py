"""Exploratory Data Analysis (EDA) and statistical diagnostics."""

from __future__ import annotations

from typing import Optional, Sequence

import pandas as pd
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.stattools import adfuller


def compute_descriptive_stats(
    df: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    arch_lags: int = 5,
) -> pd.DataFrame:
    """Compute descriptive statistics enriched with Skewness, Excess Kurtosis, ADF, and ARCH-LM."""
    cols = list(features) if features is not None else list(df.columns)
    stats = df[cols].describe().T

    skew_vals = []
    kurt_vals = []
    adf_stats = []
    adf_pvals = []
    arch_stats = []
    arch_pvals = []

    for col in cols:
        series = df[col].dropna()
        skew_vals.append(float(series.skew()))
        kurt_vals.append(float(series.kurtosis()))

        adf_res = adfuller(series, autolag="AIC")
        adf_stats.append(float(adf_res[0]))
        adf_pvals.append(float(adf_res[1]))

        lm_stat, lm_pval, _, _ = het_arch(series, nlags=arch_lags)
        arch_stats.append(float(lm_stat))
        arch_pvals.append(float(lm_pval))

    stats["Skewness"] = skew_vals
    stats["Excess_Kurtosis"] = kurt_vals
    stats["ADF_Stat"] = adf_stats
    stats["ADF_pValue"] = adf_pvals
    stats["ARCH_LM_Stat"] = arch_stats
    stats["ARCH_LM_pValue"] = arch_pvals
    return stats


def compute_correlation_matrix(
    df: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute the Pearson correlation matrix for selected features."""
    cols = list(features) if features is not None else list(df.columns)
    return df[cols].corr()

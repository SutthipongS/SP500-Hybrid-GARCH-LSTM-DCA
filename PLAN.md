# Implementation Plan: Hybrid GARCH-LSTM Volatility Targeting Refactor

This plan translates [SPEC.md](SPEC.md) into a concrete file inventory, dependency-ordered build sequence, and unit test suite. No code files will be created until this plan is confirmed.

---

## 1. Complete File Structure & Responsibilities

```text
IS_Refactor/
├── SPEC.md                                   # Approved technical specification (existing)
├── PLAN.md                                   # This implementation plan
├── README.md                                 # Portfolio documentation, architecture, usage & results guide
├── requirements.txt                          # Minimal local dependencies (no vectorbt, no Colab)
├── src/
│   ├── __init__.py                           # Package marker exposing top-level version/exports
│   ├── config.py                             # Typed ProjectConfig dataclass, constants, paths, set_seeds()
│   ├── data.py                               # yfinance download, per-asset returns, SP500 calendar alignment, split boundaries
│   ├── eda.py                                # Summary stats (Skew/Kurtosis), ADF stationarity, ARCH-LM test, correlation matrix
│   ├── garch.py                              # Quarterly expanding-window GARCH(1,1), convergence/exception fallback, 5d forecast
│   ├── lstm.py                               # 5d forward RV target, 5d embargoed splits, lookback-prepended sequences, Hybrid/Base LSTM & ablation eval
│   ├── backtest.py                           # Safe volatility-targeting weights [0, 1], standalone rebalance(), 3-bucket DCA engine (S&P500/MMF/T+3)
│   ├── metrics.py                            # Cashflow-adjusted TWR daily returns, Unitized NAV, Sharpe, Reset-Peak MDD, DCA cashflow summary
│   ├── plotting.py                           # Pure matplotlib/seaborn figure builders returning (fig, axes) + save_figure() (savefig before show)
│   └── export.py                             # Standardized local model/scaler persistence (.keras + .pkl) to outputs/models/
├── notebooks/
│   └── volatility_targeting_pipeline.ipynb   # Clean English portfolio notebook orchestrating Steps 1–8 via src/
├── tests/
│   ├── test_data_alignment.py                # Unit tests for Step 1 return calculation & holiday alignment
│   ├── test_garch_expanding.py               # Unit tests for Step 4 zero leakage, quarterly refit, fallback & 5d formula
│   ├── test_sequences_embargo.py             # Unit tests for Step 5 target RV, 5d embargo, sequence indexing & boundary prepending
│   ├── test_backtest_weights.py              # Unit tests for Step 6 vol floor, [0, 1] clipping, t->t+1 causality, fee & T+3 queue
│   └── test_metrics_twr.py                   # Unit tests for Step 7 TWR stripping, Sharpe, Reset-Peak MDD & non-double-counted DCA
├── outputs/
│   ├── figures/                              # Auto-created directory for exported .svg / .png charts
│   └── models/                               # Auto-created directory for model_lstm_hybrid.keras, model_garch_latest.pkl, scaler_X.pkl, scaler_Y.pkl
└── IS_Step_1to7 clear output.ipynb           # Legacy reference notebook (kept read-only)
```

### Module Interfaces (Key Functions)

| File | Core Functions / Classes |
| :--- | :--- |
| `src/config.py` | `ProjectConfig` (dataclass with dates, tickers, lookback=21, horizon=5, embargo=5, target_vol=0.15, DCA/fee/MMF/RF rates, output paths), `set_seeds(seed=42)` |
| `src/data.py` | `download_raw_prices(config)`, `compute_aligned_returns(raw_series_dict)` (pure function for easy testing), `load_and_prepare_data(config)`, `get_split_boundaries(index, config)` |
| `src/eda.py` | `compute_descriptive_stats(df)` (describe + Skewness + Excess Kurtosis + ADF + ARCH-LM), `compute_correlation_matrix(df, features)` |
| `src/garch.py` | `compute_garch_5d_vol(mu, omega, alpha, beta, returns_scaled, init_var)`, `fit_expanding_quarterly_garch(returns_series, train_end_date)` -> returns `(garch_vol_5d_series, latest_fitted_model, refit_log)` |
| `src/lstm.py` | `compute_forward_realized_vol(returns, horizon=5)`, `create_embargoed_splits(df, boundaries, embargo_days=5)`, `build_sequences_with_context(full_X, split_index, target_Y, lookback=21)`, `build_lstm_model(input_shape, seed)`, `train_and_evaluate_models(df, config)` |
| `src/backtest.py` | `compute_target_weights(forecast_vol_daily, target_vol=0.15, min_vol_floor=1e-6)`, `rebalance(sp500_val, mmf_val, queue, target_w, exit_fee_rate)`, `run_dca_backtest(returns, weight_map, config)` |
| `src/metrics.py` | `compute_twr_series(values, cashflows)`, `compute_period_metrics(df_slice, strategy_prefix, config)`, `build_summary_tables(backtest_df, periods, config)` |
| `src/plotting.py` | `plot_eda_grid(df)`, `plot_correlation_heatmap(corr)`, `plot_garch_vs_returns(df)`, `plot_training_history(history, title)`, `plot_period_comparison(df, title, mode)`, `save_figure(fig, filename, output_dir, formats, show)` |
| `src/export.py` | `save_production_artifacts(lstm_model, garch_model, scaler_x, scaler_y, output_dir)` |

---

## 2. Step-by-Step Build Sequence

Modules are ordered strictly bottom-up by dependency so every layer can be imported and tested immediately without broken references:

| Phase | Step | Files to Create | Depends On | Key Design Notes |
| :---: | :---: | :--- | :--- | :--- |
| **A. Foundation** | 1 | `requirements.txt`, `src/__init__.py`, `src/config.py` | None | Includes `yfinance`, `pandas`, `numpy`, `scipy`, `statsmodels`, `arch`, `scikit-learn`, `tensorflow`, `matplotlib`, `seaborn`, `pytest`, `nbformat`. No `vectorbt`. |
| **B. Data & EDA** | 2 | `src/data.py` | `config.py` | Separate network fetch (`download_raw_prices`) from pure transform (`compute_aligned_returns`) so unit tests run offline. `get_split_boundaries()` provides a single source of truth for `train_end` shared by both `garch.py` and `lstm.py`. |
| | 3 | `src/eda.py` | `config.py` | Uses `statsmodels.tsa.stattools.adfuller` and `statsmodels.stats.diagnostic.het_arch` (ARCH-LM). |
| **C. Models** | 4 | `src/garch.py` | `config.py` | Initial fit strictly on `<= train_end`. Any partial quarter immediately after `train_end` filters recursively with initial train params until the next calendar quarter boundary, then refits every quarter start `t_Q` using data strictly `<= t_Q - 1`. Validates `convergence_flag == 0`, finite positive params, and stationarity ($\alpha + \beta < 1$); falls back to prior quarter params + `logging.warning` on failure. |
| | 5 | `src/lstm.py` | `config.py`, `data.py` | Computes `Target_Vol_5d`, applies 5-day embargo to `train`/`val`/`test`, fits scalers strictly on embargoed `train`, builds lookback-prepended sequences (`X[t-20..t] -> Y[t]`), trains Hybrid & Base with identical `validation_data`, seed reset, and `EarlyStopping(patience=5, restore_best_weights=True)`. Generates continuous full-history predictions for Step 6 backtesting and separate Test / Live / Combined OOS ablation tables. |
| **D. Strategy & Eval** | 6 | `src/backtest.py` | `config.py` | Computes clipped weights `[0.0, 1.0]` with `MIN_VOL_FLOOR = 1e-6`, executes daily loop (`MtM -> T+3 arrival -> monthly DCA -> EOD rebalance`), outputs portfolio values, cashflows, and weights for all 4 strategies. |
| | 7 | `src/metrics.py` | `config.py` | Computes daily cashflow-adjusted TWR, Unitized NAV (`start=1.0`), TWR Total/Annualized Return, Annualized Sharpe ($r_f = 2\%$), Reset-Peak MDD per sub-period, and DCA cashflow summary (explicitly excluding Day-1 embedded cashflow from sub-period `new_capital`). |
| **E. Outputs** | 8 | `src/plotting.py`, `src/export.py` | `config.py` | `plotting.py` builds clean figures without premature `plt.show()`, saves white-background `.svg`/`.png` into `outputs/figures/`. `export.py` saves `.keras` + `.pkl` into `outputs/models/`. |
| **F. Verification** | 9 | `tests/test_*.py` (5 files) | `src/*` | Run `pytest -v` to verify all mathematical, leakage, alignment, and fallback invariants offline before running the full notebook. |
| **G. Portfolio Delivery** | 10 | `notebooks/volatility_targeting_pipeline.ipynb`, `README.md` | All `src/*` | Build clean English notebook calling `src/`, execute end-to-end (or smoke-verify), confirm exported figures/models in `outputs/`, and write portfolio `README.md`. |

---

## 3. Unit Test Suite Specification (`tests/`)

All tests will use **deterministic synthetic data** (zero network calls, fast execution in seconds) to mathematically prove every bug fix from the audit:

### 1. `tests/test_data_alignment.py`
- **`test_eu_holiday_preserves_us_trading_day_and_single_day_return`:** Constructs a synthetic 5-day series where Euro Stoxx 50 is closed on Day 3 (NaN) while S&P 500 trades normally. Asserts Day 3 is **kept** in the aligned DataFrame, `EuroStoxx50_Return` on Day 3 is `0.0`, and `SP500_Return` on Days 3 & 4 are exact 1-day log returns (never a 2-day cumulative return).
- **`test_us_holiday_dropped_and_eu_return_computed_before_align`:** Constructs a US holiday (S&P 500 NaN, EU open). Asserts alignment follows the S&P 500 calendar without corrupting EU's native 1-day return calculation.
- **`test_no_nans_remain_after_alignment`:** Verifies output contains zero NaNs and exact expected columns (`SP500_Return`, `VIX_Change`, `EuroStoxx50_Return`).

### 2. `tests/test_garch_expanding.py`
- **`test_zero_lookahead_leakage_across_quarters`:** Runs `fit_expanding_quarterly_garch` on a synthetic multi-quarter return series, then drastically perturbs returns after quarter $Q_k$ (`+50%` shock) and re-runs. Asserts every `GARCH_Vol_5d` forecast strictly before $Q_k$ is **bit-for-bit identical** (`np.allclose(..., atol=0)`).
- **`test_quarterly_refit_schedule_uses_strictly_prior_data`:** Inspects the returned `refit_log` to verify initial fit ends at `train_end_date` and every subsequent refit date $t_Q$ uses training end date strictly $< t_Q$.
- **`test_five_day_horizon_formula_matches_closed_form`:** Manually computes $\frac{1}{100}\sqrt{\frac{1}{5}\sum_{h=1}^{5}\hat{\sigma}^2_{t+h|t}}$ for known $(\mu, \omega, \alpha, \beta, r_t, \sigma_t^2)$ and asserts exact equality with `compute_garch_5d_vol`.
- **`test_convergence_failure_and_exception_fallback`:** Mocks `arch_model(...).fit` to return `convergence_flag = 4` on one quarter and raise `RuntimeError` on another. Asserts no crash occurs, a warning is logged, previous converged parameters are reused, and all output forecasts remain finite and positive.

### 3. `tests/test_sequences_embargo.py`
- **`test_forward_realized_vol_formula_and_tail_nans`:** Feeds known returns `[0.01, -0.02, ...]` and verifies `Target_Vol_5d[t]` equals $\sqrt{\frac{1}{5}\sum_{j=1}^{5} r_{t+j}^2}$ exactly, with the last 5 rows NaN.
- **`test_five_day_embargo_prevents_label_overlap`:** Verifies that for every row $t$ in embargoed `train`, $t + 5$ is strictly before the first date of `val`; similarly for `val -> test` and `test -> live`.
- **`test_sequence_indexing_fixes_two_day_shift_bug`:** Uses monotonically numbered synthetic features `[0, 1, 2, ...]` and verifies that for target date index $t$, `X[k]` ends at exact feature row $t$ (covering `[t-20 .. t]`) and `Y[k]` equals `Target_Vol_5d[t]` (covering returns `[t+1 .. t+5]`)—not `t+2`.
- **`test_boundary_prepending_preserves_first_split_day`:** Verifies `build_sequences_with_context` produces a prediction for the very **first trading day** of `val`, `test`, and `live` (zero dropped 21-day warm-up gap inside splits).

### 4. `tests/test_backtest_weights.py`
- **`test_weight_clipping_and_negative_vol_protection`:** Passes negative (`-0.02`), zero (`0.0`), tiny (`1e-9`), normal (`0.01`), and huge (`0.10`) daily predicted volatilities into `compute_target_weights`. Asserts all weights are finite and strictly within `[0.0, 1.0]` with no `inf` or `NaN`.
- **`test_execution_causality_t_to_t_plus_1`:** Sets `w[0] = 0.0` (100% MMF) and `w[1] = 1.0` (100% S&P 500) with a `+10%` shock on Day 1 and `+0%` on Day 2. Asserts portfolio does **not** receive Day 1's `+10%` shock (because Day 1 return uses `w[0] = 0.0`), and switching to `w[1] = 1.0` at close of Day 1 only affects Day 2+.
- **`test_exit_fee_and_t_plus_3_settlement_conservation`:** Triggers a full sell from S&P 500 to MMF on Day $k$ with 0% market/MMF return. Verifies exact `0.107%` fee deduction, funds stay in `queue` (unavailable for immediate buyback) for 3 trading days, and arrive in `mmf_val` on Day $k + 3$.
- **`test_monthly_dca_deposits_on_month_boundaries_only`:** Runs across 3 calendar months and verifies `10,000 THB` cashflows occur exclusively on the first trading day of each month.

### 5. `tests/test_metrics_twr.py`
- **`test_flat_market_with_monthly_dca_has_zero_twr_and_zero_mdd`:** Runs backtest + metrics on a 12-month synthetic market with `0.0%` daily return and `10,000 THB` monthly DCA. Asserts `TWR Total Return == 0.00%`, `Max Drawdown == 0.00%`, `Total Invested == 120,000 THB`, and Sharpe is not artificially inflated by monthly cashflows.
- **`test_subperiod_dca_no_double_subtraction_of_day1`:** Slices a 12-month sub-period (`Year 2`) from a 24-month continuous DCA portfolio where Day 1 of Year 2 already includes Month 13's 10,000 THB deposit. Asserts sub-period `new_capital` counts **11** subsequent deposits (`110,000 THB`), not 12 (`120,000 THB`), and `Ending Value - Start Value - New Capital == Exact Dollar Profit`.
- **`test_subperiod_mdd_resets_peak_independently`:** Creates a NAV series that peaks at `2.0` in Year 1, drops to `1.0` at start of Year 2, then rises smoothly to `1.5` throughout Year 2. Asserts Year 2's Reset-Peak Max Drawdown is `0.00%` (not `-50.00%` leaked from Year 1's peak).
- **`test_known_twr_return_and_sharpe_match_analytical_values`:** Validates TWR CAGR and Annualized Sharpe Ratio against exact hand-calculated values on a deterministic alternating return stream.

---

## 4. Verification Workflow After Implementation

1. Run `pytest -v` and confirm **100% pass** across all 5 test files.
2. Execute the full pipeline end-to-end locally via `notebooks/volatility_targeting_pipeline.ipynb` (or a runner check), confirming:
   - Zero Colab imports or errors
   - Clean Ablation Study tables (Test 2023–2025, Live 2026, Combined OOS)
   - Clean Step 7 TWR + DCA tables with explicit `[In-Sample]` / `[Out-of-Sample]` / `[Live OOS]` labels
   - Non-blank `.svg` and `.png` charts generated in `outputs/figures/`
   - Production artifacts (`model_lstm_hybrid.keras`, `model_garch_latest.pkl`, `scaler_X.pkl`, `scaler_Y.pkl`) generated in `outputs/models/`.

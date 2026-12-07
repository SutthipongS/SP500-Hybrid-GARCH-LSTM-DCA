# Technical Specification: Hybrid GARCH-LSTM Volatility Targeting Refactor

## 1. Project Overview & Goals

This document defines the technical specification for refactoring the capstone project **"Volatility Targeting Investment Strategy Using Hybrid Deep Learning (GARCH-LSTM)"** from the legacy Colab notebook (`IS_Step_1to7 clear output.ipynb`) into a statistically rigorous, leakage-free, locally runnable, portfolio-grade Python repository.

### Core Objectives
1. **Statistical & Quant Rigor:** Eliminate all data leakage (full-sample GARCH fitting, label overlap across splits), fix sequence indexing and execution alignment bugs, and standardize evaluation metrics for cashflow-bearing (DCA) portfolios.
2. **Fair Model Benchmarking (Ablation Study):** Evaluate **GARCH Only**, **LSTM Only**, and **Hybrid (GARCH+LSTM)** on the exact same 5-day forward Realized Volatility target, validation set, and out-of-sample test windows.
3. **Production-Ready Engineering:** Modularize core logic into `src/`, remove all Colab-specific and duplicate code, standardize model/figure exports, and write all code, documentation, charts, and tables in clean English.

---

## 2. Target Repository Architecture

The legacy notebook (`IS_Step_1to7 clear output.ipynb`) will be preserved untouched as a reference while building the refactored structure below:

```text
IS_Refactor/
├── SPEC.md                                   # This specification document
├── README.md                                 # Portfolio overview, methodology, and setup guide
├── requirements.txt                          # Clean, pinned/minimal dependency list (no vectorbt)
├── src/
│   ├── __init__.py
│   ├── config.py                             # Central parameters, dates, tickers, paths, seeds
│   ├── data.py                               # Data download, per-asset returns, calendar alignment
│   ├── eda.py                                # Descriptive stats (Skew/Kurtosis), ADF, ARCH-LM, Corr
│   ├── garch.py                              # Quarterly expanding-window GARCH(1,1) + fallback + 5d forecast
│   ├── lstm.py                               # Embargoed splits, sequences, Hybrid/Base LSTM training & eval
│   ├── backtest.py                           # Volatility targeting weights & 3-bucket DCA engine (T+3, MMF, fee)
│   ├── metrics.py                            # TWR NAV, Sharpe Ratio, Reset-Peak MDD, DCA cashflow summary
│   ├── plotting.py                           # Unified plotting & local SVG/PNG export (savefig before show)
│   └── export.py                             # Standardized artifact persistence (.keras + .pkl)
├── notebooks/
│   └── volatility_targeting_pipeline.ipynb   # Clean narrative notebook calling src/ modules end-to-end
├── tests/
│   ├── test_data_alignment.py                # Verify no multi-day holiday returns & calendar integrity
│   ├── test_garch_expanding.py               # Verify zero leakage, quarterly refit, fallback trigger
│   ├── test_sequences_embargo.py             # Verify 5-day embargo, t -> t+1..t+5 alignment, no dropped days
│   ├── test_backtest_weights.py              # Verify weight bounds [0, 1], vol floor, T+3 queue, exit fee
│   └── test_metrics_twr.py                   # Verify cashflow-adjusted TWR, Sharpe, MDD, no double-subtract
├── outputs/
│   ├── figures/                              # Exported SVG/PNG charts
│   └── models/                               # Exported production artifacts (.keras, .pkl)
└── IS_Step_1to7 clear output.ipynb           # Original notebook (read-only reference)
```

---

## 3. Global Configuration & Reproducibility (`src/config.py`)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `SEED` | `42` | Reset before each model initialization/training (`random`, `numpy`, `tensorflow`) |
| `START_DATE` | `'2016-01-01'` | Raw download start date |
| `END_DATE` | `'2026-06-30'` | Raw download end date (yfinance upper bound; covers through Jun 2026 or latest available) |
| `TRAIN_VAL_END` | `'2022-12-31'` | End of Train+Val development block (90% Train / 10% Val chronological split) |
| `TEST_START` / `TEST_END` | `'2023-01-01'` / `'2025-12-31'` | Out-of-Sample (OOS) evaluation period |
| `LIVE_START` / `LIVE_END` | `'2026-01-01'` / `'2026-06-30'` | Live OOS evaluation period |
| `LOOKBACK_DAYS` | `21` | LSTM input sequence length (~1 trading month) |
| `FORECAST_HORIZON` | `5` | 5-trading-day forward volatility target horizon |
| `EMBARGO_DAYS` | `5` | Embargo gap at Train/Val, Val/Test, and Test/Live boundaries |
| `TARGET_VOL` | `0.15` | Annualized volatility target (15%) |
| `MONTHLY_DCA` | `10_000.0` | Monthly contribution (THB) on first trading day of each month |
| `EXIT_FEE_RATE` | `0.00107` | S&P 500 E-Class switch-out fee (0.107%) |
| `ANNUAL_MMF_RATE` | `0.015` | Money Market Fund annual yield (1.5%, daily = `0.015 / 252`) |
| `ANNUAL_RF_RATE` | `0.02` | Risk-free rate for Sharpe Ratio (2.0%, daily = `0.02 / 252`) |
| `SETTLEMENT_DAYS` | `3` | `T+3` settlement queue when selling S&P 500 into MMF |
| `TRADING_DAYS_PER_YEAR` | `252` | Annualization factor |

> **Note on Warnings:** Remove blanket `warnings.filterwarnings('ignore')`. Only suppress known benign warnings selectively so numerical or convergence warnings remain visible.

---

## 4. Step-by-Step Technical Specification

### Step 1: Data Acquisition & Calendar Alignment (`src/data.py`)
- **Tickers & Price Fields:**
  - `SP500` (`^GSPC`): `Close` (16:00 EST)
  - `VIX` (`^VIX`): `Close` (16:15 EST)
  - `EuroStoxx50` (`^STOXX50E`): `Open` (~09:00 CET / 03:00 EST, strictly known prior to US close on date $t$)
- **Documentation Sync:** Clearly document the exact date range (`2016–2026`) and specify that `Open` applies only to Euro Stoxx 50 while S&P 500 and VIX use `Close`.
- **Return Calculation Before Alignment (Fixing the Holiday-Drop Bug):**
  1. Download each ticker individually and drop any missing rows on its **own** trading calendar first.
  2. Compute transformations on each asset's native series:
     - `SP500_Return`: $r_t^{\text{SP500}} = \ln(P_t / P_{t-1})$
     - `EuroStoxx50_Return`: $r_t^{\text{EU}} = \ln(\text{Open}_t / \text{Open}_{t-1})$
     - `VIX_Change`: $\Delta \text{VIX}_t = \text{VIX}_t - \text{VIX}_{t-1}$
  3. **Align to the S&P 500 trading calendar** (left-reindex `VIX_Change` and `EuroStoxx50_Return` onto the `SP500_Return` index):
     - On US trading days where Europe is closed (holiday), fill missing `EuroStoxx50_Return` with `0.0` (no new European session return occurred) and any rare missing `VIX_Change` with `0.0`.
     - Drop only the initial NaN row from the first-day shift.
  - **Result:** No US trading days are lost, and no S&P 500 daily return is ever distorted into a 2-day cumulative return.

### Step 2 & 3: EDA & Statistical Diagnostics (`src/eda.py`)
- **Plots:** 3×2 time-series & distribution (histogram + KDE) grid for `SP500_Return`, `VIX_Change`, `EuroStoxx50_Return`, plus a Correlation Matrix heatmap (note clearly whether correlation is computed on the full sample for EDA or on the development set).
- **Enhanced Descriptive Statistics Table:**
  - Standard `.describe()` metrics (`count`, `mean`, `std`, `min`, `25%`, `50%`, `75%`, `max`)
  - **Skewness** and **Excess Kurtosis** (quantifying asymmetry and fat tails)
  - **Augmented Dickey-Fuller (ADF) Test** (statistic & p-value confirming stationarity)
  - **Engle's ARCH-LM Test** on `SP500_Return` (statistic & p-value statistically confirming volatility clustering / ARCH effects to justify GARCH)

### Step 4: Quarterly Expanding-Window GARCH(1,1) (`src/garch.py`)
- **Model Specification:** `arch_model(returns_scaled, vol='Garch', p=1, q=1, mean='Constant', dist='Normal')`, where `returns_scaled = SP500_Return * 100`.
- **Leakage-Free Quarterly Expanding-Window Procedure:**
  1. **Initial Fit (Train Period):** Fit GARCH(1,1) strictly on `train_df` returns only. Use the fitted parameters to compute the 5-day horizon volatility forecast for every date $t \in \text{train\_df}$ using information strictly up to $t$ (causal filtering).
  2. **Quarterly Expanding Refits (Val / Test / Live):**
     - Partition all post-train dates by calendar quarter (`YYYY-Q1`, `Q2`, `Q3`, `Q4`).
     - At the start of each quarter $Q$ (first trading day $t_Q$), refit GARCH(1,1) on the expanding history strictly up to $t_Q - 1$ (`SP500_Return.loc[:prev_day] * 100`).
     - **Convergence & Exception Fallback:** Check `res.convergence_flag == 0` and catch any runtime/optimization exceptions during `.fit()`. If a refit fails or fails to converge (`convergence_flag != 0` or invalid/non-stationary parameters), log a clear warning (quarter label + reason) and retain the parameters from the last successfully converged quarter.
     - **Out-of-Sample Recursive Filtering within Quarter $Q$:** For each day $t$ inside quarter $Q$, update the conditional variance recursively using the quarter's frozen parameters $(\mu, \omega, \alpha, \beta)$ and observed return $r_t$ (known at close of day $t$), then compute the **5-day horizon volatility forecast** strictly as of close of day $t$.
- **5-Day Horizon Forecast Formula (Unit-Matched to Step 5 Target):**
  - At close of day $t$, given 1-step-ahead conditional variance $\hat{\sigma}^2_{t+1|t} = \omega + \alpha \epsilon_t^2 + \beta \sigma_t^2$ (where $\epsilon_t = r_t - \mu$), the $h$-step-ahead variance forecasts for $h = 2, \dots, 5$ follow the closed-form GARCH(1,1) recursion:
    $$\hat{\sigma}^2_{t+h|t} = \omega + (\alpha + \beta)\,\hat{\sigma}^2_{t+h-1|t}$$
  - The 5-day daily-scale volatility forecast (unscaled by `/ 100`) is:
    $$\hat{\sigma}^{\text{GARCH},5}_{t+1:t+5 | t} = \frac{1}{100}\sqrt{\frac{1}{5}\sum_{h=1}^{5} \hat{\sigma}^2_{t+h|t}}$$
  - Store this column as `GARCH_Vol_5d` at row $t$. It serves both as:
    1. **Feature #4** entering the Hybrid LSTM at close of day $t$, and
    2. **Baseline Forecast** for the **GARCH Only** model (fairly matched in unit and 5-day horizon).
- **Production Artifact:** Retain the **most recently converged GARCH fitted object** (end of dataset) for export in Step 8 (`outputs/models/model_garch.pkl`).

### Step 5: Hybrid GARCH-LSTM & Ablation Study (`src/lstm.py`)
- **Target Definition (5-Day Forward Realized Volatility):**
  - For each date $t$, define the target label `Target_Vol_5d` as the daily-scale Root Mean Square (RMS) of the next 5 trading days' S&P 500 log returns:
    $$y_t = \sigma^{\text{RV},5}_{t+1:t+5} = \sqrt{\frac{1}{5}\sum_{j=1}^{5} r_{t+j}^2}$$
  - Drop the final 5 rows of the dataset where $t+5$ is unavailable for supervised evaluation (while keeping full feature history available for live inference if needed).
- **Chronological Split with 5-Trading-Day Embargo:**
  - Development set (`<= 2022-12-31`) split chronologically: first 90% = `train`, last 10% = `val`.
  - `test`: `2023-01-01` to `2025-12-31`; `live`: `2026-01-01` to `2026-06-30`.
  - **Embargo Rule (`EMBARGO_DAYS = 5`):** To guarantee zero overlap between any 5-day forward target window $[t+1, t+5]$ and the subsequent split, drop the **last 5 rows** of `train` (before `val`), the **last 5 rows** of `val` (before `test`), and the **last 5 rows** of `test` (before `live`) from supervised training/evaluation sets.
- **Scaling (Strictly Train-Fitted):**
  - Fit `scaler_X` (4 features: `SP500_Return`, `VIX_Change`, `EuroStoxx50_Return`, `GARCH_Vol_5d`), `scaler_X_base` (3 features, excluding `GARCH_Vol_5d`), and `scaler_Y` (`Target_Vol_5d`) strictly on the embargoed `train` split only.
- **Exact Sequence Indexing & Boundary Handling (Fixing the 2-Day Shift & Dropped-Days Bugs):**
  - For target date $t$, the input sequence covers the 21 trading days ending on $t$:
    $$X_t = \text{features}[t - 20 \dots t], \quad Y_t = \text{Target\_Vol\_5d}[t] = \sigma^{\text{RV},5}_{t+1:t+5}$$
  - **Boundary Lookback Prepending:** When constructing `X_val`, `X_test`, and `X_live`, prepend the preceding `LOOKBACK_DAYS - 1` (20) rows of historical features from the full feature frame so that the **first date of each split** is evaluated without dropping 21 trading days.
- **Model Architecture & Fair Training:**
  - Both **Hybrid (GARCH+LSTM)** (4 features) and **Baseline (LSTM Only)** (3 features) use identical architecture (`Input` -> `LSTM(50, return_sequences=True)` -> `Dropout(0.2)` -> `LSTM(50)` -> `Dropout(0.2)` -> `Dense(1)`), optimizer (`adam`), loss (`mse`), `batch_size=32`, `shuffle=False`.
  - Reset random seeds (`set_seeds(42)`) immediately before instantiating/training each model.
  - Both models train with the **exact same validation set** (`validation_data=(X_val, Y_val)` / `(X_val_base, Y_val)`).
  - Use `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)` (with `max_epochs=50`).
- **Forecasting Evaluation (Ablation Table):**
  - Evaluate **GARCH Only**, **LSTM Only**, and **Hybrid (GARCH+LSTM)** using `RMSE` and `MAE` against `Target_Vol_5d` separately on:
    1. **Test Set (2023–2025)**
    2. **Live Set (2026)**
    3. **Combined OOS (2023–2026)**

### Step 6: Volatility Targeting Strategy & DCA Backtest (`src/backtest.py`)
- **Forecast Annualization & Safe Weight Clipping:**
  - Clip predicted daily-scale volatility at a positive floor (`MIN_VOL_FLOOR = 1e-6`) before annualizing (`* np.sqrt(252)`), preventing division by zero or negative weights from linear LSTM outputs.
  - Target weight decided at close of day $t$:
    $$w_t = \text{clip}\!\left(\frac{\text{TARGET\_VOL}}{\max(\hat{\sigma}_{t+1:t+5|t}, 10^{-6}) \cdot \sqrt{252}},\; 0.0,\; 1.0\right)$$
- **Causal Execution Order (`t -> t+1` Alignment):**
  - Define `rebalance(sp500_val, mmf_val, queue, target_w, exit_fee_rate)` as a standalone pure function (outside the daily loop).
  - On each trading day $t$:
    1. **Mark-to-Market:** Existing `sp500_val` compounds by $\exp(r_t^{\text{SP500}})$ (using the weight allocated at close of $t-1$); `mmf_val` compounds by $(1 + 0.015 / 252)$.
    2. **T+3 Settlement Arrival:** Pop oldest slot from 3-day `queue` into `mmf_val`; append `0.0`.
    3. **Monthly DCA Contribution:** On the first trading day of each month (`t == 0` or month changed), deposit `10,000 THB` split by `w_t` into `sp500_val` and `(1 - w_t)` into `mmf_val` (zero entry fee).
    4. **End-of-Day Rebalancing:** Rebalance existing portfolio toward `w_t` (using `Forecast_Vol` produced at close of day $t$ for days $t+1 \dots t+5$):
       - Buy S&P 500 from available `mmf_val` (zero switch-in fee).
       - Sell excess S&P 500 into `queue[-1]` after deducting `0.107%` exit fee.
    5. **Record State:** Store end-of-day total portfolio value (`sp500 + mmf + sum(queue)`), cashflow $C_t \in \{0, 10000\}$, and weight $w_t$.
- **Strategies Simulated:** `Naive DCA` (100% S&P 500), `GARCH Only`, `LSTM Only`, and `Hybrid (GARCH+LSTM)`.

### Step 7: Performance Evaluation & Stress Testing (`src/metrics.py`, `src/plotting.py`)
- **Cashflow-Adjusted Time-Weighted Return (TWR) Engine:**
  - Since DCA deposits $C_t$ occur at the end of day $t$ (after mark-to-market), the exact 1-day TWR is:
    $$r_t^{\text{TWR}} = \frac{V_t - C_t - V_{t-1}}{V_{t-1}}$$
    (applied uniformly to **every** period—Overall, 2020, 2022, OOS, Live—completely eliminating fake DCA return spikes).
  - Construct a unitized **TWR NAV curve**: $N_0 = 1.0$, $N_t = N_{t-1}(1 + r_t^{\text{TWR}})$.
- **Standardized Quant Metrics (per period):**
  1. **TWR Total Return (%)** & **TWR Annualized Return (CAGR, %)** from period-sliced TWR NAV.
  2. **Annualized Sharpe Ratio:**
     $$\text{Sharpe} = \frac{\text{mean}(r_t^{\text{TWR}} - r_{f,\text{daily}})}{\text{std}(r_t^{\text{TWR}} - r_{f,\text{daily}})} \times \sqrt{252}$$
  3. **True Max Drawdown (%):** Computed on **period-sliced TWR NAV** with Peak reset to the start of each sub-period (`(NAV_sub / NAV_sub.cummax() - 1).min() * 100`), unmasked by DCA cash inflows.
  4. **Complementary DCA Cashflow Summary:**
     - `Total Invested (THB)` (for Overall) or `Start Value + New Capital Added (THB)` (for sub-periods, carefully excluding any Day-1 cashflow already embedded in `Start Value` so no deposit is ever double-subtracted).
     - `Ending Portfolio Value (THB)`
     - `Net Dollar Profit (THB)` & `Profit / Capital (%)` (or Modified Dietz Return).
- **Evaluation Windows & Explicit Sample Labels:**
  1. **Overall History (2016–2026)** — `[Full Sample: In-Sample + OOS]`
  2. **COVID-19 Crash (2020)** — `[In-Sample Stress Test]`
  3. **Inflation & Rate Hike Bear Market (2022)** — `[In-Sample Stress Test]`
  4. **Out-of-Sample Test (2023–2025)** — `[Out-of-Sample]`
  5. **Live Out-of-Sample Test (2026)** — `[Live OOS]`
  6. **Combined Out-of-Sample (2023–2026)** — `[OOS + Live]`

### Step 8: Chart & Model Artifact Export (`src/plotting.py`, `src/export.py`)
- **Unified Chart Export (`src/plotting.py`):**
  - Plotting functions return `(fig, axes)` without prematurely calling `plt.show()`.
  - A single `save_figure(fig, filename, output_dir='outputs/figures', formats=('svg', 'png'))` helper explicitly sets opaque white figure/axes backgrounds, calls `fig.savefig(..., bbox_inches='tight', facecolor='white')` **before** optional display (`plt.show()`), and closes the figure cleanly.
  - Zero `google.colab.files` imports and zero `matplotlib.use('Agg')` global side effects inside notebooks.
- **Standardized Model Export (`src/export.py`):**
  - Save directly to `outputs/models/`:
    - `model_lstm_hybrid.keras` (modern Keras format only; drop `.h5` and `.weights.h5`)
    - `model_garch_latest.pkl` (latest converged GARCH fitted model from expanding window)
    - `scaler_X.pkl`
    - `scaler_Y.pkl`

---

## 5. Legacy Code Cleanup Checklist

Items from `IS_Step_1to7 clear output.ipynb` to remove or replace during refactoring:
- [x] Remove unused `vectorbt` installation and duplicate `!pip install arch -q` cell.
- [x] Remove all `from google.colab import files` and `files.download(...)` calls.
- [x] Consolidate all **5** duplicate SVG export cells (`bb583653`, `4078bca7`, `36640634`, `6a819757`, `519beecb`) into `src/plotting.py`.
- [x] Remove duplicate/broken Step 7 summary cells (`XJl4Y_XQ7snI` with arbitrary `< 50000` cutoff and `uMd0nAYKv1ls` with dead code after `return` and undefined `generate_summary_table`).
- [x] Remove legacy `.h5` and `.weights.h5` export cells in Step 8; keep `.keras` + `.pkl` only.
- [x] Remove global `warnings.filterwarnings('ignore')`.

---

## 6. Verification & Acceptance Criteria

Before completing the refactor, all checks below must pass:
1. **Unit Tests (`pytest`):**
   - `test_data_alignment.py`: Verifies US holidays vs EU holidays do not create multi-day S&P 500 returns.
   - `test_garch_expanding.py`: Verifies quarterly refits strictly exclude data `>= t_Q`, outputs finite positive 5-day forecasts, and falls back to previous parameters with a warning log when convergence fails or raises an exception.
   - `test_sequences_embargo.py`: Verifies zero date overlap across the 5-day embargo boundaries, exact alignment `X[t-20..t] -> Target_Vol_5d[t]`, and zero dropped start days in Val/Test/Live.
   - `test_backtest_weights.py`: Verifies negative/zero LSTM predictions produce valid weights in `[0.0, 1.0]`, exit fee (0.107%) and T+3 queue mechanics balance exact THB conservation, and `w[t]` governs `r[t+1]`.
   - `test_metrics_twr.py`: Verifies synthetic DCA portfolios with constant 0% market return yield 0.00% TWR return, 0.00% Max Drawdown, and exact non-double-counted invested capital.
2. **End-to-End Execution:**
   - Full pipeline executes cleanly from scratch on a local machine (no Colab dependencies), generates all metrics tables, exports figures to `outputs/figures/`, and exports model artifacts to `outputs/models/`.

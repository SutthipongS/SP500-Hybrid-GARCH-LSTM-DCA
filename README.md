# Hybrid GARCH-LSTM Volatility Targeting Investment Strategy

A modular, leakage-free quantitative finance and deep learning pipeline that dynamically scales S&P 500 equity exposure to maintain a **15% annualized volatility target**, evaluated under realistic Dollar-Cost Averaging (DCA) fund constraints (E-Class **0.107%** switch-out fee, **1.5%** Money Market Fund yield, and **`T+3`** settlement queue).

![Overall Portfolio Performance](outputs/figures/overall_presentation.png)

---

## Key Highlights & Engineering Standards

- **Zero Data Leakage:**
  - **Quarterly Expanding-Window GARCH(1,1):** Initially fitted strictly on the training set (`2016-01-05` to `2022-04-19`), then refitted at every calendar quarter boundary across Validation/Test/Live using strictly prior returns (`<= t_Q - 1`) with automatic `convergence_flag` & exception fallback (17 fits/refits, 0 fallbacks triggered).
  - **5-Trading-Day Embargo:** Drops the final 5 rows before every split boundary (`Train -> Val`, `Val -> Test`, `Test -> Live`) so no 5-day forward Realized Volatility target window `[t+1 .. t+5]` overlaps the next split.
  - **Train-Only Scaling & Causal Feature Alignment:** Scalers are fitted strictly on embargoed training data. Per-asset returns are calculated natively before aligning onto the S&P 500 calendar (`Open` for Euro Stoxx 50 at ~03:00 EST; `Close` for S&P 500 & VIX) to avoid multi-day holiday returns and lookahead bias.
- **Fair Ablation Study:** Evaluates **GARCH Only**, **LSTM Only** (3 features), and **Hybrid (GARCH+LSTM)** (4 features) on the exact same **5-day forward Realized Volatility** target, identical validation data (`EarlyStopping(restore_best_weights=True)`), and lookback-prepended Test (`2023–2025`), Live (`2026`), and Combined OOS (`2023–2026`) windows.
- **Institutional DCA Evaluation:** Computes cashflow-adjusted **Time-Weighted Return (TWR)** metrics (TWR Return, CAGR, Annualized Sharpe Ratio, Reset-Peak Max Drawdown) alongside complementary **DCA Cashflow Summaries** (zero Day-1 double subtraction), with explicit `[In-Sample]` vs. `[Out-of-Sample]` labels.
- **Verified by Offline Unit Tests:** 19 `pytest` unit tests across 5 modules mathematically verify calendar alignment, zero GARCH lookahead, fallback logic, 5-day embargo, sequence indexing, `[0.0, 1.0]` weight clipping, `t -> t+1` execution causality, `T+3` fee conservation, and TWR cashflow stripping.

---

## Empirical Results (`2016-01-05` to `2026-06-29`, 2,635 Trading Days)

### 1. Volatility Forecasting Ablation Study (5-Day Forward Realized Volatility)

| Evaluation Window | Model | RMSE | MAE |
| :--- | :--- | :---: | :---: |
| **Test (2023–2025)** | GARCH Only | **0.004712** | 0.003042 |
| | LSTM Only | 0.005718 | 0.004284 |
| | Hybrid (GARCH+LSTM) | 0.005002 | **0.002959** |
| **Live (2026)** | GARCH Only | **0.003383** | 0.002804 |
| | LSTM Only | 0.004004 | 0.003338 |
| | Hybrid (GARCH+LSTM) | 0.003718 | **0.002657** |
| **Combined OOS (2023–2026)** | GARCH Only | **0.004545** | 0.003005 |
| | LSTM Only | 0.005521 | 0.004167 |
| | Hybrid (GARCH+LSTM) | 0.004835 | **0.002905** |

---

### 2. Strategy Backtest Performance (TWR Metrics & DCA Cashflow Summary)

#### Overall History (2016–2026) `[Full Sample: In-Sample + OOS]`
| Strategy | TWR Return (%) | TWR CAGR (%) | Ann. Vol (%) | Sharpe Ratio | Max DD (%) | New Capital (THB) | Ending Value (THB) | Net Profit (THB) | Profit / Capital (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive DCA | 289.04 | 13.99 | 17.92 | 0.71 | -33.92 | 1,250,000.00 | 2,692,804.47 | 1,442,804.47 | 115.42 |
| GARCH Only | 228.49 | 12.15 | 12.59 | **0.82** | **-18.36** | 1,250,000.00 | 2,417,288.13 | 1,167,288.13 | 93.38 |
| LSTM Only | 240.86 | 12.55 | 15.47 | 0.71 | -29.54 | 1,250,000.00 | 2,483,405.94 | 1,233,405.94 | 98.67 |
| Hybrid (GARCH+LSTM) | 246.40 | 12.72 | 14.00 | 0.78 | -23.21 | 1,250,000.00 | 2,473,396.85 | 1,223,396.85 | 97.87 |

#### Stress Test — COVID-19 Crash (2020) `[In-Sample Stress Test]`
| Strategy | TWR Return (%) | TWR CAGR (%) | Ann. Vol (%) | Sharpe Ratio | Max DD (%) | Start Value (THB) | New Capital (THB) | Ending Value (THB) | Net Profit (THB) | Profit / Capital (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive DCA | 15.29 | 15.29 | 34.49 | 0.53 | -33.92 | 620,491.82 | 110,000.00 | 846,681.58 | 116,189.77 | 15.91 |
| GARCH Only | 16.40 | 16.40 | 15.51 | **0.93** | **-13.17** | 588,905.81 | 110,000.00 | 810,908.32 | 112,002.51 | 16.03 |
| LSTM Only | 15.30 | 15.30 | 29.63 | 0.56 | -29.54 | 602,847.98 | 110,000.00 | 823,982.79 | 111,134.81 | 15.59 |
| Hybrid (GARCH+LSTM) | **16.42** | **16.42** | 17.89 | 0.83 | -15.98 | 606,926.29 | 110,000.00 | 834,071.98 | **117,145.69** | **16.34** |

![COVID-19 2020 Stress Test](outputs/figures/covid_2020_stress_test.png)

#### Stress Test — Inflation & Rate Hike Bear Market (2022) `[In-Sample Stress Test]`
| Strategy | TWR Return (%) | TWR CAGR (%) | Ann. Vol (%) | Sharpe Ratio | Max DD (%) | Start Value (THB) | New Capital (THB) | Ending Value (THB) | Net Profit (THB) | Profit / Capital (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive DCA | -19.95 | -20.10 | 24.21 | -0.89 | -25.43 | 1,228,649.55 | 110,000.00 | 1,086,756.83 | -251,892.73 | -18.82 |
| GARCH Only | **-15.27** | **-15.38** | 16.62 | -1.04 | **-18.36** | 1,133,128.81 | 110,000.00 | 1,065,568.15 | **-177,560.67** | **-14.28** |
| LSTM Only | -17.15 | -17.28 | 21.04 | -0.89 | -22.19 | 1,166,188.13 | 110,000.00 | 1,070,508.10 | -205,680.03 | -16.12 |
| Hybrid (GARCH+LSTM) | -20.05 | -20.19 | 19.56 | -1.16 | -23.21 | 1,200,788.33 | 110,000.00 | 1,063,124.48 | -247,663.85 | -18.89 |

#### Out-of-Sample Test (2023–2025) `[Out-of-Sample]`
| Strategy | TWR Return (%) | TWR CAGR (%) | Ann. Vol (%) | Sharpe Ratio | Max DD (%) | Start Value (THB) | New Capital (THB) | Ending Value (THB) | Net Profit (THB) | Profit / Capital (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive DCA | 79.01 | 21.58 | 15.07 | 1.24 | -18.90 | 1,092,409.20 | 350,000.00 | 2,418,863.09 | 976,453.89 | 67.70 |
| GARCH Only | 65.50 | 18.42 | 12.46 | **1.26** | **-14.13** | 1,072,071.99 | 350,000.00 | 2,216,729.53 | 794,657.54 | 55.88 |
| LSTM Only | 67.18 | 18.82 | 13.00 | 1.24 | -16.44 | 1,076,793.74 | 350,000.00 | 2,248,067.99 | 821,274.25 | 57.56 |
| Hybrid (GARCH+LSTM) | 66.39 | 18.63 | 13.53 | 1.18 | -17.95 | 1,068,948.29 | 350,000.00 | 2,217,526.19 | 798,577.90 | 56.28 |

#### Live Out-of-Sample Test (2026) `[Live OOS]`
| Strategy | TWR Return (%) | TWR CAGR (%) | Ann. Vol (%) | Sharpe Ratio | Max DD (%) | Start Value (THB) | New Capital (THB) | Ending Value (THB) | Net Profit (THB) | Profit / Capital (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive DCA | 8.49 | 18.49 | 14.28 | **1.12** | -9.10 | 2,433,446.13 | 50,000.00 | 2,692,804.47 | 209,358.34 | 8.43 |
| GARCH Only | 6.01 | 12.92 | 13.19 | 0.84 | -9.09 | 2,230,929.59 | 50,000.00 | 2,417,288.13 | 136,358.54 | 5.98 |
| LSTM Only | 7.48 | 16.20 | 12.40 | 1.11 | **-7.92** | 2,261,790.97 | 50,000.00 | 2,483,405.94 | 171,614.97 | 7.42 |
| Hybrid (GARCH+LSTM) | 8.46 | 18.43 | 14.28 | **1.12** | -9.10 | 2,231,727.76 | 50,000.00 | 2,473,396.85 | 191,669.09 | 8.40 |

#### Combined Out-of-Sample (2023–2026) `[OOS + Live]`
| Strategy | TWR Return (%) | TWR CAGR (%) | Ann. Vol (%) | Sharpe Ratio | Max DD (%) | Start Value (THB) | New Capital (THB) | Ending Value (THB) | Net Profit (THB) | Profit / Capital (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive DCA | 94.56 | 21.18 | 14.95 | **1.23** | -18.90 | 1,092,409.20 | 410,000.00 | 2,692,804.47 | 1,190,395.26 | 79.23 |
| GARCH Only | 75.78 | 17.68 | 12.55 | 1.20 | **-14.13** | 1,072,071.99 | 410,000.00 | 2,417,288.13 | 935,216.13 | 63.10 |
| LSTM Only | 79.98 | 18.49 | 12.91 | 1.22 | -16.44 | 1,076,793.74 | 410,000.00 | 2,483,405.94 | 996,612.20 | 67.03 |
| Hybrid (GARCH+LSTM) | 80.81 | 18.65 | 13.62 | 1.18 | -17.95 | 1,068,948.29 | 410,000.00 | 2,473,396.85 | 994,448.55 | 67.24 |

![Out-of-Sample 2023-2026 Performance](outputs/figures/oos_2023_2026_presentation.png)

---

## Key Findings & Quant Takeaways

1. **Ablation Proof — Why GARCH Features Are Essential for LSTM:**
   Without GARCH conditional volatility as an input feature, **`LSTM Only` collapses toward a nearly static average volatility forecast**, causing its equity allocation to stay trapped inside a narrow band (**`0.828–0.898`**) and producing the worst RMSE and MAE across every out-of-sample window. Injecting expanding-window `GARCH_Vol_5d` unlocks full dynamic de-risking (`0.123–1.000`).
2. **Precision vs. Tail-Protection Trade-off (Hybrid vs. GARCH Only):**
   - **Hybrid (GARCH+LSTM)** achieves the **lowest MAE across all three OOS windows** (`0.002959` Test, `0.002657` Live, `0.002905` Combined), tracks the 15% volatility target closely (`14.00%` full-sample realized volatility), outperforms GARCH Only on long-term CAGR (`12.72%` vs. `12.15%`), and captures full bull-market upside in Live 2026 (`8.46%` TWR Return, `1.12` Sharpe vs. GARCH's `6.01%`, `0.84` Sharpe).
   - **GARCH Only** achieves lower **RMSE** and deeper **Max Drawdown protection** (`-18.36%` overall, `-14.13%` OOS, `-13.17%` in COVID-2020) because its parametric variance persistence reacts more conservatively to extreme tail shocks, albeit with heavier drag during normal/recovering markets.
3. **Regime-Dependent Value of Volatility Targeting:**
   During systemic volatility spikes (`2020` COVID-19, where S&P 500 annualized volatility hit `34.49%`), volatility targeting cuts drawdown by more than half (`-33.92%` -> `-15.98%` Hybrid / `-13.17%` GARCH) while lifting Sharpe from `0.53` to `0.83–0.93`. Conversely, in low-volatility bull markets (`2023–2026`, S&P 500 realized volatility `14.95%` ≈ target), Naive DCA leads raw returns while volatility targeting trades a modest upside drag (plus `0.107%` exit fee and `T+3` settlement friction) for tighter downside control.

---

## Project Structure

```text
IS_Refactor/
├── .gitignore                                # Standard Python/Jupyter ignore rules
├── SPEC.md                                   # Approved technical & statistical specification
├── PLAN.md                                   # Implementation & unit test plan
├── README.md                                 # Portfolio overview, results, and usage guide
├── requirements.txt                          # Local Python dependencies
├── src/
│   ├── __init__.py
│   ├── config.py                             # ProjectConfig dataclass & seed locking
│   ├── data.py                               # Market data download & S&P 500 calendar alignment
│   ├── eda.py                                # Skewness, Excess Kurtosis, ADF, ARCH-LM, Correlation
│   ├── garch.py                              # Quarterly expanding GARCH(1,1) + fallback + 5d forecast
│   ├── lstm.py                               # 5d forward RV target, embargo, sequences & LSTM ablation
│   ├── backtest.py                           # Safe [0, 1] weights & 3-bucket DCA engine (T+3, MMF, fee)
│   ├── metrics.py                            # TWR NAV, Sharpe, Reset-Peak MDD & DCA cashflow tables
│   ├── plotting.py                           # Pure chart builders & white-background SVG/PNG export
│   └── export.py                             # Local production artifact export (.keras + .pkl)
├── notebooks/
│   └── volatility_targeting_pipeline.ipynb   # End-to-end narrative notebook orchestrating src/
├── tests/                                    # Offline pytest unit test suite (19 tests across 5 modules)
├── outputs/
│   ├── figures/                              # Exported .svg and .png visualizations (20 files)
│   └── models/                               # Exported model_lstm_hybrid.keras, model_garch_latest.pkl, scalers
└── IS_Step_1to7 clear output.ipynb           # Original capstone notebook (preserved as reference)
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests (Offline Verification)
```bash
pytest -v
```

### 3. Run the Full Pipeline
Open and run all cells in `notebooks/volatility_targeting_pipeline.ipynb` to download fresh market data via `yfinance`, execute Steps 1–8, view all statistical/ablation/backtest tables, export charts to `outputs/figures/`, and save production models to `outputs/models/`.

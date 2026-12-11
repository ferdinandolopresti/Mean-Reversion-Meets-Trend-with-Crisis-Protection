# Replication package

Paper: "Mean Reversion Meets Trend: A Two-Strategy Portfolio with Crisis Protection",
Ferdinando Lo Presti, International University of Monaco, December 2026.

The package holds every input file used, the full code (Python only) and every output. The paper itself is distributed separately.
Running the code on the included data reproduces every number, table and figure of the paper exactly.

## Contents
| Folder | What it holds |
| --- | --- |
| `code/replicate.py` | The complete code: data loading, both strategies, portfolio, factor regressions, robustness tests, rejected sleeves, ETF-vs-futures study, figures |
| `data/` | All inputs (see below) |
| `output/` | Every table, number and figure, as produced for the paper |

## Requirements
Python 3.9 or later:

    pip install numpy pandas scipy statsmodels matplotlib openpyxl

(`yfinance` is needed only to download fresh prices instead of using the included snapshot.)

## Run (about 15 seconds)
From this folder:

    python code/replicate.py

or with the Run button of your editor. By default the script reads `data`, uses the price snapshot in
`data/prices` and writes to `output`; each can be changed with `--inputs`, `--prices` and `--out`.
Without the price snapshot (`--prices ""`), the script downloads prices again from Yahoo Finance; Yahoo revises
adjusted prices over time, so a fresh download can move results in the second decimal.

Tested with Python 3.13 and pandas 3.0 and 3.1: no warnings, identical results
(differences below 1e-13, from floating-point arithmetic, in a few unreported decimals).

## Data
| File | Source |
| --- | --- |
| `data/prices/*.csv` | Yahoo Finance daily open, high, low, close, adjusted close and volume, downloaded 10 December 2026 (sample end 9 December 2026): QQQ, SPY, EZU, EWJ, IEF, TLT, GLD, DBC, UUP, FXE, FXY, nine SPDR sector ETFs, Nasdaq-100 (IDX_NDX) and VIX (IDX_VIX) |
| `data/DTB3.csv` | FRED, 3-month Treasury bill, secondary market |
| `data/F-F_*.zip` | Kenneth R. French Data Library: five factors (2x3), three factors, momentum, short-term reversal, daily |
| `data/Time_Series_Momentum_Factors_Monthly.xlsx` | AQR data library, Time Series Momentum factors, monthly |
| `data/fomc_dates.txt` | Scheduled FOMC announcement dates, February 1994 to December 2026, compiled from Federal Reserve calendars (eco3min.fr) |

Third-party data remain subject to their providers' terms of use. Before posting this package publicly,
check those terms; if in doubt, remove the third-party files and point readers to the sources above.

## Outputs and paper sections
| File | Paper section |
| --- | --- |
| table1_performance.csv, table1b_correlations.csv | Table 1, Section 5 |
| key_numbers.json | numbers quoted in the text (risk-matched, bootstrap, deflated Sharpe, episodes, etc.) |
| calendar_year_total_returns.csv | Sections 5 and 7.2 |
| qqq_drawdown_episodes.csv, quintiles_monthly_pct.csv | Section 5.2, Figure 2 |
| table2_factor_models.csv | Table 2, Section 6 |
| robust_ibs_grid.csv, robust_ibs_costs.csv, robust_tsmom_grid.csv, robust_subperiods.csv | Sections 7.1-7.2, Figure 3 |
| bootstrap_core_sharpe.npy, ibs_trades_mar2020.csv, tail_risk.csv, gold_weight_sensitivity.csv | Sections 7.3-7.5 |
| rejected_sleeves.csv, rejected_beta_check.csv, pre_fomc_events.csv | Section 8 |
| implementation_etf_vs_futures.csv, futures_granularity.csv, futures_notionals_approx.csv | Section 9 |
| monthly_returns.csv | monthly excess returns of IBS, TSMOM, gold, core and final portfolio, and the T-bill |
| fig1_performance.png, fig2_crisis.png, fig3_robustness.png | Figures 1-3 |

## Conventions
- Returns are monthly excess returns over the 3-month T-bill unless labelled total.
- Sharpe ratios use excess returns; maximum drawdown, CAGR and Calmar use the total-return wealth path.
- Alphas: OLS with Newey-West standard errors (3 monthly lags, 5 daily lags).
- Expense ratios (QQQ 0.18%, SPY 0.0945%, EZU 0.50%, EWJ 0.49%, IEF/TLT 0.15%, GLD 0.40%, DBC 0.85%, UUP 0.77%,
  FXE/FXY 0.40%) checked December 2026. Futures notionals use CME and Eurex contract sizes and market levels of early
  December 2026; they move with prices.
- All results are backtests, not live trading.

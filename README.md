# Demand Forecasting & Anomaly Detection

An end-to-end retail demand forecasting project using the Kaggle Store Item Demand Forecasting Challenge dataset. It validates daily sales for 10 stores and 50 items, explores weekly and yearly patterns, compares statistical and machine-learning forecasts with rolling-origin evaluation, detects unusual sales, and presents results in a Streamlit dashboard.

## Pipeline

```text
Kaggle train.csv → validation and EDA → forecasting features and models
                                      → rolling-origin leaderboard
                                      → STL anomaly detection → Streamlit app
```

## Dataset

Download `train.csv` from the [Kaggle competition data page](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data) and place it at `data/train.csv`. The dataset is intentionally excluded from Git. It should contain 913,000 daily observations across 500 store/item series, from 2013-01-01 through 2017-12-31.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run commands from the repository root. The EDA file uses VS Code `# %%` cells and saves figures under `reports/`.

## Run

```powershell
python notebooks/01_eda.py
python -m src.backtest
streamlit run app.py --server.address 127.0.0.1
```

The full backtest uses three 90-day rolling-origin folds and a seeded sample of 12 series. SARIMA fits separately for each series and fold, so the run takes time. Prophet is implemented as an optional model but excluded from the default run because its CmdStan process fails on this Windows environment (`WinError 623`). Add it to `MODELS` only after confirming CmdStan works locally.

## Methods

- Baselines: naive and seasonal naive (weekly period 7).
- Statistical models: Holt, damped Holt-Winters, and SARIMA. Prophet is available as an optional model; it is not included in the reported backtest because its CmdStan executable failed on this machine.
- Global LightGBM: lag and rolling features are shifted by the forecast horizon so each target only uses information available at its forecast origin.
- Evaluation: MAE, RMSE, sMAPE, and MASE. MASE below 1 indicates improvement over the seasonal-naive scale.
- Anomalies: robust STL residual scores using median absolute deviation. Validate with injected spikes before reporting recall.

## Findings

The complete dataset passed validation: 913,000 rows, 500 store/item series, and 1,826 daily observations per series from 2013-01-01 through 2017-12-31. Across all series, Sunday had the highest mean daily sales (62.14) and Monday the lowest (41.43); July peaked by month (67.00). Mean aggregate daily sales increased from 17,018.9 in the first 90 days to 27,315.7 in the final 90 days. For store 1/item 1, weekly seasonal strength was 0.426.

The raw store 1/item 1 series gave mixed stationarity evidence (ADF p=0.0226, KPSS p=0.0100). Both first differencing and seasonal differencing at lag 7 produced ADF p<0.001 and KPSS p>=0.10, so one differencing operation is sufficient by these tests. ACF/PACF shows weekly structure; among the four tested candidates, SARIMA(1,0,1)(0,1,1,7) had the lowest AIC (10,744.3), compared with 10,746.2, 10,745.4, and 10,746.0 for the other candidates. The selected orders are fixed across series.

Rolling-origin evaluation used three 90-day folds and 12 seeded series. Means across the 36 series/fold evaluations:

| Model | MAE | RMSE | sMAPE | MASE |
|---|---:|---:|---:|---:|
| LightGBM | 6.101 | 7.660 | 12.008 | 0.790 |
| SARIMA | 9.195 | 11.258 | 17.413 | 1.158 |
| Holt-Winters | 9.357 | 11.440 | 17.649 | 1.182 |
| Holt | 11.028 | 13.464 | 20.292 | 1.379 |
| Seasonal naive | 11.177 | 13.905 | 20.713 | 1.403 |
| Naive | 12.830 | 15.604 | 25.358 | 1.639 |

LightGBM had the lowest mean MAE, 45.4% below seasonal naive, and its MASE was below 1. SARIMA and Holt-Winters beat seasonal naive on this sample but remained above MASE 1, so they did not beat its in-sample scaling baseline. The raw per-series and fold results are in `reports/backtest_raw.csv`; the aggregate table is `reports/leaderboard.csv`.

The STL detector flagged 56,473 observations across all 500 series (every series had at least one flag). On the seeded injection experiment it recovered all 15 added spikes, but also flagged 125 other dates. This is high recall with substantial false positives, so the flags require review and the detector should not be treated as a production alert without tuning.

EDA figures are saved in `reports/eda_overview.png`, `reports/stl_weekly.png`, `reports/stl_yearly.png`, and `reports/acf_pacf.png`.

## Limitations

Holt-Winters and the selected SARIMA model represent weekly seasonality. SARIMA orders are fixed across series. The dataset has no price or promotion features. Backtest metrics reflect the sampled series and selected cutoffs.

## Data terms

Dataset access and use are governed by Kaggle's competition terms. This repository does not redistribute `train.csv`.

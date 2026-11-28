# %% Load and validate
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from src.data import get_series, load

df = load()
print(df.shape, df.date.min(), df.date.max(), df.store.nunique(), df.item.nunique())

# %% Overall patterns
total = df.groupby("date").sales.sum()
fig, ax = plt.subplots(3, 1, figsize=(12, 10))
total.plot(ax=ax[0], title="Total daily sales")
df.groupby(df.date.dt.dayofweek).sales.mean().plot.bar(ax=ax[1], title="Average sales by weekday (0=Mon)")
df.groupby(df.date.dt.month).sales.mean().plot.bar(ax=ax[2], title="Average sales by month")
plt.tight_layout()
plt.savefig("reports/eda_overview.png", dpi=150)
plt.show()

# %% STL decomposition
s = get_series(df, 1, 1)
weekly = STL(s, period=7, robust=True).fit()
fig = weekly.plot()
fig.set_size_inches(12, 8)
fig.savefig("reports/stl_weekly.png", dpi=150)
strength = max(0, 1 - weekly.resid.var() / (weekly.resid + weekly.seasonal).var())
print("Weekly seasonal strength:", round(strength, 3))
yearly = STL(s.resample("W").mean(), period=52, robust=True).fit()
fig = yearly.plot()
fig.set_size_inches(12, 8)
fig.savefig("reports/stl_yearly.png", dpi=150)

# %% Stationarity checks
def check(series, name):
    series = series.dropna()
    print(f"{name:16s} ADF p={adfuller(series)[1]:.4f} | KPSS p={kpss(series, regression='c', nlags='auto')[1]:.4f}")

check(s, "raw")
check(s.diff(), "diff(1)")
check(s.diff(7), "diff(7)")
check(s.diff(7).diff(), "diff(7)+diff(1)")

# %% ACF/PACF
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
plot_acf(s, lags=40, ax=ax[0, 0], title="ACF raw")
plot_pacf(s, lags=40, ax=ax[0, 1], title="PACF raw")
d = s.diff(7).dropna()
plot_acf(d, lags=40, ax=ax[1, 0], title="ACF after seasonal diff(7)")
plot_pacf(d, lags=40, ax=ax[1, 1], title="PACF after seasonal diff(7)")
plt.tight_layout()
plt.savefig("reports/acf_pacf.png", dpi=150)
plt.show()

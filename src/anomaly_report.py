"""Validate injected-spike recovery and summarize anomalies in all series."""
import numpy as np
import pandas as pd

from src.anomaly import detect_anomalies
from src.data import get_series, load

if __name__ == "__main__":
    df = load()
    sample = get_series(df, 1, 1).astype(float)
    rng = np.random.default_rng(42)
    injected_positions = rng.choice(len(sample), 15, replace=False)
    altered = sample.copy()
    altered.iloc[injected_positions] = altered.iloc[injected_positions] * 2.5 + 20
    injected_result = detect_anomalies(altered)
    injected_dates = set(sample.index[injected_positions])
    flagged_dates = set(injected_result.index[injected_result.anomaly])
    true_positives = len(injected_dates & flagged_dates)
    injection_summary = {
        "injected_spikes": len(injected_dates),
        "recovered_spikes": true_positives,
        "recall": true_positives / len(injected_dates),
        "false_flags": len(flagged_dates - injected_dates),
        "total_flagged_after_injection": len(flagged_dates),
    }
    print("Injected-spike validation:", injection_summary, flush=True)

    rows = []
    for index, (store, item) in enumerate(df[["store", "item"]].drop_duplicates().itertuples(index=False, name=None), 1):
        result = detect_anomalies(get_series(df, store, item))
        rows.append({"store": store, "item": item, "n_anomalies": int(result.anomaly.sum())})
        if index % 50 == 0:
            print(f"Processed {index}/500 series", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv("reports/anomaly_counts_by_series.csv", index=False)
    print("Series:", len(summary), "total flagged observations:", int(summary.n_anomalies.sum()),
          "series with at least one flag:", int(summary.n_anomalies.gt(0).sum()), flush=True)
    pd.DataFrame([injection_summary]).to_csv("reports/anomaly_validation.csv", index=False)

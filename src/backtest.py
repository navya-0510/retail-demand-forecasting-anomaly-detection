import numpy as np
import pandas as pd
from src.data import get_series, load
from src.features import lgbm_forecast, make_features
from src.metrics import mae, mase, rmse, smape
from src.models import MODELS

H, N_SERIES = 90, 12

if __name__ == "__main__":
    df = load()
    features = make_features(df, H)
    last = df.date.max()
    cutoffs = [last - pd.Timedelta(days=H * k) for k in (3, 2, 1)]
    rng = np.random.default_rng(42)
    pairs = df[["store", "item"]].drop_duplicates().to_numpy()
    sample = [tuple(map(int, pairs[i])) for i in rng.choice(len(pairs), N_SERIES, replace=False)]
    rows = []
    for cutoff in cutoffs:
        lightgbm_predictions = lgbm_forecast(features, cutoff, H)
        for store, item in sample:
            series = get_series(df, store, item)
            train = series.loc[:cutoff]
            test = series.loc[cutoff + pd.Timedelta(days=1):cutoff + pd.Timedelta(days=H)]
            if len(test) != H or train.index.max() >= test.index.min():
                raise AssertionError("Invalid time split or incomplete test horizon")
            predictions = {name: model(train, H) for name, model in MODELS.items()}
            lgb_series = lightgbm_predictions.loc[(lightgbm_predictions.store == store) &
                (lightgbm_predictions.item == item)].sort_values("date")
            if len(lgb_series) != H:
                raise AssertionError(f"Expected {H} LightGBM predictions; got {len(lgb_series)}")
            predictions["lightgbm"] = lgb_series.pred.to_numpy()
            actual = test.to_numpy(dtype=float)
            for name, prediction in predictions.items():
                rows.append({"model": name, "store": store, "item": item, "cutoff": cutoff,
                    "mae": mae(actual, prediction), "rmse": rmse(actual, prediction),
                    "smape": smape(actual, prediction),
                    "mase": mase(actual, prediction, train.to_numpy(dtype=float))})
        print("Finished cutoff", cutoff.date())
    results = pd.DataFrame(rows)
    results.to_csv("reports/backtest_raw.csv", index=False)
    board = results.groupby("model")[["mae", "rmse", "smape", "mase"]].mean().round(3).sort_values("mase")
    board.to_csv("reports/leaderboard.csv")
    print(board)

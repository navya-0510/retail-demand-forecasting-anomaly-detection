import pandas as pd


def make_features(df, h=90):
    out = df.sort_values(["store", "item", "date"]).copy()
    grouped = out.groupby(["store", "item"], sort=False)["sales"]
    for lag in (h, h + 7, h + 14, 364):
        out[f"lag_{lag}"] = grouped.shift(lag)
    for window in (7, 28, 91):
        out[f"roll_mean_{window}"] = grouped.transform(lambda x: x.shift(h).rolling(window, min_periods=window).mean())
    out["roll_std_28"] = grouped.transform(lambda x: x.shift(h).rolling(28, min_periods=28).std())
    out["dow"] = out.date.dt.dayofweek
    out["month"] = out.date.dt.month
    out["dom"] = out.date.dt.day
    out["doy"] = out.date.dt.dayofyear
    return out


def lgbm_forecast(feat, cutoff, h=90):
    import lightgbm as lgb
    cutoff = pd.Timestamp(cutoff)
    columns = [c for c in feat.columns if c not in ("date", "sales")]
    train = feat.loc[feat.date <= cutoff].dropna(subset=columns + ["sales"])
    test = feat.loc[(feat.date > cutoff) & (feat.date <= cutoff + pd.Timedelta(days=h))].dropna(subset=columns).copy()
    if train.empty or test.empty:
        raise ValueError("Not enough history to build LightGBM training or forecast rows")
    model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1)
    model.fit(train[columns], train.sales)
    test["pred"] = model.predict(test[columns]).clip(min=0)
    return test[["date", "store", "item", "pred"]]

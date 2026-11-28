from pathlib import Path
import pandas as pd


def load(path="data/train.csv"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Download train.csv from Kaggle's Store Item Demand Forecasting Challenge and place it in data/.")
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "store", "item", "sales"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df[list(required)].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns")
    if df.duplicated(["date", "store", "item"]).any():
        raise ValueError("Duplicate date/store/item rows found")
    n_days = df.date.nunique()
    if not df.groupby(["store", "item"]).date.nunique().eq(n_days).all():
        raise ValueError("Some store/item series have missing dates")
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def get_series(df, store, item):
    s = df.loc[(df.store == store) & (df.item == item)].set_index("date")["sales"]
    if s.empty:
        raise ValueError(f"No observations for store={store}, item={item}")
    return s.asfreq("D")

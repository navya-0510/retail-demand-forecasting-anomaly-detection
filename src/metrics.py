import numpy as np


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def smape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(100 * np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p) + 1e-9)))


def mase(y, p, train, m=7):
    train = np.asarray(train, dtype=float)
    if len(train) <= m:
        return float("nan")
    scale = np.mean(np.abs(train[m:] - train[:-m]))
    return float("nan") if scale == 0 else float(mae(y, p) / scale)

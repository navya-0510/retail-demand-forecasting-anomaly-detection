import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL


def detect_anomalies(s, period=7, z=3.5):
    result = STL(s, period=period, robust=True).fit()
    residual = result.resid
    center = float(np.median(residual))
    mad = float(np.median(np.abs(residual - center)))
    if mad <= np.finfo(float).eps:
        robust_z = pd.Series(np.zeros(len(residual)), index=residual.index)
        robust_z.loc[residual != center] = np.inf
    else:
        robust_z = 0.6745 * (residual - center) / mad
    return pd.DataFrame({"sales": s, "trend": result.trend, "seasonal": result.seasonal,
        "resid": residual, "z": robust_z, "anomaly": robust_z.abs() > z})

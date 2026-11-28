import logging
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

ORDER, SEASONAL = (1, 0, 1), (0, 1, 1, 7)


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), 0, None)


def naive(train, h):
    return _clip(np.repeat(train.iloc[-1], h))


def seasonal_naive(train, h, m=7):
    return _clip(np.tile(train.iloc[-m:].values, int(np.ceil(h / m)))[:h])


def holt(train, h):
    model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal=None, initialization_method="estimated").fit()
    return _clip(model.forecast(h))


def holt_winters(train, h):
    model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
    return _clip(model.forecast(h))


def sarima_fit(train):
    return SARIMAX(train, order=ORDER, seasonal_order=SEASONAL, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


def sarima(train, h):
    return _clip(sarima_fit(train).forecast(h))


def prophet(train, h):
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    history = pd.DataFrame({"ds": train.index, "y": train.values})
    model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    model.add_country_holidays(country_name="US")
    model.fit(history)
    future = model.make_future_dataframe(periods=h)
    return _clip(model.predict(future)["yhat"].to_numpy()[-h:])


# Prophet remains available as an optional model, but its CmdStan executable
# fails on some Windows installations, so it is excluded from the default run.
MODELS = {"naive": naive, "seasonal_naive": seasonal_naive, "holt": holt,
          "holt_winters": holt_winters, "sarima": sarima}

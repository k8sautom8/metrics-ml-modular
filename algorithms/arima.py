"""
ARIMA Algorithm - Core Implementation Only

Contains ONLY ARIMA-specific algorithm logic.
No training/prediction/backtest orchestration - that's in training/ modules.
"""

from typing import Any
import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False


def create_arima_model(ts: pd.Series, order: tuple = (2, 1, 0), **kwargs) -> ARIMA:
    """
    Create ARIMA model instance - SINGLE IMPLEMENTATION.
    Extracted from working code: order=(2,1,0) - proven stable for time series.
    """
    if not ARIMA_AVAILABLE:
        raise ImportError("ARIMA not available")
    
    # Set frequency if not set (from working code)
    if ts.index.freq is None:
        ts.index.freq = pd.infer_freq(ts.index)
    
    return ARIMA(ts, order=order, **kwargs)


def fit_arima(model: ARIMA) -> Any:
    """Fit ARIMA model - SINGLE IMPLEMENTATION."""
    return model.fit()


def forecast_arima(model: Any, steps: int, last_timestamp: pd.Timestamp, freq: str = 'min') -> pd.Series:
    """
    Generate ARIMA forecast - SINGLE IMPLEMENTATION.
    Extracted from working code.
    
    Note: ARIMA forecasts future steps only. To include current time, the caller should
    prepend the last fitted value (which represents the current time prediction).
    """
    forecast = model.forecast(steps=steps)
    # Create index starting from last_timestamp + 1 minute (ARIMA forecasts future only)
    forecast.index = pd.date_range(start=last_timestamp + pd.Timedelta(minutes=1), periods=steps, freq=freq)
    return forecast


def get_forecast_arima(model: Any, steps: int) -> Any:
    """Get ARIMA forecast with confidence intervals - SINGLE IMPLEMENTATION."""
    return model.get_forecast(steps=steps)


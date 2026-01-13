"""
Prophet Algorithm - Core Implementation Only

Contains ONLY Prophet-specific algorithm logic.
Extracted from working --training --parallel code.
No training/prediction/backtest orchestration - that's in training/ modules.
"""

import pandas as pd
from typing import Any
import sys
import io
import os

# Suppress plotly warnings from Prophet in worker processes
# Prophet prints "Importing plotly failed" when plotly is not available
# We suppress stdout/stderr during import to prevent repeated messages in parallel workers
_original_stdout = sys.stdout
_original_stderr = sys.stderr
try:
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    from prophet import Prophet
    sys.stdout = _original_stdout
    sys.stderr = _original_stderr
    PROPHET_AVAILABLE = True
except ImportError:
    sys.stdout = _original_stdout
    sys.stderr = _original_stderr
    PROPHET_AVAILABLE = False
except Exception:
    sys.stdout = _original_stdout
    sys.stderr = _original_stderr
    from prophet import Prophet
    PROPHET_AVAILABLE = True


def create_prophet_model(
    daily_seasonality: bool = True,
    weekly_seasonality: bool = True,
    changepoint_prior_scale: float = 0.05,
    mcmc_samples: int = 0,
    **kwargs
) -> Prophet:
    """Create Prophet model instance - SINGLE IMPLEMENTATION."""
    if not PROPHET_AVAILABLE:
        raise ImportError("Prophet not available")
    return Prophet(
        daily_seasonality=daily_seasonality,
        weekly_seasonality=weekly_seasonality,
        changepoint_prior_scale=changepoint_prior_scale,
        mcmc_samples=mcmc_samples,
        **kwargs
    )


def add_regressor_to_prophet(model: Prophet, regressor_name: str) -> None:
    """Add regressor to Prophet model - SINGLE IMPLEMENTATION."""
    model.add_regressor(regressor_name)


def add_monthly_seasonality_to_prophet(model: Prophet) -> None:
    """Add monthly seasonality to Prophet model - SINGLE IMPLEMENTATION."""
    model.add_seasonality(name='monthly', period=30.44, fourier_order=5)


def has_sufficient_data_for_monthly_seasonality(data: pd.DataFrame, min_days: int = 30) -> bool:
    """
    Check if data has sufficient time span for monthly seasonality.
    
    Prophet-specific utility to determine if monthly seasonality should be enabled.
    
    Args:
        data: DataFrame with 'ds' column (Prophet format) or Series/DataFrame with datetime index
        min_days: Minimum number of days required (default: 30)
    
    Returns:
        bool: True if data spans >= min_days, False otherwise
    """
    if data is None or len(data) == 0:
        return False
    
    if 'ds' in data.columns:
        time_span = (data['ds'].max() - data['ds'].min()).days
    elif hasattr(data, 'index') and pd.api.types.is_datetime64_any_dtype(data.index):
        time_span = (data.index.max() - data.index.min()).days
    else:
        return False
    
    return time_span >= min_days


def fit_prophet(model: Prophet, data: pd.DataFrame) -> None:
    """Fit Prophet model - SINGLE IMPLEMENTATION."""
    model.fit(data)


def predict_prophet(model: Prophet, future_df: pd.DataFrame) -> pd.DataFrame:
    """Generate Prophet predictions - SINGLE IMPLEMENTATION."""
    return model.predict(future_df)


def make_future_dataframe_prophet(model: Prophet, periods: int, freq: str = 'min') -> pd.DataFrame:
    """Create future dataframe for Prophet - SINGLE IMPLEMENTATION."""
    return model.make_future_dataframe(periods=periods, freq=freq)


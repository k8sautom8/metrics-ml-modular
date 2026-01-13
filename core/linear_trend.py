"""
Linear Trend Calculator - Shared Implementation

Calculates linear trend ETA (time to threshold) for crisis prediction.
Used by both Disk and I/O Network processors.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


def calculate_linear_eta(
    train: pd.Series,
    current: float,
    threshold: float,
    unit_type: str = "ratio",
    days_window: int = 7
) -> float:
    """
    Calculate linear trend ETA (days to threshold).
    
    Args:
        train: Training time series data
        current: Current value
        threshold: Threshold value to predict
        unit_type: 'ratio' or 'bytes/sec' (affects calculation)
        days_window: Number of days to use for trend calculation (default: 7)
    
    Returns:
        float: Days to threshold (9999.0 if not approaching threshold)
    """
    if len(train) < days_window * 24:
        return 9999.0
    
    # Calculate trend from last N days
    train_window = train.loc[train.index >= (train.index[-1] - pd.Timedelta(days=days_window))]
    if len(train_window) < 2:
        return 9999.0
    
    # Calculate daily trend
    trend_7d = train_window.diff().mean() * 1440  # Convert to daily if data is per-minute
    
    if trend_7d <= 0:
        return 9999.0  # Not approaching threshold
    
    # Calculate days to threshold
    remaining = threshold - current
    divisor = trend_7d / 100 if unit_type == "ratio" else trend_7d
    
    if divisor <= 0:
        return 9999.0
    
    linear_eta_calc = remaining / divisor
    linear_eta = max(0.0, linear_eta_calc)
    
    return linear_eta


def calculate_hybrid_eta(linear_eta: float, prophet_eta: float) -> float:
    """
    Calculate hybrid ETA (min of linear and prophet, with fallback logic).
    
    Args:
        linear_eta: Linear trend ETA (9999.0 if invalid)
        prophet_eta: Prophet forecast ETA (9999.0 if invalid)
    
    Returns:
        float: Hybrid ETA
    """
    if linear_eta < 9999.0 and prophet_eta < 9999.0:
        return max(0.0, min(linear_eta, prophet_eta))
    elif linear_eta < 9999.0:
        return linear_eta
    elif prophet_eta < 9999.0:
        return prophet_eta
    else:
        return 9999.0


def calculate_severity(eta: float) -> str:
    """
    Calculate crisis severity from ETA.
    
    Args:
        eta: Days to threshold
    
    Returns:
        str: CRITICAL, WARNING, SOON, or OK
    """
    if eta < 3:
        return "CRITICAL"
    elif eta < 7:
        return "WARNING"
    elif eta < 30:
        return "SOON"
    else:
        return "OK"



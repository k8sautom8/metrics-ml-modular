"""
Feature Engineering Module

Unified feature creation for all models:
- Temporal features (hour, is_weekend, day_of_week, month, day_of_month) - Numerical encoding for Prophet
- Cyclical features (hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, day_of_month_sin, day_of_month_cos) - Sine/Cosine encoding for LightGBM/LSTM
- Lag features (lag_1, lag_3, lag_6, lag_12, lag_day, rolling_mean_3, rolling_mean_6, rolling_mean_12)
- Regressor preparation for Prophet
- Explicit exclusion of categorical labels (instance, cpu, mode, etc.) from LightGBM features

Extracted from working --training --parallel code to eliminate duplication.
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple

# Lazy import for logging to avoid circular dependencies
# Don't call at module level - only when needed inside functions
def _get_log_func():
    """Get log_verbose function if available."""
    try:
        import metrics
        return getattr(metrics, 'log_verbose', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

# Don't initialize at module level to avoid circular imports in parallel execution
# log_verbose will be created on-demand inside functions that need it


def add_temporal_features(df: pd.DataFrame, timestamp_col: str = 'ds') -> pd.DataFrame:
    """
    Add temporal features to dataframe.
    
    Creates: hour, is_weekend, day_of_week, month, day_of_month
    
    Args:
        df: DataFrame with timestamp column
        timestamp_col: Name of timestamp column (default: 'ds' for Prophet format)
    
    Returns:
        DataFrame with temporal features added (in-place modification)
    
    Note:
        Features are only added if they don't already exist in the dataframe.
        This allows safe re-calling of this function.
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in dataframe")
    
    # Ensure timestamp is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    
    # Add temporal features (only if they don't exist)
    if 'hour' not in df.columns:
        df['hour'] = df[timestamp_col].dt.hour
    
    if 'is_weekend' not in df.columns:
        df['is_weekend'] = (df[timestamp_col].dt.dayofweek >= 5).astype(int)
    
    if 'day_of_week' not in df.columns:
        df['day_of_week'] = df[timestamp_col].dt.dayofweek  # 0=Monday, 6=Sunday
    
    if 'month' not in df.columns:
        df['month'] = df[timestamp_col].dt.month  # 1-12
    
    if 'day_of_month' not in df.columns:
        df['day_of_month'] = df[timestamp_col].dt.day  # 1-31
    
    return df


def add_cyclical_features(df: pd.DataFrame, timestamp_col: str = 'ds', log_func: Optional[callable] = None) -> pd.DataFrame:
    """
    Add cyclical (sine/cosine) encoding for temporal features.
    
    Creates: hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, day_of_month_sin, day_of_month_cos
    This is superior to numerical encoding for tree models (LightGBM) and neural networks (LSTM)
    because it correctly captures the cyclical relationship (e.g., 23:00 is close to 00:00, December is close to January).
    
    Args:
        df: DataFrame with timestamp column
        timestamp_col: Name of timestamp column (default: 'ds' for Prophet format)
    
    Returns:
        DataFrame with cyclical features added (in-place modification)
    
    Note:
        - Only adds features if they don't already exist
        - Drops original numerical hour, day_of_week, month, day_of_month columns after creating cyclical versions
        - Keeps is_weekend as-is (binary, not cyclical)
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in dataframe")
    
    # Ensure timestamp is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    
    # Extract temporal features if not already present
    if 'hour' not in df.columns:
        df['hour'] = df[timestamp_col].dt.hour
    if 'day_of_week' not in df.columns:
        df['day_of_week'] = df[timestamp_col].dt.dayofweek  # 0=Monday, 6=Sunday
    if 'month' not in df.columns:
        df['month'] = df[timestamp_col].dt.month  # 1-12
    if 'day_of_month' not in df.columns:
        df['day_of_month'] = df[timestamp_col].dt.day  # 1-31
    
    # Create cyclical features (only if they don't exist)
    features_added = []
    if 'hour_sin' not in df.columns:
        # Hour of Day (Period = 24)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        features_added.extend(['hour_sin', 'hour_cos'])
    
    if 'dow_sin' not in df.columns:
        # Day of Week (Period = 7)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        features_added.extend(['dow_sin', 'dow_cos'])
    
    if 'month_sin' not in df.columns:
        # Month of Year (Period = 12)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        features_added.extend(['month_sin', 'month_cos'])
    
    if 'day_of_month_sin' not in df.columns:
        # Day of Month (Period = 31)
        df['day_of_month_sin'] = np.sin(2 * np.pi * df['day_of_month'] / 31)
        df['day_of_month_cos'] = np.cos(2 * np.pi * df['day_of_month'] / 31)
        features_added.extend(['day_of_month_sin', 'day_of_month_cos'])
    
    # Drop original numerical columns (they're replaced by cyclical encoding)
    # Keep is_weekend as-is (binary, not cyclical)
    columns_dropped = []
    if 'hour' in df.columns:
        df = df.drop(columns=['hour'], errors='ignore')
        columns_dropped.append('hour')
    if 'day_of_week' in df.columns:
        df = df.drop(columns=['day_of_week'], errors='ignore')
        columns_dropped.append('day_of_week')
    if 'month' in df.columns:
        df = df.drop(columns=['month'], errors='ignore')
        columns_dropped.append('month')
    if 'day_of_month' in df.columns:
        df = df.drop(columns=['day_of_month'], errors='ignore')
        columns_dropped.append('day_of_month')
    
    # Verbose logging for feature engineering validation
    # Use log_func if provided, otherwise get from metrics module
    log_fn = log_func if log_func else _get_log_func()
    
    if features_added:
        log_fn(f"  ✓ Cyclical features added: {', '.join(features_added)}", level=2)
        if columns_dropped:
            log_fn(f"  ✓ Numerical features replaced: {', '.join(columns_dropped)} → cyclical encoding", level=2)
        # Show sample values for validation
        if len(df) > 0:
            sample_idx = min(5, len(df) - 1)
            sample_vals = {}
            for feat in ['hour_sin', 'hour_cos', 'month_sin', 'month_cos']:
                if feat in df.columns:
                    sample_vals[feat] = df[feat].iloc[sample_idx]
            if sample_vals:
                sample_str = ', '.join([f"{k}={v:.4f}" for k, v in sample_vals.items()])
                log_fn(f"  ✓ Sample cyclical values (row {sample_idx}): {sample_str}", level=2)
    
    return df


def get_temporal_feature_names() -> List[str]:
    """
    Get list of temporal feature names (numerical encoding for Prophet).
    
    Returns:
        List of temporal feature column names
    """
    return ['hour', 'is_weekend', 'day_of_week', 'month', 'day_of_month']


def get_cyclical_feature_names() -> List[str]:
    """
    Get list of cyclical feature names (sine/cosine encoding for LightGBM/LSTM).
    
    Returns:
        List of cyclical feature column names
    """
    return ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos', 'day_of_month_sin', 'day_of_month_cos']


def add_lag_features(df: pd.DataFrame, target_col: str = 'y', 
                     timestamp_col: str = 'ds',
                     min_data_points: int = 200) -> Tuple[pd.DataFrame, bool]:
    """
    Add lag features to dataframe for time series models (LightGBM).
    
    Creates: lag_1, lag_3, lag_6, lag_12, lag_day, rolling_mean_3, rolling_mean_6, rolling_mean_12
    
    Args:
        df: DataFrame with target and timestamp columns
        target_col: Name of target column (default: 'y')
        timestamp_col: Name of timestamp column (default: 'ds')
        min_data_points: Minimum data points required after lag creation (default: 200)
    
    Returns:
        Tuple of (DataFrame with lag features, success boolean)
        - DataFrame: Modified dataframe with lag features (NaNs dropped)
        - success: True if enough data after lag creation, False otherwise
    
    Note:
        - Lag features introduce NaNs at the start (shift operations)
        - These NaNs are dropped, so returned dataframe may be shorter
        - If insufficient data remains after dropping NaNs, returns original df and False
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe")
    
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in dataframe")
    
    # Work on a copy to avoid affecting original
    df_lag = df.copy()
    
    # Note: We don't add temporal features here because:
    # - For LightGBM/LSTM: cyclical features should be added separately via add_cyclical_features
    # - For Prophet: temporal features should be added separately via add_temporal_features
    # This function only creates lag features, not temporal features
    
    # Create Lag features (Key for Time Series in Tree Models)
    # Lag 1: Value at previous step
    df_lag['lag_1'] = df_lag[target_col].shift(1)
    
    # Lag 3: Short term trend
    df_lag['lag_3'] = df_lag[target_col].shift(3)
    
    # Lag 6: Medium-term pattern (6 steps ahead)
    df_lag['lag_6'] = df_lag[target_col].shift(6)
    
    # Lag 12: Longer-term pattern (12 steps ahead, e.g., hourly patterns for 5-min data)
    df_lag['lag_12'] = df_lag[target_col].shift(12)
    
    # Lag 24h: Daily seasonality (depends on step size)
    # Infer step size from data
    step_minutes = 1  # Default assumption
    if len(df_lag) > 2:
        if not pd.api.types.is_datetime64_any_dtype(df_lag[timestamp_col]):
            df_lag[timestamp_col] = pd.to_datetime(df_lag[timestamp_col])
        diff = (df_lag[timestamp_col].iloc[1] - df_lag[timestamp_col].iloc[0]).total_seconds() / 60
        step_minutes = int(diff) if diff > 0 else 1
    
    steps_per_day = int(1440 / max(1, step_minutes))
    df_lag['lag_day'] = df_lag[target_col].shift(steps_per_day)
    
    # Rolling features (Moving Average) - Multiple windows for different time scales
    df_lag['rolling_mean_3'] = df_lag[target_col].shift(1).rolling(window=3).mean()
    df_lag['rolling_mean_6'] = df_lag[target_col].shift(1).rolling(window=6).mean()
    df_lag['rolling_mean_12'] = df_lag[target_col].shift(1).rolling(window=12).mean()
    
    # Drop rows with NaNs created by lags (at the start)
    df_lag = df_lag.dropna()
    
    # Check if we have enough data after dropping NaNs
    if len(df_lag) < min_data_points:
        return df, False
    
    return df_lag, True


def get_lag_feature_names() -> List[str]:
    """
    Get list of lag feature names.
    
    Returns:
        List of lag feature column names
    """
    return ['lag_1', 'lag_3', 'lag_6', 'lag_12', 'lag_day', 'rolling_mean_3', 'rolling_mean_6', 'rolling_mean_12']


def prepare_prophet_regressors(df: pd.DataFrame, 
                               available_features: Optional[List[str]] = None,
                               timestamp_col: str = 'ds') -> Tuple[List[str], pd.DataFrame]:
    """
    Prepare regressors for Prophet model.
    
    Ensures temporal features exist and returns list of regressor names.
    
    Args:
        df: DataFrame with data
        available_features: List of additional feature names to include as regressors
        timestamp_col: Name of timestamp column (default: 'ds')
    
    Returns:
        Tuple of (regressor_names, updated_dataframe)
        - regressor_names: List of regressor column names (temporal + available_features)
        - updated_dataframe: DataFrame with temporal features added
    """
    # Ensure temporal features exist
    df = add_temporal_features(df, timestamp_col=timestamp_col)
    
    # Base regressors (always included)
    regressors = ['hour', 'is_weekend']
    
    # Add additional features if they exist in dataframe
    if available_features:
        for feat in available_features:
            if feat in df.columns and feat not in regressors:
                regressors.append(feat)
    
    return regressors, df


def prepare_lightgbm_features(df: pd.DataFrame,
                               target_col: str = 'y',
                               timestamp_col: str = 'ds',
                               available_features: Optional[List[str]] = None,
                               include_lags: bool = True,
                               min_data_points: int = 200,
                               log_func: Optional[callable] = None) -> Tuple[List[str], pd.DataFrame, bool]:
    """
    Prepare features for LightGBM model.
    
    Uses cyclical encoding (sine/cosine) for temporal features - superior for tree models.
    Includes: cyclical features (hour, dow, month, day_of_month) + lag features + external features + is_weekend
    
    Args:
        df: DataFrame with data
        target_col: Name of target column (default: 'y')
        timestamp_col: Name of timestamp column (default: 'ds')
        available_features: List of additional feature names to include
        include_lags: Whether to include lag features (default: True)
        min_data_points: Minimum data points required (default: 200)
    
    Returns:
        Tuple of (feature_names, updated_dataframe, success)
        - feature_names: List of feature column names
        - updated_dataframe: DataFrame with all features added
        - success: True if enough data, False otherwise
    """
    # Start with cyclical features (sine/cosine encoding for hour and day_of_week)
    df_features = df.copy()
    df_features = add_cyclical_features(df_features, timestamp_col=timestamp_col, log_func=log_func)
    
    # Also add non-cyclical temporal features (is_weekend only)
    # month and day_of_month are now cyclical (month_sin/cos, day_of_month_sin/cos)
    if timestamp_col not in df_features.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in dataframe")
    
    if not pd.api.types.is_datetime64_any_dtype(df_features[timestamp_col]):
        df_features[timestamp_col] = pd.to_datetime(df_features[timestamp_col])
    
    if 'is_weekend' not in df_features.columns:
        df_features['is_weekend'] = (df_features[timestamp_col].dt.dayofweek >= 5).astype(int)
    
    # Base feature list (cyclical features + is_weekend)
    # All temporal features except is_weekend are now cyclical
    feature_names = get_cyclical_feature_names() + ['is_weekend']
    
    # Add lag features if requested
    if include_lags:
        df_features, lag_success = add_lag_features(
            df_features, 
            target_col=target_col,
            timestamp_col=timestamp_col,
            min_data_points=min_data_points
        )
        if lag_success:
            feature_names.extend(get_lag_feature_names())
        else:
            # Not enough data for lags, but continue without them
            pass
    
    # Add external features if they exist
    # IMPORTANT: Exclude categorical labels (as per QA best practices)
    # These should never be used as features for LightGBM
    categorical_labels = ['instance', 'cpu', 'mode', '__name__', 'cluster', 'job', 
                         'entity', 'mountpoint', 'device', 'fstype', 'namespace', 
                         'pod', 'node', 'service', 'container']
    
    if available_features:
        for feat in available_features:
            # Only add if it's not a categorical label and not already in feature_names
            if feat in df_features.columns and feat not in feature_names and feat not in categorical_labels:
                feature_names.append(feat)
    
    # Filter to only features that actually exist in dataframe
    # Also exclude any categorical labels that might have slipped in
    feature_names = [f for f in feature_names if f in df_features.columns and f not in categorical_labels]
    
    # Check if we have minimum required features (at least cyclical features)
    cyclical_names = get_cyclical_feature_names()
    has_all_cyclical = all(f in feature_names for f in cyclical_names)
    
    if not has_all_cyclical:
        missing_cyclical = [f for f in cyclical_names if f not in feature_names]
        # Use log_func if provided, otherwise create lazy log function
        log_fn = log_func if log_func else _get_log_func()
        log_fn(f"  ✗ Missing cyclical features: {missing_cyclical}", level=1)
        return [], df_features, False
    
    # Verbose logging for feature validation
    # Use log_func if provided, otherwise create lazy log function
    log_fn = log_func if log_func else _get_log_func()
    
    log_fn(f"  ✓ LightGBM features prepared: {len(feature_names)} total", level=2)
    cyclical_present = [f for f in cyclical_names if f in feature_names]
    if cyclical_present:
        log_fn(f"  ✓ Cyclical features (sine/cosine): {', '.join(cyclical_present)}", level=2)
    else:
        log_fn(f"  ✗ WARNING: Cyclical features missing! Expected: {', '.join(cyclical_names)}", level=1)
    lag_present = [f for f in get_lag_feature_names() if f in feature_names]
    if lag_present:
        log_fn(f"  ✓ Lag features: {', '.join(lag_present)}", level=2)
    temporal_present = [f for f in ['is_weekend'] if f in feature_names]
    if temporal_present:
        log_fn(f"  ✓ Non-cyclical temporal: {', '.join(temporal_present)}", level=2)
    external_present = [f for f in feature_names if f not in cyclical_names + get_lag_feature_names() + ['is_weekend']]
    if external_present:
        log_fn(f"  ✓ External features: {', '.join(external_present)}", level=2)
    
    # Verify categorical labels are excluded (safety check)
    categorical_labels = ['instance', 'cpu', 'mode', '__name__', 'cluster', 'job', 
                         'entity', 'mountpoint', 'device', 'fstype', 'namespace', 
                         'pod', 'node', 'service', 'container']
    categorical_found = [f for f in feature_names if f in categorical_labels]
    if categorical_found:
        log_fn(f"  ✗ WARNING: Categorical labels found in features (should be excluded): {', '.join(categorical_found)}", level=1)
        # Remove them as a safety measure
        feature_names = [f for f in feature_names if f not in categorical_labels]
    
    # Show sample feature values for validation
    if len(df_features) > 0 and len(feature_names) > 0:
        sample_idx = min(5, len(df_features) - 1)
        sample_features = {f: df_features[f].iloc[sample_idx] for f in cyclical_names[:2] if f in df_features.columns}
        if sample_features:
            sample_str = ', '.join([f"{k}={v:.4f}" for k, v in sample_features.items()])
            log_fn(f"  ✓ Sample cyclical values (row {sample_idx}): {sample_str}", level=2)
        
        # Show all feature columns for validation
        log_fn(f"  ✓ All LightGBM feature columns: {', '.join(sorted(feature_names))}", level=2)
    
    return feature_names, df_features, True


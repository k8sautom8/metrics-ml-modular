"""
Data Validation Module

Validates data quality after feature engineering to ensure data is suitable for training.

Checks:
- Minimum data points
- Empty data
- Target variable validation (constant values, unique values, NaN/None)
- Feature validation (NaN/None, infinite values, constant features)
- Time series validation (time span, gaps, frequency)
- Statistics validation (mean, std, min, max)

Returns validation result with is_valid, warnings, errors, and stats.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any


def validate_training_data(df: pd.DataFrame,
                          target_col: str = 'y',
                          timestamp_col: str = 'ds',
                          min_data_points: int = 100,
                          min_unique_values: int = 2,
                          mode: str = 'training') -> Dict[str, Any]:
    """
    Validate data quality after feature engineering.
    
    Args:
        df: DataFrame with features and target
        target_col: Name of target column (default: 'y')
        timestamp_col: Name of timestamp column (default: 'ds')
        min_data_points: Minimum required data points (default: 100)
        min_unique_values: Minimum unique values in target (default: 2)
        mode: Validation mode - 'training' or 'forecast' (default: 'training')
    
    Returns:
        Dictionary with validation results:
        {
            'is_valid': bool,           # Whether data is valid for training
            'warnings': List[str],      # Non-critical issues
            'errors': List[str],        # Critical issues
            'stats': Dict[str, Any]     # Data statistics
        }
    """
    warnings = []
    errors = []
    stats = {}
    
    # 1. Check if dataframe is empty
    if df.empty:
        errors.append(f"Dataframe is empty after feature engineering")
        return {
            'is_valid': False,
            'warnings': warnings,
            'errors': errors,
            'stats': stats
        }
    
    # 2. Check minimum data points
    if len(df) < min_data_points:
        errors.append(
            f"Insufficient data points: {len(df)} (minimum required: {min_data_points})"
        )
        return {
            'is_valid': False,
            'warnings': warnings,
            'errors': errors,
            'stats': {'data_points': len(df), 'min_required': min_data_points}
        }
    
    stats['data_points'] = len(df)
    
    # 3. Check target column exists
    if target_col not in df.columns:
        errors.append(f"Target column '{target_col}' not found in dataframe")
        return {
            'is_valid': False,
            'warnings': warnings,
            'errors': errors,
            'stats': stats
        }
    
    # 4. Target variable validation
    target_series = df[target_col]
    
    # Check for NaN/None in target
    nan_count = target_series.isna().sum()
    if nan_count > 0:
        errors.append(
            f"Target column '{target_col}' contains {nan_count} NaN/None values "
            f"(should be 0 after dropna)"
        )
    
    # Check for infinite values
    inf_count = np.isinf(target_series).sum()
    if inf_count > 0:
        errors.append(
            f"Target column '{target_col}' contains {inf_count} infinite values"
        )
    
    # Check for constant values (no variance)
    unique_count = target_series.nunique()
    if unique_count < min_unique_values:
        errors.append(
            f"Target column '{target_col}' has only {unique_count} unique value(s) "
            f"(minimum required: {min_unique_values}). No variance for model to learn."
        )
    
    # Calculate target statistics
    if len(target_series) > 0:
        stats['target'] = {
            'mean': float(target_series.mean()),
            'std': float(target_series.std()),
            'min': float(target_series.min()),
            'max': float(target_series.max()),
            'unique_count': int(unique_count),
            'nan_count': int(nan_count),
            'inf_count': int(inf_count)
        }
        
        # Warning for low variance (but not critical)
        if stats['target']['std'] < 1e-6:
            warnings.append(
                f"Target column '{target_col}' has very low variance "
                f"(std={stats['target']['std']:.6e}). Model may struggle to learn patterns."
            )
    
    # 5. Feature validation (check all columns except target and timestamp)
    feature_cols = [col for col in df.columns 
                   if col not in [target_col, timestamp_col]]
    
    feature_issues = []
    constant_features = []
    
    for col in feature_cols:
        feature_series = df[col]
        
        # Check for NaN/None (some may be expected after lag features)
        nan_count = feature_series.isna().sum()
        if nan_count > 0:
            feature_issues.append(f"{col}: {nan_count} NaN values")
        
        # Check for infinite values
        if pd.api.types.is_numeric_dtype(feature_series):
            inf_count = np.isinf(feature_series).sum()
            if inf_count > 0:
                feature_issues.append(f"{col}: {inf_count} infinite values")
            
            # Check for constant features (no variance)
            if feature_series.nunique() <= 1:
                constant_features.append(col)
    
    if feature_issues:
        warnings.append(f"Feature issues detected: {', '.join(feature_issues)}")
    
    if constant_features:
        warnings.append(
            f"Constant features (no variance): {', '.join(constant_features)}. "
            f"These features won't contribute to model learning."
        )
    
    stats['features'] = {
        'total_features': len(feature_cols),
        'constant_features': len(constant_features),
        'features_with_nan': len([col for col in feature_cols if df[col].isna().sum() > 0])
    }
    
    # 6. Time series validation (if timestamp column exists)
    if timestamp_col in df.columns:
        try:
            # Ensure timestamp is datetime
            if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
                df[timestamp_col] = pd.to_datetime(df[timestamp_col])
            
            timestamps = df[timestamp_col].sort_values()
            
            # Check time span
            time_span = (timestamps.max() - timestamps.min()).total_seconds() / 3600  # hours
            stats['time_series'] = {
                'time_span_hours': float(time_span),
                'time_span_days': float(time_span / 24),
                'start': str(timestamps.min()),
                'end': str(timestamps.max())
            }
            
            # Check for gaps in time series
            if len(timestamps) > 1:
                # Infer frequency
                freq = pd.infer_freq(timestamps)
                if freq:
                    stats['time_series']['frequency'] = freq
                    
                    # Check for large gaps (more than 3x expected interval)
                    intervals = timestamps.diff().dropna()
                    if len(intervals) > 0:
                        expected_interval = intervals.mode()[0] if len(intervals.mode()) > 0 else intervals.median()
                        large_gaps = intervals[intervals > expected_interval * 3]
                        if len(large_gaps) > 0:
                            warnings.append(
                                f"Time series has {len(large_gaps)} large gap(s) "
                                f"(>3x expected interval). May affect model performance."
                            )
                else:
                    warnings.append("Could not infer time series frequency")
            
            # Warning for short time span (but not critical)
            if time_span < 24:  # Less than 1 day
                warnings.append(
                    f"Time series spans only {time_span:.1f} hours. "
                    f"May not capture daily/weekly patterns."
                )
        
        except Exception as e:
            warnings.append(f"Time series validation failed: {str(e)}")
    
    # 7. Overall validation result
    is_valid = len(errors) == 0
    
    return {
        'is_valid': is_valid,
        'warnings': warnings,
        'errors': errors,
        'stats': stats
    }


def log_validation_result(validation: Dict[str, Any], context: Optional[str] = None) -> None:
    """
    Log validation results in a readable format.
    
    Args:
        validation: Validation result dictionary from validate_training_data()
        context: Optional context string (e.g., node name) for logging
    """
    prefix = f"[{context}] " if context else ""
    
    if validation['is_valid']:
        if validation['warnings']:
            print(f"{prefix}✓ Data validation passed with warnings:")
            for warning in validation['warnings']:
                print(f"  ⚠️  {warning}")
        else:
            print(f"{prefix}✓ Data validation passed")
    else:
        print(f"{prefix}✗ Data validation FAILED:")
        for error in validation['errors']:
            print(f"  ❌ {error}")
        if validation['warnings']:
            print(f"  Warnings:")
            for warning in validation['warnings']:
                print(f"  ⚠️  {warning}")
    
    # Log statistics if available
    if validation['stats']:
        stats = validation['stats']
        if 'target' in stats:
            t = stats['target']
            print(f"{prefix}  Target stats: mean={t['mean']:.6f}, std={t['std']:.6f}, "
                  f"min={t['min']:.6f}, max={t['max']:.6f}, unique={t['unique_count']}")
        if 'time_series' in stats:
            ts = stats['time_series']
            print(f"{prefix}  Time span: {ts.get('time_span_days', 0):.1f} days "
                  f"({ts.get('start', 'N/A')} to {ts.get('end', 'N/A')})")



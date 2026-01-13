"""
Disk Processor - Modular Implementation

Processes disk capacity forecasting using modular components:
- algorithms/prophet.py for Prophet model
- training/backtest.py for backtesting
- core/linear_trend.py for linear ETA calculation
- visualization/plot_generator.py for plotting

Replaces _process_single_disk and predict_disk_full_days
"""

import pandas as pd
import numpy as np
import os
import warnings
import logging
from typing import Dict, Any, Optional, Tuple

# Suppress warnings in worker processes
warnings.simplefilter("ignore")
try:
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
except:
    pass

# Import modular components
from algorithms.prophet import (
    create_prophet_model,
    add_monthly_seasonality_to_prophet,
    fit_prophet,
    make_future_dataframe_prophet,
    predict_prophet,
    has_sufficient_data_for_monthly_seasonality,
    PROPHET_AVAILABLE
)
from training.backtest import calculate_smape, calculate_model_confidence
from core.data_validator import validate_training_data
from models.base_processor import BaseProcessor

# Import shared utilities
from core.utils import canonical_node_label, canonical_identity, build_disk_key
from core.linear_trend import calculate_hybrid_eta, calculate_severity

# Lazy import from metrics.py to avoid circular dependencies in parallel execution
# Import only when needed, not at module level
def _get_log_verbose():
    """Lazy import of log_verbose from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'log_verbose', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

def _get_log_debug():
    """Lazy import of log_debug from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'log_debug', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

def _get_forecast_plots_dir():
    """Lazy import of FORECAST_PLOTS_DIR from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'FORECAST_PLOTS_DIR', 'forecast_plots')
    except (ImportError, AttributeError):
        return 'forecast_plots'

def _get_train_fraction():
    """Lazy import of TRAIN_FRACTION from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'TRAIN_FRACTION', 0.8)
    except (ImportError, AttributeError):
        return 0.8

# Use lazy getters instead of direct imports
def log_verbose(msg, level=1):
    """Log verbose message using lazy import"""
    _get_log_verbose()(msg, level)

def log_debug(msg, level=1):
    """Log debug message using lazy import"""
    _get_log_debug()(msg, level)

# Constants will be accessed via lazy getters when needed
FORECAST_PLOTS_DIR = None  # Will be set lazily
TRAIN_FRACTION = None  # Will be set lazily


class DiskProcessor(BaseProcessor):
    """
    Processor for disk capacity forecasting.
    
    Handles:
    - Disk usage percentage forecasting
    - Linear + Prophet hybrid ETA calculation
    - Threshold-based alerts (default: 90%)
    - Mountpoint-specific predictions
    """
    
    def __init__(
        self,
        threshold_pct: float = 90.0,
        horizon_days: int = 7,
        plot_dir: Optional[str] = None,
        force_retrain: bool = False,
        retrain_all: bool = False,
        **kwargs
    ):
        """
        Initialize disk processor.
        
        Args:
            threshold_pct: Alert threshold percentage (default: 90.0)
            horizon_days: Forecast horizon in days
            plot_dir: Directory for plots
            force_retrain: Force full retraining
            retrain_all: Retrain all models
            **kwargs: Additional args for BaseProcessor
        """
        super().__init__(**kwargs)
        self.threshold_pct = threshold_pct
        self.horizon_days = horizon_days
        self.plot_dir = plot_dir or _get_forecast_plots_dir()
        self.force_retrain = force_retrain
        self.retrain_all = retrain_all
        os.makedirs(self.plot_dir, exist_ok=True)
    
    def _prepare_data(self, item: Any) -> Dict[str, Any]:
        """
        Prepare data for disk processing.
        
        Item format: (entity, mountpoint, group, mount_col)
        """
        entity, mountpoint, group, mount_col = item
        
        # Check if group is valid
        if group is None or group.empty:
            raise ValueError(f"Empty or None group for {entity}|{mountpoint}")
        
        # Suppress warnings in parallel workers
        warnings.simplefilter("ignore")
        try:
            logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
            logging.getLogger("prophet").setLevel(logging.WARNING)
        except:
            pass
        
        # Get raw label if available
        # Priority: raw_instance (original before canonicalization) > instance (might be canonicalized) > entity
        raw_label = None
        if 'raw_instance' in group.columns and not group['raw_instance'].dropna().empty:
            raw_label = group['raw_instance'].dropna().iloc[-1]
        elif 'instance' in group.columns and not group['instance'].dropna().empty:
            # Use instance column as raw_label if raw_instance not available
            # Note: instance might be the original value or canonicalized, depending on preprocessing
            raw_label = group['instance'].dropna().iloc[-1]
        # If still None, canonical_node_label will use entity
        
        # Debug: Check what raw_label contains
        # If raw_label is an IP, we need to find the hostname - but for now, let canonical_node_label handle it
        
        # Get node label with IP, using raw_label if available
        node = canonical_node_label(entity, with_ip=True, raw_label=raw_label)
        # Ensure node is never None
        if not node or node == "unknown":
            # Fallback: use entity as-is if canonical_node_label fails
            node = str(entity) if entity else "unknown"
        
        # Check required columns
        if 'timestamp' not in group.columns or 'value' not in group.columns:
            raise ValueError(f"Missing required columns (timestamp, value) for {entity}|{mountpoint}")
        
        ts = group.set_index('timestamp')['value'].sort_index()
        
        # Check if we have any data
        if ts.empty:
            raise ValueError(f"No data points for {entity}|{mountpoint}")
        
        # Train/test split
        split_idx = max(1, int(len(ts) * _get_train_fraction()))
        if split_idx >= len(ts):
            split_idx = len(ts) - 1
        train_ts = ts.iloc[:split_idx]
        test_ts = ts.iloc[split_idx:]
        
        current_pct = ts.iloc[-1] * 100
        
        return {
            'node': node,
            'entity': entity,
            'mountpoint': mountpoint,
            'ts': ts,
            'train': train_ts,
            'test': test_ts,
            'current_pct': current_pct,
            'raw_label': raw_label
        }
    
    def _validate_data(self, data: Dict[str, Any], mode: str) -> Dict[str, Any]:
        """Validate data quality."""
        ts = data['ts']
        train = data['train']
        test = data['test']
        
        if len(ts) < 50:
            return {
                'is_valid': False,
                'errors': [f"Insufficient data: {len(ts)} points (need 50+)"],
                'warnings': []
            }
        
        if len(train) < 10 or len(test) < 5:
            return {
                'is_valid': False,
                'errors': [f"Insufficient train/test data (train: {len(train)}, test: {len(test)})"],
                'warnings': []
            }
        
        # Additional validation using core.data_validator
        # For disk capacity, allow constant values (disk might not have changed)
        # But still check for other issues like NaN, infinite values, etc.
        train_pdf = train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
        validation = validate_training_data(
            train_pdf, 
            min_data_points=10, 
            min_unique_values=1,  # Allow constant values for disk usage
            mode=mode
        )
        
        # If validation failed only due to constant values, convert to warning
        # (constant disk usage is valid - we can still forecast "stays the same")
        if not validation['is_valid']:
            errors = validation['errors']
            # Check if the only error is about unique values
            unique_value_errors = [e for e in errors if 'unique value' in e.lower() or 'variance' in e.lower()]
            if len(unique_value_errors) == len(errors) and len(errors) > 0:
                # Only constant value errors - convert to warning and allow
                validation['warnings'].extend(unique_value_errors)
                validation['errors'] = [e for e in errors if e not in unique_value_errors]
                validation['is_valid'] = len(validation['errors']) == 0
        
        return validation
    
    def _handle_invalid_data(self, item: Any, validation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handle invalid data - return None to skip this item."""
        entity, mountpoint, group, mount_col = item
        node = canonical_node_label(entity, with_ip=True)
        errors = validation.get('errors', [])
        # Always print validation errors so user can see what's wrong
        error_msg = ', '.join(errors) if errors else 'Unknown validation error'
        print(f"  ⚠ Skipping {node}|{mountpoint}: {error_msg}")
        log_verbose(f"  Skipping {node}|{mountpoint}: {error_msg}", level=2)
        # Return None to indicate this item should be skipped
        # The orchestrator will wrap this as {'success': True, 'result': None}
        # and the caller should check for None and skip
        return None
    
    def _needs_retrain(self, item: Any, mode: str) -> bool:
        """Check if item needs retraining."""
        if self.forecast_mode and mode == 'forecast':
            return False  # Forecast mode uses minimal updates
        
        if self.force_retrain:
            return True
        
        if self.retrain_all:
            return True
        
        # Check retrain targets
        entity, mountpoint, group, mount_col = item
        key = self._build_manifest_key(item)
        
        if self.retrain_targets:
            if entity in self.retrain_targets or key in self.retrain_targets:
                return True
            
            # Check mountpoint matches
            mount_match = any(f":{mountpoint}" in t or f"|{mountpoint}" in t for t in self.retrain_targets)
            if mount_match:
                return True
        
        return False
    
    def _has_cached_model(self, item: Any) -> bool:
        """Check if cached model exists."""
        key = self._build_manifest_key(item)
        return key in self.manifest and self.manifest[key].get('model') is not None
    
    def _build_manifest_key(self, item: Any) -> str:
        """Build manifest key for item."""
        entity, mountpoint, group, mount_col = item
        return build_disk_key(entity, mountpoint)
    
    def _train(self, item: Any, data: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
        """Train Prophet model for disk forecasting."""
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet not available")
        
        train = data['train']
        node = data['node']
        mountpoint = data['mountpoint']
        current_pct = data['current_pct']
        
        # Prepare Prophet dataframe
        pdf = train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
        pdf['y'] = pdf['y'].clip(upper=0.99)  # Cap at 99% to avoid Prophet issues
        
        # Create Prophet model
        m = create_prophet_model(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,
            mcmc_samples=0
        )
        
        # Add monthly seasonality if sufficient data
        if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
            add_monthly_seasonality_to_prophet(m, period=30.44, fourier_order=5)
        
        # Fit model
        fit_prophet(m, pdf)
        
        # Generate forecast
        future = make_future_dataframe_prophet(m, periods=self.horizon_days * 24 * 10, freq='6H')
        forecast = predict_prophet(m, future)
        
        # Calculate linear ETA
        daily_increase = train.diff().resample('1D').mean().mean()
        linear_eta = 9999.0
        if daily_increase > 0.0001:  # 0.01% per day
            linear_eta = max(0.0, (self.threshold_pct - current_pct) / (daily_increase * 100))
            if 0 < linear_eta < 0.1:
                linear_eta = 0.1
        
        # Calculate Prophet ETA
        last_data_ts = data['ts'].index[-1]
        future_forecast = forecast[forecast['ds'] > last_data_ts]
        over = future_forecast[future_forecast['yhat'] >= self.threshold_pct / 100]
        prophet_eta = max(0.0, (over.iloc[0]['ds'] - last_data_ts).total_seconds() / 86400) if not over.empty else 9999.0
        
        # Hybrid ETA
        hybrid_eta = calculate_hybrid_eta(linear_eta, prophet_eta)
        severity = calculate_severity(hybrid_eta)
        
        # Backtest metrics - calculate both linear and Prophet separately
        test = data['test']
        metrics = {}
        linear_mae = None
        prophet_mae = None
        linear_mape = None
        prophet_mape = None
        
        if len(test) > 0:
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            
            # Prophet backtest
            test_forecast = forecast.set_index('ds').reindex(test.index, method='nearest')
            test_pred = test_forecast['yhat']
            
            # Align and clean
            aligned_test = test.align(test_pred, join='inner')[0]
            aligned_pred = test.align(test_pred, join='inner')[1]
            valid_mask = ~(aligned_test.isna() | aligned_pred.isna())
            
            if valid_mask.sum() > 0:
                test_final = pd.to_numeric(aligned_test[valid_mask], errors='coerce')
                pred_final = pd.to_numeric(aligned_pred[valid_mask], errors='coerce')
                final_valid_mask = ~(test_final.isna() | pred_final.isna())
                
                if final_valid_mask.sum() > 0:
                    test_final = test_final[final_valid_mask]
                    pred_final = pred_final[final_valid_mask]
                    
                    prophet_mae = mean_absolute_error(test_final, pred_final)
                    prophet_rmse = np.sqrt(mean_squared_error(test_final, pred_final))
                    prophet_mape = calculate_smape(test_final, pred_final)
            
            # Linear backtest
            if len(train) > 1:
                base_value = train.iloc[-1]
                time_diffs = (test.index - train.index[-1]).total_seconds() / 86400
                # Convert to Series to avoid Index type error
                linear_pred = pd.Series(base_value + time_diffs * daily_increase, index=test.index)
                
                aligned_test_linear = test.align(linear_pred, join='inner')[0]
                aligned_pred_linear = test.align(linear_pred, join='inner')[1]
                valid_mask_linear = ~(aligned_test_linear.isna() | aligned_pred_linear.isna())
                
                if valid_mask_linear.sum() > 0:
                    test_linear = pd.to_numeric(aligned_test_linear[valid_mask_linear], errors='coerce')
                    pred_linear = pd.to_numeric(aligned_pred_linear[valid_mask_linear], errors='coerce')
                    final_valid_linear = ~(test_linear.isna() | pred_linear.isna())
                    
                    if final_valid_linear.sum() > 0:
                        test_linear = test_linear[final_valid_linear]
                        pred_linear = pred_linear[final_valid_linear]
                        linear_mae = mean_absolute_error(test_linear, pred_linear)
                        linear_rmse = np.sqrt(mean_squared_error(test_linear, pred_linear))
                        linear_mape = calculate_smape(test_linear, pred_linear)
            
            # Ensemble metrics (use Prophet as primary, linear as fallback)
            ensemble_mae = prophet_mae if prophet_mae is not None else linear_mae
            ensemble_rmse = prophet_rmse if 'prophet_rmse' in locals() and prophet_rmse is not None else (linear_rmse if 'linear_rmse' in locals() and linear_rmse is not None else None)
            ensemble_mape = prophet_mape if prophet_mape is not None else linear_mape
            ensemble_confidence = calculate_model_confidence(ensemble_mae, ensemble_mape, signal_name='DISK_FULL') if ensemble_mae is not None else None
            
            metrics = {
                'mae': ensemble_mae,  # Ensemble MAE
                'rmse': ensemble_rmse,  # Ensemble RMSE
                'mape': ensemble_mape,  # Ensemble MAPE
                'confidence': ensemble_confidence,  # Ensemble confidence
                'linear_mae': linear_mae,
                'linear_rmse': linear_rmse if 'linear_rmse' in locals() else None,
                'prophet_mae': prophet_mae,
                'prophet_rmse': prophet_rmse if 'prophet_rmse' in locals() else None,
                'ensemble_mae': ensemble_mae,
                'ensemble_rmse': ensemble_rmse,
                'linear_mape': linear_mape,
                'prophet_mape': prophet_mape,
                'ensemble_mape': ensemble_mape,
                'linear_confidence': calculate_model_confidence(linear_mae, linear_mape, signal_name='DISK_FULL') if linear_mae is not None else None,
                'prophet_confidence': calculate_model_confidence(prophet_mae, prophet_mape, signal_name='DISK_FULL') if prophet_mae is not None else None,
                'ensemble_confidence': ensemble_confidence,
                'split_info': {
                    'train_points': len(train),
                    'test_points': len(test),
                    'train_start': str(train.index[0]),
                    'train_end': str(train.index[-1]),
                    'test_start': str(test.index[0]),
                    'test_end': str(test.index[-1]),
                    'train_fraction': _get_train_fraction()
                }
            }
        
        result = {
            'model': m,
            'forecast': forecast,
            'metrics': metrics,
            'linear_eta': linear_eta,
            'prophet_eta': prophet_eta,
            'hybrid_eta': hybrid_eta,
            'severity': severity,
            'current_pct': current_pct,
            'node': node,
            'entity': data['entity'],
            'raw_label': data.get('raw_label')
        }
        
        # Add timestamp
        result = self._update_timestamp(result)
        
        return result
    
    def _update_forecast(self, item: Any, cached: Dict[str, Any], data: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
        """Update forecast with minimal Prophet refit (last 7 days)."""
        if not PROPHET_AVAILABLE:
            return cached
        
        ts = data['ts']
        current_pct = data['current_pct']
        
        # Use recent data (last 7 days) for faster fitting
        recent_ts = ts.loc[ts.index >= (ts.index[-1] - pd.Timedelta(days=7))]
        if len(recent_ts) < 50:
            return cached  # Not enough recent data
        
        pdf = recent_ts.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
        pdf['y'] = pdf['y'].clip(upper=0.99)
        
        # Create and fit updated model
        m = create_prophet_model(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,
            mcmc_samples=0
        )
        
        if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
            add_monthly_seasonality_to_prophet(m, period=30.44, fourier_order=5)
        
        fit_prophet(m, pdf)
        
        # Generate forecast
        future = make_future_dataframe_prophet(m, periods=self.horizon_days * 24 * 10, freq='6H')
        forecast = predict_prophet(m, future)
        
        # Recalculate ETAs
        daily_increase = ts.diff().resample('1D').mean().mean()
        linear_eta = 9999.0
        if daily_increase > 0.0001:
            linear_eta = max(0.0, (self.threshold_pct - current_pct) / (daily_increase * 100))
            if 0 < linear_eta < 0.1:
                linear_eta = 0.1
        
        last_data_ts = ts.index[-1]
        future_forecast = forecast[forecast['ds'] > last_data_ts]
        over = future_forecast[future_forecast['yhat'] >= self.threshold_pct / 100]
        prophet_eta = max(0.0, (over.iloc[0]['ds'] - last_data_ts).total_seconds() / 86400) if not over.empty else 9999.0
        
        hybrid_eta = calculate_hybrid_eta(linear_eta, prophet_eta)
        severity = calculate_severity(hybrid_eta)
        
        result = {
            'model': m,
            'forecast': forecast,
            'metrics': cached.get('metrics', {}),
            'linear_eta': linear_eta,
            'prophet_eta': prophet_eta,
            'hybrid_eta': hybrid_eta,
            'severity': severity,
            'current_pct': current_pct,
            'node': data.get('node'),
            'entity': data.get('entity'),
            'raw_label': data.get('raw_label'),
            # Preserve existing raw_label from cached if data doesn't have it
            **({} if data.get('raw_label') else {'raw_label': cached.get('raw_label')})
        }
        
        # Update timestamp when model is updated
        result = self._update_timestamp(result)
        
        return result
    
    def _load_cached(self, item: Any) -> Optional[Dict[str, Any]]:
        """Load cached model."""
        key = self._build_manifest_key(item)
        return self.manifest.get(key)
    
    def _predict(self, item: Any, cached: Dict[str, Any], data: Dict[str, Any], mode: str) -> Dict[str, Any]:
        """Generate predictions."""
        current_pct = data['current_pct']
        ts = data['ts']
        node = data.get('node', 'unknown')
        mountpoint = data.get('mountpoint', 'unknown')
        
        # Always recalculate ETAs from current data (matches original behavior)
        # This ensures ETAs are up-to-date even when using cached models
        if self.forecast_mode and cached:
            log_verbose(f"  ✓ Using cached model with minimal update (recalculated ETAs): {node} | {mountpoint}", level=2)
        
        # Calculate linear ETA from current data
        daily_increase = ts.diff().resample('1D').mean().mean()
        linear_eta = 9999.0
        if daily_increase > 0.0001:  # 0.01% per day
            linear_eta = max(0.0, (self.threshold_pct - current_pct) / (daily_increase * 100))
            if 0 < linear_eta < 0.1:
                linear_eta = 0.1
        
        # Calculate Prophet ETA - try multiple approaches
        prophet_eta = 9999.0
        forecast = cached.get('forecast')
        m = cached.get('model')
        
        # Approach 1: If we have a model, regenerate forecast (most accurate)
        if m is not None and PROPHET_AVAILABLE:
            try:
                future = make_future_dataframe_prophet(m, periods=self.horizon_days * 24 * 10, freq='6H')
                forecast = predict_prophet(m, future)
            except Exception:
                # If model prediction fails, fall through to use cached forecast
                pass
        
        # Approach 2: Use cached forecast if available and model regeneration failed
        if forecast is not None and not forecast.empty:
            try:
                last_data_ts = ts.index[-1]
                # Ensure forecast 'ds' column is datetime
                if 'ds' in forecast.columns:
                    forecast['ds'] = pd.to_datetime(forecast['ds'])
                    future_forecast = forecast[forecast['ds'] > last_data_ts]
                    if not future_forecast.empty and 'yhat' in future_forecast.columns:
                        over = future_forecast[future_forecast['yhat'] >= self.threshold_pct / 100]
                        if not over.empty:
                            prophet_eta = max(0.0, (over.iloc[0]['ds'] - last_data_ts).total_seconds() / 86400)
            except Exception:
                # If forecast processing fails, prophet_eta remains 9999.0
                pass
        
        # Calculate hybrid ETA using calculate_hybrid_eta (better than simple min)
        hybrid_eta = calculate_hybrid_eta(linear_eta, prophet_eta)
        severity = calculate_severity(hybrid_eta)
        
        return {
            'current_pct': current_pct,
            'linear_eta': linear_eta,
            'prophet_eta': prophet_eta,
            'hybrid_eta': hybrid_eta,
            'severity': severity,
            'forecast': forecast
        }
    
    def _backtest(self, item: Any, model_result: Dict[str, Any], data: Dict[str, Any], predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate backtest metrics."""
        # Check if metrics already exist in model_result (from training)
        # Handle case where metrics might be None (not just missing)
        existing_metrics_raw = model_result.get('metrics')
        existing_metrics = existing_metrics_raw if isinstance(existing_metrics_raw, dict) else {}
        # Always compute metrics if show_backtest is True (even if existing metrics exist)
        # This ensures fresh metrics are computed for cached models
        if existing_metrics and not self.show_backtest:
            # If metrics exist and we're not explicitly showing backtest, return them
            return existing_metrics
        
        # If show_backtest is True or metrics don't exist, compute them
        # This ensures backtest metrics are available even for cached models
        train = data.get('train')
        test = data.get('test')
        
        if train is None or test is None or len(train) == 0 or len(test) == 0:
            return existing_metrics  # Return existing if no test data
        
        metrics = {}
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        
        # Calculate linear metrics (MAE, RMSE, SMAPE)
        linear_mae = None
        linear_rmse = None
        linear_mape = None
        try:
            daily_increase = train.diff().resample('1D').mean().mean()
            if len(test) > 1 and not pd.isna(daily_increase) and daily_increase > 0:
                base_value = train.iloc[-1]
                time_diffs = (test.index - train.index[-1]).total_seconds() / 86400
                # Convert to Series to match test index
                linear_pred = pd.Series(base_value + time_diffs * daily_increase, index=test.index)
                # Align and calculate metrics
                aligned_test, aligned_pred = test.align(linear_pred, join='inner')
                if len(aligned_test) > 0:
                    # Convert to numeric and remove NaNs
                    test_clean = pd.to_numeric(aligned_test, errors='coerce')
                    pred_clean = pd.to_numeric(aligned_pred, errors='coerce')
                    valid_mask = ~(test_clean.isna() | pred_clean.isna())
                    if valid_mask.sum() > 0:
                        test_final = test_clean[valid_mask]
                        pred_final = pred_clean[valid_mask]
                        linear_mae = mean_absolute_error(test_final, pred_final)
                        linear_rmse = np.sqrt(mean_squared_error(test_final, pred_final))
                        linear_mape = calculate_smape(test_final, pred_final)
                        metrics['mae_linear'] = linear_mae
                        metrics['rmse_linear'] = linear_rmse
                        metrics['mape_linear'] = linear_mape
        except Exception as e:
            log_debug(f"Linear metrics calculation failed: {e}", level=2)
            pass
        
        # Calculate Prophet metrics (MAE, RMSE, SMAPE) if model exists
        prophet_mae = None
        prophet_rmse = None
        prophet_mape = None
        try:
            prophet_model = model_result.get('model')
            if prophet_model is not None:
                test_df = test.reset_index()
                test_df.columns = ['ds', 'y']
                test_forecast = prophet_model.predict(test_df[['ds']])
                # Align predictions with test data
                test_forecast_ts = test_forecast.set_index('ds')['yhat']
                aligned_test, aligned_pred = test.align(test_forecast_ts, join='inner')
                if len(aligned_test) > 0:
                    # Convert to numeric and remove NaNs
                    test_clean = pd.to_numeric(aligned_test, errors='coerce')
                    pred_clean = pd.to_numeric(aligned_pred, errors='coerce')
                    valid_mask = ~(test_clean.isna() | pred_clean.isna())
                    if valid_mask.sum() > 0:
                        test_final = test_clean[valid_mask]
                        pred_final = pred_clean[valid_mask]
                        prophet_mae = mean_absolute_error(test_final, pred_final)
                        prophet_rmse = np.sqrt(mean_squared_error(test_final, pred_final))
                        prophet_mape = calculate_smape(test_final, pred_final)
                        metrics['mae_prophet'] = prophet_mae
                        metrics['rmse_prophet'] = prophet_rmse
                        metrics['mape_prophet'] = prophet_mape
        except Exception as e:
            log_debug(f"Prophet metrics calculation failed: {e}", level=2)
            pass
        
        # Calculate ensemble metrics (use Prophet as primary, linear as fallback)
        ensemble_mae = prophet_mae if prophet_mae is not None else linear_mae
        ensemble_rmse = prophet_rmse if prophet_rmse is not None else linear_rmse
        ensemble_mape = prophet_mape if prophet_mape is not None else linear_mape
        
        # Also use 'mae' key for compatibility with aggregation code
        if ensemble_mae is not None:
            metrics['mae_ensemble'] = ensemble_mae
            metrics['mae'] = ensemble_mae  # Also set 'mae' for compatibility
        if ensemble_rmse is not None:
            metrics['rmse_ensemble'] = ensemble_rmse
            metrics['rmse'] = ensemble_rmse
        if ensemble_mape is not None:
            metrics['mape_ensemble'] = ensemble_mape
            metrics['mape'] = ensemble_mape
        
        # Calculate confidence levels
        if ensemble_mae is not None:
            metrics['confidence_ensemble'] = calculate_model_confidence(ensemble_mae, ensemble_mape, signal_name='DISK_FULL')
            metrics['confidence'] = metrics['confidence_ensemble']
        if linear_mae is not None:
            metrics['confidence_linear'] = calculate_model_confidence(linear_mae, linear_mape, signal_name='DISK_FULL')
        if prophet_mae is not None:
            metrics['confidence_prophet'] = calculate_model_confidence(prophet_mae, prophet_mape, signal_name='DISK_FULL')
        
        # Add split info
        if train is not None and test is not None:
            metrics['split_info'] = {
                'train_fraction': len(train) / (len(train) + len(test)) if (len(train) + len(test)) > 0 else 0.8,
                'train_points': len(train),
                'test_points': len(test),
                'train_start': str(train.index[0]) if len(train) > 0 else None,
                'train_end': str(train.index[-1]) if len(train) > 0 else None,
                'test_start': str(test.index[0]) if len(test) > 0 else None,
                'test_end': str(test.index[-1]) if len(test) > 0 else None
            }
        
        # Merge with existing metrics (existing takes precedence)
        existing_metrics.update(metrics)
        return existing_metrics
    
    def _plot(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]]) -> None:
        """Generate plots for disk forecasting."""
        from visualization.plot_generator import generate_disk_backtest_plot, generate_disk_forecast_plot, MATPLOTLIB_AVAILABLE
        
        if not MATPLOTLIB_AVAILABLE:
            return
        
        entity, mountpoint, group, mount_col = item
        data = self._prepare_data(item)
        node = data['node']
        train = data['train']
        test = data['test']
        ts = data['ts']
        current_pct = data['current_pct']
        forecast = predictions.get('forecast')
        hybrid_eta = predictions.get('hybrid_eta', 9999.0)
        severity = predictions.get('severity', 'OK')
        
        from core.utils import sanitize_node_name
        safe_node = sanitize_node_name(node)
        safe_mount = mountpoint.replace('/', '_')
        
        # Backtest plot - only if explicitly enabled via --plot flag
        should_save_backtest = (self.enable_backtest_plots if self.enable_backtest_plots is not None else False) and self.enable_plots
        
        if should_save_backtest:
            test_cutoff = ts.index[-1] - pd.Timedelta(days=7)  # 7 days test period
            plot_file = os.path.join(self.plot_dir, f"disk_{safe_node}_{safe_mount}_backtest.png")
            mae = metrics.get('mae') if metrics else None
            rmse = metrics.get('rmse') if metrics else None
            generate_disk_backtest_plot(
                train=train,
                test=test,
                forecast=forecast,
                threshold_pct=self.threshold_pct,
                test_cutoff=test_cutoff,
                node=node,
                mountpoint=mountpoint,
                mae=mae,
                rmse=rmse,
                plot_file=plot_file
            )
        
        # Forecast plot - only if explicitly enabled via --plot flag
        should_save_forecast = (self.enable_forecast_plots if self.enable_forecast_plots is not None else False) and self.enable_plots
        
        if should_save_forecast:
            # Use last 7 days of historical data for forecast plot
            historical = ts.loc[ts.index >= (ts.index[-1] - pd.Timedelta(days=7))]
            plot_file = os.path.join(self.plot_dir, f"disk_{safe_node}_{safe_mount}_forecast.png")
            generate_disk_forecast_plot(
                historical=historical,
                forecast=forecast,
                threshold_pct=self.threshold_pct,
                current_time=ts.index[-1],
                current_pct=current_pct,
                node=node,
                mountpoint=mountpoint,
                hybrid_eta=hybrid_eta,
                severity=severity,
                horizon_days=self.horizon_days,
                plot_file=plot_file
            )
    
    def _format_result(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]], model_result: Dict[str, Any]) -> Dict[str, Any]:
        """Format result for disk forecasting."""
        entity, mountpoint, group, mount_col = item
        
        # Get node label - use data from model_result if available, otherwise prepare again
        # Always use raw_label if available to show original hostname (e.g., "host02 (192.168.10.82)")
        node = None
        if model_result:
            if 'raw_label' in model_result and model_result.get('raw_label'):
                # Recreate node label with raw_label to ensure correct display
                from core.utils import canonical_node_label
                entity = model_result.get('entity', entity)
                raw_label = model_result['raw_label']
                node = canonical_node_label(entity, with_ip=True, raw_label=raw_label)
            elif 'node' in model_result and model_result.get('node'):
                node = model_result['node']
        
        # Fallback: prepare data to get node name
        if not node:
            try:
                data = self._prepare_data(item)
                node = data.get('node')
            except Exception:
                pass
        
        # Final fallback: use canonical_node_label directly from entity
        if not node or node == "unknown":
            from core.utils import canonical_node_label
            node = canonical_node_label(entity, with_ip=True)
            if not node or node == "unknown":
                # Last resort: use entity as-is
                node = str(entity) if entity else "unknown"
        
        # Get predictions - handle case where predictions might be None
        if predictions is None:
            # Fallback values if predictions failed
            current_pct = 0.0
            hybrid_eta = 9999.0
            severity = "OK"
            linear_eta = 9999.0
            prophet_eta = 9999.0
        else:
            current_pct = predictions.get('current_pct', 0.0)
            hybrid_eta = predictions.get('hybrid_eta', 9999.0)
            severity = predictions.get('severity', 'OK')
            linear_eta = predictions.get('linear_eta', 9999.0)
            prophet_eta = predictions.get('prophet_eta', 9999.0)
        
        # Get raw_label and entity from model_result for storage
        raw_label = model_result.get('raw_label') if model_result else None
        entity_val = model_result.get('entity', entity) if model_result else entity
        
        result = {
            "instance": node,
            "mountpoint": mountpoint,
            "current_%": round(current_pct, 2),
            "current": f"{current_pct:.2f}%",
            "days_to_90pct": round(hybrid_eta, 1),
            "ensemble_eta": round(hybrid_eta, 1),
            "linear_eta": round(linear_eta, 1),
            "prophet_eta": round(prophet_eta, 1),
            "alert": severity,
            "raw_label": raw_label,  # Include raw_label in result for manifest storage
            "entity": entity_val  # Include entity in result for manifest storage
        }
        
        # Extract split info for metrics collection
        split_info = (metrics or {}).get('split_info', {})
        
        return {
            'result': result,
            'key': self._build_manifest_key(item),
            'model': model_result.get('model') if model_result else None,  # Prophet model from model_result (not predictions)
            'forecast': predictions.get('forecast') if predictions else (model_result.get('forecast') if model_result else None),  # Forecast from predictions or model_result
            'needs_retrain': self._needs_retrain(item, 'training'),
            'metrics': metrics,
            'train_points': split_info.get('train_points'),
            'test_points': split_info.get('test_points'),
            'train_start': split_info.get('train_start'),
            'train_end': split_info.get('train_end'),
            'test_start': split_info.get('test_start'),
            'test_end': split_info.get('test_end'),
            'node': node,
            'mountpoint': mountpoint
        }


"""
I/O Network Crisis Processor - Modular Implementation

Processes I/O Network crisis prediction using modular components:
- algorithms/prophet.py for Prophet model
- training/backtest.py for backtesting
- visualization/metrics_formatter.py for formatting
- core/data_validator.py for data validation

Replaces _process_single_node_io_crisis and predict_io_and_network_crisis_with_backtest
"""

import pandas as pd
import numpy as np
import os
import warnings
import logging
from typing import Dict, Any, Optional
from sklearn.metrics import mean_absolute_error, mean_squared_error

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
from visualization.metrics_formatter import format_backtest_metrics
from core.data_validator import validate_training_data
from models.base_processor import BaseProcessor

# Import shared utilities
from core.utils import canonical_node_label, canonical_identity, build_io_net_key
from core.linear_trend import calculate_linear_eta, calculate_hybrid_eta, calculate_severity
from visualization.plot_generator import generate_crisis_backtest_plot, generate_crisis_forecast_plot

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

# Use lazy getters instead of direct imports
def log_verbose(msg, level=1):
    """Log verbose message using lazy import"""
    _get_log_verbose()(msg, level)

def log_debug(msg, level=1):
    """Log debug message using lazy import"""
    _get_log_debug()(msg, level)

# FORECAST_PLOTS_DIR will be accessed via _get_forecast_plots_dir() when needed
FORECAST_PLOTS_DIR = None  # Will be set lazily


class IONetworkCrisisProcessor(BaseProcessor):
    """
    Processor for I/O Network crisis prediction.
    
    Handles:
    - DISK_IO_WAIT (disk I/O wait time)
    - NET_TX_BW (network transmit bandwidth)
    - Prophet-based forecasting
    - Linear + Prophet hybrid ETA calculation
    - Crisis detection (threshold-based)
    """
    
    def __init__(
        self,
        thresholds: Dict[str, float],
        units: Dict[str, str],
        test_days: int = 7,
        horizon_days: int = 7,
        plot_dir: Optional[str] = None,
        force_retrain: bool = False,
        retrain_all: bool = False,
        **kwargs
    ):
        """
        Initialize I/O Network crisis processor.
        
        Args:
            thresholds: Dict mapping signal names to threshold values
            units: Dict mapping signal names to unit types ('ratio' or 'bytes/sec')
            test_days: Number of days for backtesting
            horizon_days: Forecast horizon in days
            plot_dir: Directory for plots
            force_retrain: Force full retraining
            retrain_all: Retrain all models
            **kwargs: Additional args for BaseProcessor
        """
        super().__init__(**kwargs)
        self.thresholds = thresholds
        self.units = units
        self.test_days = test_days
        self.horizon_days = horizon_days
        self.plot_dir = plot_dir or _get_forecast_plots_dir()
        self.force_retrain = force_retrain
        self.retrain_all = retrain_all
        os.makedirs(self.plot_dir, exist_ok=True)
    
    def _prepare_data(self, item: Any) -> Dict[str, Any]:
        """
        Prepare data for processing.
        
        Item structure: (inst, group, name)
        - inst: Instance identifier
        - group: DataFrame with timestamp, value columns
        - name: Signal name ('DISK_IO_WAIT' or 'NET_TX_BW')
        """
        inst, group, name = item
        
        # Suppress warnings in parallel workers
        warnings.simplefilter("ignore")
        try:
            logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
            logging.getLogger("prophet").setLevel(logging.WARNING)
        except:
            pass
        
        # Get raw_label if available (for correct hostname display)
        raw_label = None
        if 'raw_instance' in group.columns and not group['raw_instance'].dropna().empty:
            raw_label = group['raw_instance'].dropna().iloc[-1]
        elif 'instance' in group.columns and not group['instance'].dropna().empty:
            raw_label = group['instance'].dropna().iloc[-1]
        
        node = canonical_node_label(inst, with_ip=True, raw_label=raw_label)
        if not node or node == "unknown":
            # Fallback: use inst directly if canonical_node_label fails
            node = str(inst) if inst else "unknown"
        entity = canonical_identity(inst)
        ts = group.set_index('timestamp')['value'].sort_index()
        
        # Train/test split
        test_cutoff = ts.index[-1] - pd.Timedelta(days=self.test_days)
        train = ts[ts.index <= test_cutoff]
        test = ts[ts.index > test_cutoff]
        
        current = ts.iloc[-1]
        threshold = self.thresholds[name]
        
        return {
            'node': node,
            'entity': entity,
            'name': name,
            'ts': ts,
            'train': train,
            'test': test,
            'current': current,
            'threshold': threshold,
            'inst': inst
        }
    
    def _validate_data(self, data: Dict[str, Any], mode: str) -> Dict[str, Any]:
        """Validate data quality."""
        train = data['train']
        test = data['test']
        
        # Basic validation
        if len(train) < 50 or len(test) < 10:
            return {
                'is_valid': False,
                'errors': [f"Insufficient train/test data (train: {len(train)}, test: {len(test)})"],
                'warnings': []
            }
        
        if len(data['ts']) < 100:
            return {
                'is_valid': False,
                'errors': [f"Insufficient data ({len(data['ts'])} points, need 100+)"],
                'warnings': []
            }
        
        # Use data validator for more detailed checks
        train_pdf = train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
        validation = validate_training_data(train_pdf, min_data_points=50, mode=mode)
        
        return validation
    
    def _needs_retrain(self, item: Any, mode: str) -> bool:
        """Check if item needs retraining."""
        if self.forecast_mode and mode == 'forecast':
            return False  # Forecast mode uses minimal updates, not full retrain
        
        if self.force_retrain:
            return True
        
        if self.retrain_all:
            return True
        
        # Check retrain targets
        inst, group, name = item
        entity = canonical_identity(inst)
        key = self._build_manifest_key(item)
        
        if self.retrain_targets:
            # Check various matching patterns
            if entity in self.retrain_targets or key in self.retrain_targets:
                return True
            
            node = canonical_node_label(inst, with_ip=True)
            node_base = node.split('(')[0].strip() if '(' in node else node
            node_base_canon = canonical_identity(node_base)
            
            if node_base_canon in self.retrain_targets:
                return True
        
        return False
    
    def _has_cached_model(self, item: Any) -> bool:
        """Check if cached model exists."""
        key = self._build_manifest_key(item)
        return key in self.manifest and self.manifest[key].get('model') is not None
    
    def _train(self, item: Any, data: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
        """Train Prophet model."""
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet not available")
        
        train = data['train']
        name = data['name']
        
        # Prepare Prophet dataframe
        pdf = train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
        
        # Create model
        if self.forecast_mode and self._has_cached_model(item):
            # Minimal update: use recent 7 days
            recent_train = train.loc[train.index >= (train.index[-1] - pd.Timedelta(days=7))]
            if len(recent_train) >= 50:
                pdf = recent_train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
                log_verbose(f"  ✓ Using cached model with minimal update (last 7 days): {node} | {name}", level=2)
                model = create_prophet_model(
                    daily_seasonality=True,
                    weekly_seasonality=True,
                    changepoint_prior_scale=0.2,
                    n_changepoints=10
                )
            else:
                log_verbose(f"  ✓ Using cached model with minimal update (recent data): {node} | {name}", level=2)
                model = create_prophet_model(
                    daily_seasonality=True,
                    weekly_seasonality=True,
                    changepoint_prior_scale=0.2,
                    n_changepoints=15
                )
        else:
            # Full training
            model = create_prophet_model(
                daily_seasonality=True,
                weekly_seasonality=True,
                changepoint_prior_scale=0.2,
                n_changepoints=15
            )
        
        # Add monthly seasonality if sufficient data
        if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
            add_monthly_seasonality_to_prophet(model)
        
        # Fit model
        fit_prophet(model, pdf)
        
        result = {
            'model': model,
            'trained': True
        }
        
        # Add timestamp
        result = self._update_timestamp(result)
        
        return result
    
    def _load_cached(self, item: Any) -> Optional[Dict[str, Any]]:
        """Load cached model."""
        key = self._build_manifest_key(item)
        if key in self.manifest:
            model = self.manifest[key].get('model')
            if model is not None:
                return {
                    'model': model,
                    'trained': False
                }
        return None
    
    def _update_forecast(self, item: Any, cached: Dict[str, Any], data: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
        """Update model in forecast mode (minimal update)."""
        # Use recent 7 days for minimal update
        train = data['train']
        recent_train = train.loc[train.index >= (train.index[-1] - pd.Timedelta(days=7))]
        
        if len(recent_train) >= 50:
            pdf = recent_train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
            model = create_prophet_model(
                daily_seasonality=True,
                weekly_seasonality=True,
                changepoint_prior_scale=0.2,
                n_changepoints=10
            )
            if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
                add_monthly_seasonality_to_prophet(model)
            fit_prophet(model, pdf)
            result = {
                'model': model,
                'trained': True
            }
            # Add timestamp
            result = self._update_timestamp(result)
            return result
        else:
            return cached  # Use cached if not enough recent data
    
    def _predict(self, item: Any, model_result: Dict[str, Any], data: Dict[str, Any], mode: str) -> Optional[Dict[str, Any]]:
        """Generate predictions."""
        model = model_result['model']
        train = data['train']
        ts = data['ts']
        
        # Calculate periods needed for forecast
        if len(train) > 1:
            step_minutes = (train.index[1] - train.index[0]).total_seconds() / 60
            periods = int((self.test_days + self.horizon_days) * 24 * 60 / step_minutes)
        else:
            periods = (self.test_days + self.horizon_days) * 1440  # Default to 1-minute steps
        
        # Generate forecast
        future = make_future_dataframe_prophet(model, periods=periods, freq='min')
        forecast = predict_prophet(model, future)
        
        # Calculate linear ETA using shared module
        current = data['current']
        threshold = data['threshold']
        name = data['name']
        linear_eta = calculate_linear_eta(
            train,
            current,
            threshold,
            unit_type=self.units[name],
            days_window=7
        )
        
        # Calculate Prophet ETA
        future_pred = forecast[forecast['ds'] > ts.index[-1]]
        crisis = future_pred[future_pred['yhat'] >= threshold]
        prophet_eta = max(0.0, (crisis.iloc[0]['ds'] - pd.Timestamp.now()).total_seconds() / 86400) if not crisis.empty else 9999.0
        
        # Hybrid ETA using shared module
        hybrid_eta = calculate_hybrid_eta(linear_eta, prophet_eta)
        
        # Severity using shared module
        severity = calculate_severity(hybrid_eta)
        
        return {
            'forecast': forecast,
            'linear_eta': linear_eta,
            'prophet_eta': prophet_eta,
            'hybrid_eta': hybrid_eta,
            'severity': severity
        }
    
    def _backtest(self, item: Any, model_result: Dict[str, Any], data: Dict[str, Any], predictions: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Calculate backtest metrics for both Linear and Prophet models."""
        test = data['test']
        train = data['train']
        forecast = predictions['forecast']
        name = data['name']
        
        # Prophet backtest - align forecast with test data
        test_forecast = forecast.set_index('ds').reindex(test.index, method='nearest')
        test_pred_prophet = test_forecast['yhat']
        
        # Align and filter NaN for Prophet
        aligned_test, aligned_pred_prophet = test.align(test_pred_prophet, join='inner')
        valid_mask_prophet = ~(aligned_test.isna() | aligned_pred_prophet.isna())
        
        prophet_mae = None
        prophet_rmse = None
        prophet_mape = None
        prophet_confidence = None
        
        if valid_mask_prophet.sum() > 0:
            test_valid = pd.to_numeric(aligned_test[valid_mask_prophet], errors='coerce')
            pred_valid = pd.to_numeric(aligned_pred_prophet[valid_mask_prophet], errors='coerce')
            final_mask = ~(test_valid.isna() | pred_valid.isna())
            
            if final_mask.sum() > 0:
                test_final = test_valid[final_mask]
                pred_final = pred_valid[final_mask]
                
                # Calculate Prophet metrics
                prophet_mae = mean_absolute_error(test_final, pred_final)
                prophet_rmse = np.sqrt(mean_squared_error(test_final, pred_final))
                prophet_mape = calculate_smape(test_final, pred_final)
                prophet_confidence = calculate_model_confidence(prophet_mae, prophet_mape if not pd.isna(prophet_mape) else np.nan, signal_name=name)
        
        # Linear backtest - calculate linear trend from training data and project to test
        linear_mae = None
        linear_rmse = None
        linear_mape = None
        linear_confidence = None
        
        if len(train) > 1 and len(test) > 0:
            # Calculate linear trend from last 7 days of training data (same logic as calculate_linear_eta)
            train_last_7d = train.loc[train.index >= (train.index[-1] - pd.Timedelta(days=7))]
            if len(train_last_7d) > 1:
                # Calculate trend per step (same as calculate_linear_eta)
                trend_per_step = train_last_7d.diff().mean()
                
                # Project linear trend to test period
                base_value = train.iloc[-1]
                # Calculate time differences in the same units as the data (preserve step size)
                step_size = (train.index[1] - train.index[0]).total_seconds() / 60 if len(train) > 1 else 1  # minutes
                time_diffs_steps = (test.index - train.index[-1]).total_seconds() / (step_size * 60) if step_size > 0 else 0  # in data steps
                linear_pred = pd.Series(base_value + time_diffs_steps * trend_per_step, index=test.index)
                
                # Align and filter NaN for Linear
                aligned_test_linear, aligned_pred_linear = test.align(linear_pred, join='inner')
                valid_mask_linear = ~(aligned_test_linear.isna() | aligned_pred_linear.isna())
                
                if valid_mask_linear.sum() > 0:
                    test_linear = pd.to_numeric(aligned_test_linear[valid_mask_linear], errors='coerce')
                    pred_linear = pd.to_numeric(aligned_pred_linear[valid_mask_linear], errors='coerce')
                    final_mask_linear = ~(test_linear.isna() | pred_linear.isna())
                    
                    if final_mask_linear.sum() > 0:
                        test_linear_final = test_linear[final_mask_linear]
                        pred_linear_final = pred_linear[final_mask_linear]
                        
                        # Calculate Linear metrics
                        linear_mae = mean_absolute_error(test_linear_final, pred_linear_final)
                        linear_rmse = np.sqrt(mean_squared_error(test_linear_final, pred_linear_final))
                        linear_mape = calculate_smape(test_linear_final, pred_linear_final)
                        linear_confidence = calculate_model_confidence(linear_mae, linear_mape if not pd.isna(linear_mape) else np.nan, signal_name=name)
        
        # Ensemble metrics (use Prophet as primary, Linear as fallback)
        ensemble_mae = prophet_mae if prophet_mae is not None else linear_mae
        ensemble_rmse = prophet_rmse if prophet_rmse is not None else linear_rmse
        ensemble_mape = prophet_mape if prophet_mape is not None else linear_mape
        ensemble_confidence = prophet_confidence if prophet_confidence is not None else linear_confidence
        
        # Calculate train/test split info for display
        train_fraction = len(train) / (len(train) + len(test)) if (len(train) + len(test)) > 0 else 0.8
        split_info = {
            'train_fraction': train_fraction,
            'train_points': len(train),
            'test_points': len(test),
            'train_start': train.index[0].strftime('%Y-%m-%d') if len(train) > 0 else 'N/A',
            'train_end': train.index[-1].strftime('%Y-%m-%d') if len(train) > 0 else 'N/A',
            'test_start': test.index[0].strftime('%Y-%m-%d') if len(test) > 0 else 'N/A',
            'test_end': test.index[-1].strftime('%Y-%m-%d') if len(test) > 0 else 'N/A'
        }
        
        return {
            'mae': ensemble_mae,  # Ensemble MAE (for backward compatibility)
            'rmse': ensemble_rmse,  # Ensemble RMSE
            'mape': ensemble_mape,  # Ensemble MAPE
            'confidence': ensemble_confidence,  # Ensemble confidence
            'linear_mae': linear_mae,
            'linear_rmse': linear_rmse,
            'linear_mape': linear_mape,
            'linear_confidence': linear_confidence,
            'prophet_mae': prophet_mae,
            'prophet_rmse': prophet_rmse,
            'prophet_mape': prophet_mape,
            'prophet_confidence': prophet_confidence,
            'ensemble_mae': ensemble_mae,
            'ensemble_rmse': ensemble_rmse,
            'ensemble_mape': ensemble_mape,
            'ensemble_confidence': ensemble_confidence,
            'split_info': split_info  # Add split info for display
        }
    
    def _plot(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]]) -> None:
        """Generate plots using shared plot generator."""
        inst, group, name = item
        data = self._prepare_data(item)
        node = data['node']
        train = data['train']
        test = data['test']
        ts = data['ts']
        threshold = data['threshold']
        forecast = predictions['forecast']
        hybrid_eta = predictions['hybrid_eta']
        severity = predictions['severity']
        
        from core.utils import sanitize_node_name
        safe_node = sanitize_node_name(node)
        
        # Backtest plot - only if explicitly enabled via --plot flag
        should_save_backtest = (self.enable_backtest_plots if self.enable_backtest_plots is not None else False) and self.enable_plots
        
        if should_save_backtest:
            # Debug: log plot generation
            log_verbose(f"  Generating backtest plot for {node} | {name} (enable_backtest_plots={self.enable_backtest_plots}, enable_plots={self.enable_plots})", level=2)
            test_cutoff = ts.index[-1] - pd.Timedelta(days=self.test_days)
            plot_file = os.path.join(self.plot_dir, f"{safe_node}_{name.lower().replace(' ', '_')}_crisis_backtest.png")
            generate_crisis_backtest_plot(
                train=train,
                test=test,
                forecast=forecast,
                threshold=threshold,
                test_cutoff=test_cutoff,
                node=node,
                signal_name=name.replace('_', ' '),
                mae=metrics.get('mae') if metrics else None,
                rmse=metrics.get('rmse') if metrics else None,
                hybrid_eta=hybrid_eta,
                severity=severity,
                plot_file=plot_file
            )
        
        # Forecast plot - only if explicitly enabled via --plot flag
        should_save_forecast = (self.enable_forecast_plots if self.enable_forecast_plots is not None else False) and self.enable_plots
        
        if should_save_forecast:
            # Debug: log plot generation
            log_verbose(f"  Generating forecast plot for {node} | {name} (enable_forecast_plots={self.enable_forecast_plots}, enable_plots={self.enable_plots})", level=2)
            historical = ts.loc[ts.index >= (ts.index[-1] - pd.Timedelta(hours=24))]
            plot_file = os.path.join(self.plot_dir, f"{safe_node}_{name.lower().replace(' ', '_')}_crisis_forecast.png")
            generate_crisis_forecast_plot(
                historical=historical,
                forecast=forecast,
                threshold=threshold,
                current_time=ts.index[-1],
                current_value=data['current'],
                node=node,
                signal_name=name.replace('_', ' '),
                hybrid_eta=hybrid_eta,
                severity=severity,
                horizon_days=self.horizon_days,
                plot_file=plot_file
            )
    
    def _format_result(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]], model_result: Dict[str, Any]) -> Dict[str, Any]:
        """Format final result."""
        inst, group, name = item
        data = self._prepare_data(item)
        node = data['node']
        entity = data['entity']
        current = data['current']
        hybrid_eta = predictions['hybrid_eta']
        severity = predictions['severity']
        
        # Build result dict
        result = None
        if hybrid_eta < 30:
            result = {
                "node": node,
                "signal": name.replace("_", " "),
                "current": f"{current*100:.2f}%" if self.units[name] == "ratio" else f"{current/1e9:.2f} GB/s",
                "mae": round(metrics['mae'], 6) if metrics and not pd.isna(metrics.get('mae')) else np.nan,
                "hybrid_eta_days": round(hybrid_eta, 1),
                "severity": severity
            }
        
        # Format backtest metrics if requested (show_backtest=True OR in training mode)
        if (self.show_backtest or self.force_retrain) and metrics:
            current_str = f"{current*100:.2f}%" if self.units[name] == "ratio" else f"{current/1e9:.3f} GB/s"
            signal_name = name.replace('_', ' ')
            
            # Get split info from metrics (from _backtest) if available, otherwise use data
            split_info = metrics.get('split_info', {})
            if split_info:
                train_start = split_info.get('train_start', 'N/A')
                train_end = split_info.get('train_end', 'N/A')
                train_points = split_info.get('train_points', 0)
                test_start = split_info.get('test_start', 'N/A')
                test_end = split_info.get('test_end', 'N/A')
                test_points = split_info.get('test_points', 0)
            else:
                # Fallback to data if split_info not available
                if len(data['train']) > 0 and len(data['test']) > 0:
                    train_start = data['train'].index[0].strftime('%Y-%m-%d')
                    train_end = data['train'].index[-1].strftime('%Y-%m-%d')
                    train_points = len(data['train'])
                    test_start = data['test'].index[0].strftime('%Y-%m-%d')
                    test_end = data['test'].index[-1].strftime('%Y-%m-%d')
                    test_points = len(data['test'])
                else:
                    # No train/test data available
                    train_start = 'N/A'
                    train_end = 'N/A'
                    train_points = 0
                    test_start = 'N/A'
                    test_end = 'N/A'
                    test_points = 0
            
            # Pass all separate metrics (Linear, Prophet, Ensemble) to formatter
            format_backtest_metrics(
                metrics={
                    'current_value': current_str,
                    # Ensemble metrics (for backward compatibility)
                    'mae': metrics.get('ensemble_mae', metrics.get('mae', np.nan)),
                    'rmse': metrics.get('ensemble_rmse', metrics.get('rmse', np.nan)),
                    'mape': metrics.get('ensemble_mape', metrics.get('mape', np.nan)),
                    'confidence': metrics.get('ensemble_confidence', metrics.get('confidence', 10)),
                    # Separate Linear metrics
                    'linear_mae': metrics.get('linear_mae', None),
                    'linear_rmse': metrics.get('linear_rmse', None),
                    'linear_mape': metrics.get('linear_mape', None),
                    'linear_confidence': metrics.get('linear_confidence', None),
                    # Separate Prophet metrics
                    'prophet_mae': metrics.get('prophet_mae', None),
                    'prophet_rmse': metrics.get('prophet_rmse', None),
                    'prophet_mape': metrics.get('prophet_mape', None),
                    'prophet_confidence': metrics.get('prophet_confidence', None),
                    'linear_eta': predictions.get('linear_eta', 9999.0),
                    'prophet_eta': predictions.get('prophet_eta', 9999.0),
                    'hybrid_eta': hybrid_eta,
                    'severity': severity,
                    'train_start': train_start,
                    'train_end': train_end,
                    'train_points': train_points,
                    'test_start': test_start,
                    'test_end': test_end,
                    'test_points': test_points
                },
                context={'node': node, 'signal': signal_name},
                format_type='io_network'
            )
        
        key = self._build_manifest_key(item)
        
        result_dict = {
            'result': result,
            'key': key,
            'model': model_result['model'] if model_result.get('trained') else None,
            'needs_retrain': self._needs_retrain(item, 'training'),
            'metrics': metrics,
            'node': node,
            'signal': name.replace('_', ' ')
        }
        
        # Include last_update timestamp if present in model_result
        if 'last_update' in model_result:
            result_dict['last_update'] = model_result['last_update']
        
        return result_dict
    
    def _handle_invalid_data(self, item: Any, validation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handle invalid data case - return None to skip this item (matches disk processor)."""
        inst, group, name = item
        node = canonical_node_label(inst, with_ip=True)
        errors = validation.get('errors', [])
        # Always print validation errors so user can see what's wrong
        error_msg = ', '.join(errors) if errors else 'Unknown validation error'
        print(f"  ⚠ Skipping {node} | {name}: {error_msg}")
        log_verbose(f"  Skipping {node} | {name}: {error_msg}", level=2)
        # Return None to indicate this item should be skipped
        # The orchestrator will wrap this as {'success': True, 'result': None}
        # and the caller should check for None and skip
        return None
    
    def _build_manifest_key(self, item: Any) -> str:
        """Build manifest key for item."""
        inst, group, name = item
        entity = canonical_identity(inst)
        return f"{build_io_net_key(entity, name)}_backtest"


"""
Base Processor - Template Method Pattern

Base class for all model processors.
Defines the processing flow, delegates specifics to subclasses.

Extracted from working --training --parallel code patterns.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import pandas as pd

# Lazy import for logging
def _get_log_verbose():
    """Lazy import of log_verbose from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'log_verbose', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

def log_verbose(msg, level=1):
    """Log verbose message using lazy import"""
    _get_log_verbose()(msg, level)


class BaseProcessor(ABC):
    """
    Base class for all model processors.
    Uses template method pattern to define processing flow.
    """
    
    def __init__(
        self,
        manifest: Optional[Dict] = None,
        retrain_targets: Optional[set] = None,
        forecast_mode: bool = False,
        enable_plots: bool = True,
        show_backtest: bool = False,
        dump_csv_dir: Optional[str] = None,
        enable_forecast_plots: Optional[bool] = None,
        enable_backtest_plots: Optional[bool] = None,
        **kwargs
    ):
        """
        Initialize processor.
        
        Args:
            manifest: Model manifest dictionary
            retrain_targets: Set of targets to retrain
            forecast_mode: Whether in forecast mode (minimal updates)
            enable_plots: Master flag for plot generation
            show_backtest: Whether to show backtest metrics
            dump_csv_dir: Directory to dump CSV files
            enable_forecast_plots: Override for forecast plots
            enable_backtest_plots: Override for backtest plots
        """
        self.manifest = manifest or {}
        self.retrain_targets = retrain_targets or set()
        self.forecast_mode = forecast_mode
        self.enable_plots = enable_plots
        self.show_backtest = show_backtest
        self.dump_csv_dir = dump_csv_dir
        self.enable_forecast_plots = enable_forecast_plots
        self.enable_backtest_plots = enable_backtest_plots
    
    def process(
        self,
        item: Any,
        mode: str = 'training'
    ) -> Dict[str, Any]:
        """
        Template method - defines the processing flow.
        
        Args:
            item: Item to process (structure depends on processor type)
            mode: 'training' or 'forecast'
        
        Returns:
            dict with processing results
        """
        # 1. Prepare and validate data
        try:
            data = self._prepare_data(item)
        except Exception as e:
            # Log preparation errors
            import traceback
            print(f"  ✗ Error preparing data: {e}")
            log_verbose(f"  Error preparing data: {traceback.format_exc()}", level=2)
            return None
        
        validation = self._validate_data(data, mode)
        if not validation.get('is_valid', True):
            return self._handle_invalid_data(item, validation)
        
        # 2. Check if retraining needed
        needs_retrain = self._needs_retrain(item, mode)
        
        # 3. Load cached model or train new
        try:
            if needs_retrain or not self._has_cached_model(item):
                model_result = self._train(item, data, validation)
            else:
                model_result = self._load_cached(item)
            
            if model_result is None:
                print(f"  ⚠ Model result is None after train/load")
                return None
            
            # 4. Forecast mode: Use cached model directly (no updates)
            # --forecast is pure prediction mode - fast and suitable for realtime use
            # Model updates are handled by --delta-training command
            # Note: If cached forecast is stale, anomaly detection may be less accurate,
            # but this keeps --forecast fast for frequent runs
            # For fresh predictions, run --delta-training first
            
            # 5. Generate predictions
            predictions = self._predict(item, model_result, data, mode)
            
            if predictions is None:
                print(f"  ⚠ Predictions is None after _predict")
                return None
            
            # 6. Calculate backtest if requested
            metrics = None
            if (mode == 'training' or self.show_backtest) and predictions:
                metrics = self._backtest(item, model_result, data, predictions)
            
            # 7. Generate plots if enabled
            if self.enable_plots and predictions:
                # Debug: log when plots should be generated
                if hasattr(self, 'enable_forecast_plots') or hasattr(self, 'enable_backtest_plots'):
                    log_verbose(f"  Plot generation enabled (enable_plots={self.enable_plots}, enable_forecast_plots={getattr(self, 'enable_forecast_plots', None)}, enable_backtest_plots={getattr(self, 'enable_backtest_plots', None)})", level=2)
                self._plot(item, predictions, metrics)
            else:
                # Log reason for skipping plots
                if not self.enable_plots:
                    log_verbose(f"  Plots skipped (enable_plots={self.enable_plots})", level=2)
                elif not predictions:
                    log_verbose(f"  Plots skipped (predictions is None or empty)", level=2)
            
            # 8. Format result
            return self._format_result(item, predictions, metrics, model_result)
        except Exception as e:
            # Log any errors during processing
            import traceback
            # Handle different item structures: disk (4 values) vs io_network (3 values)
            if isinstance(item, tuple):
                if len(item) == 4:
                    entity, mountpoint, _, _ = item
                    item_str = f"{entity}|{mountpoint}"
                elif len(item) == 3:
                    inst, _, name = item
                    item_str = f"{inst}|{name}"
                else:
                    item_str = str(item[0]) if len(item) > 0 else str(item)
            else:
                item_str = str(item)
            print(f"  ✗ Error processing {item_str}: {e}")
            import traceback
            print(f"    Traceback: {traceback.format_exc()}")
            return None
    
    # Abstract methods - must be implemented by subclasses
    @abstractmethod
    def _prepare_data(self, item: Any) -> Dict[str, Any]:
        """Prepare data for processing."""
        raise NotImplementedError
    
    @abstractmethod
    def _validate_data(self, data: Dict[str, Any], mode: str) -> Dict[str, Any]:
        """Validate data quality."""
        raise NotImplementedError
    
    @abstractmethod
    def _needs_retrain(self, item: Any, mode: str) -> bool:
        """Check if item needs retraining."""
        raise NotImplementedError
    
    @abstractmethod
    def _has_cached_model(self, item: Any) -> bool:
        """Check if cached model exists."""
        raise NotImplementedError
    
    @abstractmethod
    def _train(self, item: Any, data: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
        """Train model for item."""
        raise NotImplementedError
    
    @abstractmethod
    def _load_cached(self, item: Any) -> Optional[Dict[str, Any]]:
        """Load cached model."""
        raise NotImplementedError
    
    @abstractmethod
    def _update_forecast(self, item: Any, cached: Dict[str, Any], data: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
        """Update model in forecast mode (minimal update)."""
        raise NotImplementedError
    
    @abstractmethod
    def _predict(self, item: Any, model_result: Dict[str, Any], data: Dict[str, Any], mode: str) -> Optional[Dict[str, Any]]:
        """Generate predictions."""
        raise NotImplementedError
    
    @abstractmethod
    def _backtest(self, item: Any, model_result: Dict[str, Any], data: Dict[str, Any], predictions: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Calculate backtest metrics."""
        raise NotImplementedError
    
    @abstractmethod
    def _plot(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]]) -> None:
        """Generate plots."""
        raise NotImplementedError
    
    @abstractmethod
    def _format_result(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]], model_result: Dict[str, Any]) -> Dict[str, Any]:
        """Format final result."""
        raise NotImplementedError
    
    @abstractmethod
    def _handle_invalid_data(self, item: Any, validation: Dict[str, Any]) -> Dict[str, Any]:
        """Handle invalid data case."""
        raise NotImplementedError
    
    # Utility methods (can be overridden by subclasses)
    def _build_manifest_key(self, item: Any) -> str:
        """Build manifest key for item."""
        # Default implementation - subclasses should override
        return str(item)
    
    def _is_in_retrain_targets(self, item: Any) -> bool:
        """Check if item is in retrain targets."""
        # Default implementation - subclasses should override
        return False
    
    def _should_update_model(
        self,
        model_result: Dict[str, Any],
        update_frequency_days: float,
        force_update: bool = False
    ) -> bool:
        """
        Check if model should be updated based on timestamp.
        
        Args:
            model_result: Model result dictionary (from manifest or _load_cached)
            update_frequency_days: Update frequency in days (from config)
            force_update: If True, always update regardless of timestamp
        
        Returns:
            True if model should be updated, False otherwise
        """
        if force_update:
            return True
        
        if not model_result:
            return True  # No model, need to create
        
        last_update = model_result.get('last_update')
        
        if not last_update:
            # No timestamp - check global setting
            try:
                from core.model_config import get_global_setting, load_model_config
                config = load_model_config()
                update_models_without_timestamp = get_global_setting('delta_training.update_models_without_timestamp', config)
                return update_models_without_timestamp
            except Exception:
                # If config loading fails, default to updating models without timestamp
                return True
        
        try:
            import pandas as pd
            last_update_dt = pd.to_datetime(last_update)
            age_days = (pd.Timestamp.now() - last_update_dt).total_seconds() / 86400
            
            return age_days >= update_frequency_days
        except Exception:
            # Invalid timestamp - treat as stale
            return True
    
    def _update_timestamp(self, model_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Update the last_update timestamp in model result.
        
        Args:
            model_result: Model result dictionary
        
        Returns:
            Updated model result with last_update timestamp
        """
        import pandas as pd
        model_result['last_update'] = pd.Timestamp.now().isoformat()
        return model_result


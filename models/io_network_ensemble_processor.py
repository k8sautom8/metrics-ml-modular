"""
I/O Network Ensemble Processor - Modular Implementation

Processes I/O Network ensemble forecasting using modular components:
- training/ensemble_wrapper.py for ensemble model training
- training/backtest.py for backtesting
- visualization/metrics_formatter.py for formatting
- core/data_validator.py for data validation

Replaces _process_single_node_io_ensemble and part of predict_io_and_network_ensemble
"""

import pandas as pd
import numpy as np
import os
import warnings
import logging
from typing import Dict, Any, Optional

# Suppress warnings in worker processes
warnings.simplefilter("ignore")
try:
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
except:
    pass

# Import modular components
from training.ensemble_wrapper import build_ensemble_forecast_model
from visualization.metrics_formatter import format_backtest_metrics
from core.data_validator import validate_training_data
from models.base_processor import BaseProcessor

# Import shared utilities
from core.utils import canonical_node_label, canonical_identity, build_io_net_key
from core.model_config import get_anomaly_setting
from core.config import SHOW_ALL_ANOMALIES

# Lazy imports to avoid circular dependencies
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

def _get_format_anomaly_description():
    """Lazy import of format_anomaly_description from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'format_anomaly_description', None)
    except (ImportError, AttributeError):
        return None

def _get_instance_alias_map():
    """Lazy import of INSTANCE_ALIAS_MAP from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'INSTANCE_ALIAS_MAP', {})
    except (ImportError, AttributeError):
        return {}

def _get_lstm_available():
    """Lazy import of LSTM_AVAILABLE from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'LSTM_AVAILABLE', False)
    except (ImportError, AttributeError):
        return False

def _get_lightgbm_enabled():
    """Lazy import of LIGHTGBM_ENABLED from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'LIGHTGBM_ENABLED', False)
    except (ImportError, AttributeError):
        return False

# Use lazy getters
def log_verbose(msg, level=1):
    """Log verbose message using lazy import"""
    _get_log_verbose()(msg, level)

def log_debug(msg, level=1):
    """Log debug message using lazy import"""
    _get_log_debug()(msg, level)


class IONetworkEnsembleProcessor(BaseProcessor):
    """
    Processor for I/O Network ensemble forecasting.
    
    Handles:
    - DISK_IO_WAIT (disk I/O wait time)
    - NET_TX_BW (network transmit bandwidth)
    - Ensemble forecasting (Prophet + ARIMA + LSTM + LightGBM)
    - Crisis detection (threshold-based)
    - Anomaly detection (statistical deviation analysis)
    - Comprehensive backtesting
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
        df_host_cpu: Optional[pd.DataFrame] = None,
        df_host_mem: Optional[pd.DataFrame] = None,
        df_pod_cpu: Optional[pd.DataFrame] = None,
        df_pod_mem: Optional[pd.DataFrame] = None,
        io_net_dataframes: Optional[Dict[str, pd.DataFrame]] = None,
        unified_mode: bool = False,  # If True, processes all metrics together (unified model)
        **kwargs
    ):
        """
        Initialize I/O Network ensemble processor.
        
        Args:
            thresholds: Dict mapping signal names to threshold values
            units: Dict mapping signal names to unit types ('ratio' or 'bytes/sec')
            test_days: Number of days for backtesting
            horizon_days: Forecast horizon in days
            plot_dir: Directory for plots
            force_retrain: Force full retraining
            retrain_all: Retrain all models
            df_host_cpu: Host CPU dataframe (for features)
            df_host_mem: Host Memory dataframe (for features)
            df_pod_cpu: Pod CPU dataframe (for features)
            df_pod_mem: Pod Memory dataframe (for features)
            io_net_dataframes: Dict of I/O Network dataframes (for features)
            **kwargs: Additional args for BaseProcessor
        """
        super().__init__(**kwargs)
        self.thresholds = thresholds
        self.units = units
        self.test_days = test_days
        self.horizon_days = horizon_days
        self.plot_dir = plot_dir or os.path.join(os.getcwd(), 'forecast_plots')
        self.force_retrain = force_retrain
        self.retrain_all = retrain_all
        self.df_host_cpu = df_host_cpu
        self.df_host_mem = df_host_mem
        self.df_pod_cpu = df_pod_cpu
        self.df_pod_mem = df_pod_mem
        self.io_net_dataframes = io_net_dataframes or {}
        self.unified_mode = unified_mode  # If True, process all metrics together
        os.makedirs(self.plot_dir, exist_ok=True)
    
    def _prepare_data(self, item: Any) -> Dict[str, Any]:
        """
        Prepare data for processing.
        
        Item structure depends on mode:
        - Per-signal mode: (instance, group, res)
          - instance: Instance identifier (canonical or raw)
          - group: DataFrame with timestamp, value columns for ONE signal
          - res: Resource configuration dict with name, query, threshold, unit
        - Unified mode: (entity, df_host_cpu_node, df_host_mem_node, df_pod_cpu_node, 
                        df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node)
          - entity: Canonical entity identifier
          - df_*_node: DataFrames with timestamp, value columns for each metric
        """
        if self.unified_mode:
            # Unified mode: process all metrics together
            return self._prepare_data_unified(item)
        else:
            # Per-signal mode: process one signal at a time
            return self._prepare_data_per_signal(item)
    
    def _prepare_data_per_signal(self, item: Any) -> Dict[str, Any]:
        """
        Prepare data for per-signal processing.
        
        Item structure: (instance, group, res)
        """
        instance, group, res = item
        
        # Suppress warnings in parallel workers
        warnings.simplefilter("ignore")
        try:
            logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
            logging.getLogger("prophet").setLevel(logging.WARNING)
        except:
            pass
        
        node = canonical_node_label(instance, with_ip=True)
        if not node or node == "unknown":
            node = str(instance) if instance else "unknown"
        entity = canonical_identity(instance)
        ts = group.set_index('timestamp')['value'].sort_index()
        
        if len(ts) < 200:
            raise ValueError(f"Insufficient data ({len(ts)} points, need 200+)")
        
        # In forecast mode, use ALL data (no train/test split) so forecasts include current time
        # In training mode, do train/test split for backtesting
        if self.forecast_mode:
            # Forecast mode: use all data, no split
            train_raw = ts
            current = ts.iloc[-1]
        else:
            # Training mode: do train/test split for backtesting
            cutoff = ts.index[-1] - pd.Timedelta(days=self.test_days)
            train_raw = ts[ts.index <= cutoff]
            current = ts.iloc[-1]  # Current is still the last point (for anomaly detection)
        
        if len(train_raw) < 100:
            raise ValueError(f"Insufficient training data ({len(train_raw)} points, need 100+)")
        
        train_df = train_raw.reset_index()
        train_df.columns = ['timestamp', 'value']
        
        # Extract Host/Pod metrics for this node/entity to use as features
        entity_col_h = 'entity' if self.df_host_cpu is not None and 'entity' in self.df_host_cpu.columns else 'instance'
        entity_col_p = 'entity' if self.df_pod_cpu is not None and 'entity' in self.df_pod_cpu.columns else 'instance'
        
        df_host_cpu_node = None
        df_host_mem_node = None
        df_pod_cpu_node = None
        df_pod_mem_node = None
        
        if self.df_host_cpu is not None:
            host_cpu_filtered = self.df_host_cpu[self.df_host_cpu[entity_col_h].apply(canonical_identity) == entity]
            if not host_cpu_filtered.empty:
                df_host_cpu_node = host_cpu_filtered[['timestamp', 'value']].copy()
                df_host_cpu_node.columns = ['timestamp', 'host_cpu']
        
        if self.df_host_mem is not None:
            host_mem_filtered = self.df_host_mem[self.df_host_mem[entity_col_h].apply(canonical_identity) == entity]
            if not host_mem_filtered.empty:
                df_host_mem_node = host_mem_filtered[['timestamp', 'value']].copy()
                df_host_mem_node.columns = ['timestamp', 'host_mem']
        
        if self.df_pod_cpu is not None:
            pod_cpu_filtered = self.df_pod_cpu[self.df_pod_cpu[entity_col_p].apply(canonical_identity) == entity]
            if not pod_cpu_filtered.empty:
                df_pod_cpu_node = pod_cpu_filtered[['timestamp', 'value']].copy()
                df_pod_cpu_node.columns = ['timestamp', 'pod_cpu']
        
        if self.df_pod_mem is not None:
            pod_mem_filtered = self.df_pod_mem[self.df_pod_mem[entity_col_p].apply(canonical_identity) == entity]
            if not pod_mem_filtered.empty:
                df_pod_mem_node = pod_mem_filtered[['timestamp', 'value']].copy()
                df_pod_mem_node.columns = ['timestamp', 'pod_mem']
        
        # Extract BOTH I/O/Network metrics for this node/entity to use as features
        # We extract both, and build_ensemble_forecast_model will exclude the target metric automatically
        df_disk_io_wait_node = None
        df_net_tx_bw_node = None
        
        if self.io_net_dataframes:
            entity_col_io = 'entity' if 'entity' in list(self.io_net_dataframes.values())[0].columns else 'instance'
            
            # Always extract DISK_IO_WAIT if available (will be excluded if it's the target)
            if 'DISK_IO_WAIT' in self.io_net_dataframes:
                disk_io_filtered = self.io_net_dataframes['DISK_IO_WAIT'][self.io_net_dataframes['DISK_IO_WAIT'][entity_col_io].apply(canonical_identity) == entity]
                if not disk_io_filtered.empty:
                    df_disk_io_wait_node = disk_io_filtered[['timestamp', 'value']].copy()
                    df_disk_io_wait_node.columns = ['timestamp', 'disk_io_wait']
            
            # Always extract NET_TX_BW if available (will be excluded if it's the target)
            if 'NET_TX_BW' in self.io_net_dataframes:
                net_tx_filtered = self.io_net_dataframes['NET_TX_BW'][self.io_net_dataframes['NET_TX_BW'][entity_col_io].apply(canonical_identity) == entity]
                if not net_tx_filtered.empty:
                    df_net_tx_bw_node = net_tx_filtered[['timestamp', 'value']].copy()
                    df_net_tx_bw_node.columns = ['timestamp', 'net_tx_bw']
        
        return {
            'node': node,
            'entity': entity,
            'instance': instance,
            'name': res['name'],
            'ts': ts,
            'train': train_raw,
            'train_df': train_df,
            'current': current,
            'threshold': res['threshold'],
            'unit': res['unit'],
            'df_host_cpu_node': df_host_cpu_node,
            'df_host_mem_node': df_host_mem_node,
            'df_pod_cpu_node': df_pod_cpu_node,
            'df_pod_mem_node': df_pod_mem_node,
            'df_disk_io_wait_node': df_disk_io_wait_node,
            'df_net_tx_bw_node': df_net_tx_bw_node
        }
    
    def _prepare_data_unified(self, item: Any) -> Dict[str, Any]:
        """
        Prepare data for unified correlated model processing.
        
        Item structure: (entity, df_host_cpu_node, df_host_mem_node, df_pod_cpu_node,
                         df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node)
        """
        entity, df_host_cpu_node, df_host_mem_node, df_pod_cpu_node, \
        df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node = item
        
        # Suppress warnings in parallel workers
        warnings.simplefilter("ignore")
        try:
            logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
            logging.getLogger("prophet").setLevel(logging.WARNING)
        except:
            pass
        
        node = canonical_node_label(entity, with_ip=True)
        if not node or node == "unknown":
            node = str(entity) if entity else "unknown"
        
        # Collect all available dataframes
        all_dataframes = {}
        if df_host_cpu_node is not None and not df_host_cpu_node.empty and 'timestamp' in df_host_cpu_node.columns and 'value' in df_host_cpu_node.columns:
            all_dataframes['host_cpu'] = df_host_cpu_node
        if df_host_mem_node is not None and not df_host_mem_node.empty and 'timestamp' in df_host_mem_node.columns and 'value' in df_host_mem_node.columns:
            all_dataframes['host_mem'] = df_host_mem_node
        if df_pod_cpu_node is not None and not df_pod_cpu_node.empty and 'timestamp' in df_pod_cpu_node.columns and 'value' in df_pod_cpu_node.columns:
            all_dataframes['pod_cpu'] = df_pod_cpu_node
        if df_pod_mem_node is not None and not df_pod_mem_node.empty and 'timestamp' in df_pod_mem_node.columns and 'value' in df_pod_mem_node.columns:
            all_dataframes['pod_mem'] = df_pod_mem_node
        if df_disk_io_wait_node is not None and not df_disk_io_wait_node.empty and 'timestamp' in df_disk_io_wait_node.columns and 'value' in df_disk_io_wait_node.columns:
            all_dataframes['disk_io_wait'] = df_disk_io_wait_node
        if df_net_tx_bw_node is not None and not df_net_tx_bw_node.empty and 'timestamp' in df_net_tx_bw_node.columns and 'value' in df_net_tx_bw_node.columns:
            all_dataframes['net_tx_bw'] = df_net_tx_bw_node
        
        if len(all_dataframes) < 2:
            raise ValueError(f"Insufficient metrics ({len(all_dataframes)} available, need 2+)")
        
        # Get all timestamps
        all_timestamps = set()
        for df in all_dataframes.values():
            if 'timestamp' in df.columns:
                all_timestamps.update(df['timestamp'].unique())
        
        if len(all_timestamps) < 200:
            raise ValueError(f"Insufficient data points ({len(all_timestamps)}, need 200+)")
        
        # Create unified dataframe with all metrics
        unified_df = pd.DataFrame({'timestamp': sorted(all_timestamps)})
        unified_df['timestamp'] = pd.to_datetime(unified_df['timestamp'])
        
        # Merge all metrics
        successfully_merged = []
        for metric_name, df in all_dataframes.items():
            try:
                if df is None or df.empty:
                    continue
                if 'timestamp' not in df.columns or 'value' not in df.columns:
                    log_verbose(f"  Warning: {metric_name} missing required columns (has: {list(df.columns)})")
                    continue
                
                df_metric = df[['timestamp', 'value']].copy()
                df_metric['timestamp'] = pd.to_datetime(df_metric['timestamp'])
                df_metric.columns = ['timestamp', metric_name]
                
                unified_df = pd.merge(unified_df, df_metric, on='timestamp', how='left')
                
                if metric_name in unified_df.columns:
                    successfully_merged.append(metric_name)
                    log_debug(f"  Successfully merged {metric_name}", level=2)
            except Exception as e:
                log_verbose(f"  Warning: Failed to merge {metric_name}: {e}")
                continue
        
        if len(successfully_merged) < 2:
            raise ValueError(f"Only {len(successfully_merged)} metrics successfully merged (need 2+)")
        
        # Fill missing values forward then backward
        for col in successfully_merged:
            if col != 'timestamp' and col in unified_df.columns:
                unified_df[col] = unified_df[col].ffill().bfill().fillna(0)
        
        # Create composite target: weighted average of normalized metrics
        # Normalize each metric to 0-1 scale using min-max normalization
        metric_cols = [col for col in successfully_merged if col in unified_df.columns]
        if not metric_cols:
            raise ValueError("No valid metric columns after merge")
        
        # Store original values before normalization
        original_values = {}
        for col in metric_cols:
            if col in unified_df.columns:
                original_values[col] = unified_df[col].copy()
        
        # Normalize each metric to 0-1 scale
        for col in metric_cols:
            try:
                if col in unified_df.columns:
                    # Check for NaN values and fill them
                    if unified_df[col].isna().any():
                        unified_df[col] = unified_df[col].ffill().bfill().fillna(0)
                    
                    # Min-max normalization with outlier handling
                    col_values = unified_df[col].dropna()
                    if len(col_values) > 0:
                        col_min = col_values.min()
                        col_max = col_values.max()
                        
                        if pd.isna(col_min) or pd.isna(col_max):
                            unified_df[col] = 0.0
                        elif col_max > col_min:
                            # Standard min-max normalization
                            unified_df[col] = (unified_df[col] - col_min) / (col_max - col_min)
                            # Clip to [0, 1] to handle extreme values
                            unified_df[col] = unified_df[col].clip(0, 1)
                        else:
                            # Constant or near-constant column
                            unified_df[col] = 0.0
                    else:
                        unified_df[col] = 0.0
            except Exception as e:
                log_verbose(f"  Warning: Failed to normalize {col}: {e}")
                unified_df[col] = 0.0
        
        # Composite target: weighted average (I/O wait and network get higher weight)
        weights = {
            'host_cpu': 0.15,
            'host_mem': 0.15,
            'pod_cpu': 0.15,
            'pod_mem': 0.15,
            'disk_io_wait': 0.20,  # Higher weight - critical for user experience
            'net_tx_bw': 0.20      # Higher weight - critical for user experience
        }
        
        unified_df['composite_target'] = 0.0
        total_weight = 0.0
        for col in metric_cols:
            try:
                if col in weights and col in unified_df.columns:
                    unified_df['composite_target'] += unified_df[col] * weights[col]
                    total_weight += weights[col]
            except Exception as e:
                log_verbose(f"  Warning: Failed to add {col} to composite target: {e}")
                continue
        
        if total_weight > 0:
            unified_df['composite_target'] /= total_weight
        else:
            # Fallback: simple average
            existing_cols = [col for col in metric_cols if col in unified_df.columns]
            if existing_cols:
                unified_df['composite_target'] = unified_df[existing_cols].mean(axis=1)
            else:
                raise ValueError("No valid columns for composite target")
        
        # For unified model, we use 'composite_target' as the main metric
        unified_df = unified_df.sort_values('timestamp')
        ts = unified_df.set_index('timestamp')['composite_target'].sort_index()
        
        if len(ts) < 200:
            raise ValueError(f"Insufficient data ({len(ts)} points, need 200+)")
        
        # In forecast mode, use ALL data (no train/test split) so forecasts include current time
        # In training mode, do train/test split for backtesting
        if self.forecast_mode:
            # Forecast mode: use all data, no split
            train_raw = ts
            current = ts.iloc[-1]
        else:
            # Training mode: do train/test split for backtesting
            cutoff = ts.index[-1] - pd.Timedelta(days=self.test_days)
            train_raw = ts[ts.index <= cutoff]
            current = ts.iloc[-1]  # Current is still the last point (for anomaly detection)
        
        if len(train_raw) < 100:
            raise ValueError(f"Insufficient training data ({len(train_raw)} points, need 100+)")
        
        # Create training dataframe with composite target
        train_df = train_raw.reset_index()
        train_df.columns = ['timestamp', 'value']
        
        # Prepare feature dataframes (all available metrics as features)
        # Use train_df timestamps to ensure exact alignment
        train_timestamps = pd.to_datetime(train_df['timestamp']).unique()
        unified_df_train = unified_df[unified_df['timestamp'].isin(train_timestamps)].copy()
        
        train_df_for_merge = train_df[['timestamp']].copy()
        train_df_for_merge['timestamp'] = pd.to_datetime(train_df_for_merge['timestamp'])
        
        feature_dfs = {}
        for metric_name in metric_cols:
            try:
                if metric_name in unified_df_train.columns:
                    feature_df = unified_df_train[['timestamp', metric_name]].copy()
                    feature_df.columns = ['timestamp', 'value']
                    feature_df['timestamp'] = pd.to_datetime(feature_df['timestamp'])
                    
                    # Merge with train_df to ensure exact timestamp alignment
                    feature_df = pd.merge(train_df_for_merge, feature_df, on='timestamp', how='left')
                    feature_df = feature_df.sort_values('timestamp')
                    
                    # Fill any missing values
                    feature_df['value'] = feature_df['value'].ffill().bfill().fillna(0)
                    
                    if len(feature_df) > 0 and not feature_df['value'].isna().all():
                        feature_dfs[metric_name] = feature_df[['timestamp', 'value']]
            except Exception as e:
                log_verbose(f"  Warning: Failed to create feature dataframe for {metric_name}: {e}")
                continue
        
        # Map to expected parameter names
        df_host_cpu_feat = feature_dfs.get('host_cpu')
        df_host_mem_feat = feature_dfs.get('host_mem')
        df_pod_cpu_feat = feature_dfs.get('pod_cpu')
        df_pod_mem_feat = feature_dfs.get('pod_mem')
        df_disk_io_wait_feat = feature_dfs.get('disk_io_wait')
        df_net_tx_bw_feat = feature_dfs.get('net_tx_bw')
        
        # Threshold for unified model: 0.8 (80% of normalized composite metric)
        threshold = 0.8
        
        return {
            'node': node,
            'entity': entity,
            'instance': entity,  # Use entity as instance for unified mode
            'name': 'UNIFIED_SYSTEM_PERFORMANCE',  # Special name for unified model
            'ts': ts,
            'train': train_raw,
            'train_df': train_df,  # train_df already has 'timestamp' and 'value' columns
            'current': current,
            'threshold': threshold,
            'unit': 'ratio',  # Unified model uses normalized ratio
            'df_host_cpu_node': df_host_cpu_node,
            'df_host_mem_node': df_host_mem_node,
            'df_pod_cpu_node': df_pod_cpu_node,
            'df_pod_mem_node': df_pod_mem_node,
            'df_disk_io_wait_node': df_disk_io_wait_node,
            'df_net_tx_bw_node': df_net_tx_bw_node,
            'unified_df': unified_df,  # Store full unified dataframe
            'all_metrics': list(all_dataframes.keys()),  # Track which metrics were used
            'df_host_cpu_feat': df_host_cpu_feat,  # Feature dataframes for model training
            'df_host_mem_feat': df_host_mem_feat,
            'df_pod_cpu_feat': df_pod_cpu_feat,
            'df_pod_mem_feat': df_pod_mem_feat,
            'df_disk_io_wait_feat': df_disk_io_wait_feat,
            'df_net_tx_bw_feat': df_net_tx_bw_feat,
            'metric_cols': metric_cols,  # List of successfully merged metrics
            'original_values': original_values  # Store original values before normalization
        }
    
    def _validate_data(self, data: Dict[str, Any], mode: str) -> Dict[str, Any]:
        """Validate data quality."""
        train = data['train']
        
        # Basic validation
        if len(train) < 100:
            return {
                'is_valid': False,
                'errors': [f"Insufficient training data ({len(train)} points, need 100+)"],
                'warnings': []
            }
        
        if len(data['ts']) < 200:
            return {
                'is_valid': False,
                'errors': [f"Insufficient data ({len(data['ts'])} points, need 200+)"],
                'warnings': []
            }
        
        return {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
    
    def _needs_retrain(self, item: Any, mode: str) -> bool:
        """Check if item needs retraining."""
        if self.forecast_mode and mode == 'forecast':
            return False  # Forecast mode uses minimal updates, not full retrain
        
        if self.force_retrain:
            return True
        
        if self.retrain_all:
            return True
        
        # Check retrain targets
        if self.unified_mode:
            entity, _, _, _, _, _, _ = item
            entity_canon = canonical_identity(entity)
            key = self._build_manifest_key(item)
        else:
            instance, group, res = item
            entity_canon = canonical_identity(instance)
            key = self._build_manifest_key(item)
        
        if self.retrain_targets:
            # Check various matching patterns
            if entity_canon in self.retrain_targets or key in self.retrain_targets:
                return True
            
            if not self.unified_mode:
                instance, group, res = item
                node = canonical_node_label(instance, with_ip=True)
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
        """
        Train ensemble model.
        
        In forecast mode, this should not be called (models should be cached).
        If called in forecast mode, we still don't save models (only --delta-training saves).
        """
        train_df = data['train_df']
        name = data['name']
        node = data['node']
        
        # Determine plot flags
        should_save_forecast = self.enable_forecast_plots if self.enable_forecast_plots is not None else self.enable_plots
        should_save_backtest = self.enable_backtest_plots if self.enable_backtest_plots is not None else (self.enable_plots and self.show_backtest)
        
        # In forecast mode, don't save models (only generate predictions)
        # In delta-training mode (forecast_mode=False), save models
        should_save_model = not self.forecast_mode and (True if self.unified_mode else False)
        
        log_debug(f"   No cached model → FULL TRAINING...", level=2)
        
        # For unified mode, use feature dataframes; for per-signal mode, use node dataframes
        if self.unified_mode:
            df_host_cpu = data.get('df_host_cpu_feat')
            df_host_mem = data.get('df_host_mem_feat')
            df_pod_cpu = data.get('df_pod_cpu_feat')
            df_pod_mem = data.get('df_pod_mem_feat')
            df_disk_io_wait = data.get('df_disk_io_wait_feat')
            df_net_tx_bw = data.get('df_net_tx_bw_feat')
            
            # For unified mode, create model path
            from core.config import MODEL_DIR
            entity = data['entity']
            from core.utils import canonical_identity
            canonical_entity = canonical_identity(entity)
            safe_node_name = canonical_entity.replace('.', '_').replace(' ', '_').replace('/', '_')
            model_path = os.path.join(MODEL_DIR, f"unified_correlated_{safe_node_name}_forecast.pkl")
        else:
            df_host_cpu = data['df_host_cpu_node']
            df_host_mem = data['df_host_mem_node']
            df_pod_cpu = data['df_pod_cpu_node']
            df_pod_mem = data['df_pod_mem_node']
            df_disk_io_wait = data['df_disk_io_wait_node']
            df_net_tx_bw = data['df_net_tx_bw_node']
            model_path = None  # Per-signal mode doesn't save to disk (uses manifest)
        
        forecast_result = build_ensemble_forecast_model(
            df_cpu=train_df,
            df_mem=None,
            horizon_min=int(self.horizon_days * 24 * 60),
            model_path=model_path if self.unified_mode else None,
            context={'node': node, 'signal': name},
            save_forecast_plot=should_save_forecast,
            save_backtest_plot=should_save_backtest,
            enable_plots=should_save_forecast or should_save_backtest,
            print_backtest_metrics=False,  # Suppress immediate printing - will be grouped at end
            save_model=should_save_model,  # Only save in delta-training mode, not forecast mode
            dump_csv_dir=self.dump_csv_dir,
            df_host_cpu=df_host_cpu,
            df_host_mem=df_host_mem,
            df_pod_cpu=df_pod_cpu,
            df_pod_mem=df_pod_mem,
            df_disk_io_wait=df_disk_io_wait,
            df_net_tx_bw=df_net_tx_bw
        )
        
        if forecast_result is None:
            return None
        
        result = {
            'model': forecast_result,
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
        """
        Update model in forecast mode (minimal update for fresh predictions only).
        
        In forecast mode, we generate fresh predictions using latest data for accurate anomaly detection,
        but we DO NOT save the updated model. Model persistence is handled by --delta-training.
        
        In delta-training mode (forecast_mode=False), models are updated and saved.
        """
        train_df = data['train_df']
        name = data['name']
        node = data['node']
        
        # Determine plot flags
        should_save_forecast = self.enable_forecast_plots if self.enable_forecast_plots is not None else (self.enable_plots if self.forecast_mode else False)
        should_save_backtest = self.enable_backtest_plots if self.enable_backtest_plots is not None else False
        
        # In forecast mode, don't save models (only generate fresh predictions)
        # In delta-training mode (forecast_mode=False), save models
        should_save_model = not self.forecast_mode and (True if self.unified_mode else False)
        
        if self.forecast_mode:
            log_debug(f"   Generating fresh predictions (no model save): {self._build_manifest_key(item)}", level=2)
        else:
            log_debug(f"   Minimal update applied (recent 7 days): {self._build_manifest_key(item)}", level=2)
        
        # For unified mode, use feature dataframes; for per-signal mode, use node dataframes
        if self.unified_mode:
            # For unified mode, use recent 7 days for minimal update
            train_df_sorted = train_df.sort_values('timestamp')
            cutoff_time = train_df_sorted['timestamp'].max() - pd.Timedelta(days=7)
            recent_train_df = train_df_sorted[train_df_sorted['timestamp'] >= cutoff_time]
            if len(recent_train_df) < 50:
                recent_train_df = train_df_sorted.tail(min(len(train_df_sorted), 7*24*6))
            
            # For unified mode, use the FULL feature dataframes (not filtered)
            # prepare_training_data will merge them by timestamp, so they only need to overlap
            # with the recent_train_df timestamps. Using full dataframes ensures we have
            # all the regressor columns that Prophet expects.
            # If feature dataframes are None or empty, create minimal ones with zeros for recent period
            # This ensures Prophet can find the regressor columns (even if they're all zeros)
            def ensure_feature_df(feat_df, recent_timestamps):
                """Ensure feature dataframe exists and has data for recent period."""
                if feat_df is None or feat_df.empty:
                    # Create minimal dataframe with zeros for recent period
                    # This ensures the regressor column exists in the merged dataframe
                    if recent_timestamps is not None and len(recent_timestamps) > 0:
                        return pd.DataFrame({
                            'timestamp': pd.to_datetime(recent_timestamps),
                            'value': 0.0
                        })
                    return pd.DataFrame(columns=['timestamp', 'value'])
                # Use full dataframe - prepare_training_data will merge by timestamp
                return feat_df
            
            recent_timestamps = pd.to_datetime(recent_train_df['timestamp']).unique()
            df_host_cpu = ensure_feature_df(data.get('df_host_cpu_feat'), recent_timestamps)
            df_host_mem = ensure_feature_df(data.get('df_host_mem_feat'), recent_timestamps)
            df_pod_cpu = ensure_feature_df(data.get('df_pod_cpu_feat'), recent_timestamps)
            df_pod_mem = ensure_feature_df(data.get('df_pod_mem_feat'), recent_timestamps)
            df_disk_io_wait = ensure_feature_df(data.get('df_disk_io_wait_feat'), recent_timestamps)
            df_net_tx_bw = ensure_feature_df(data.get('df_net_tx_bw_feat'), recent_timestamps)
            
            # For unified mode, create model path
            from core.config import MODEL_DIR
            entity = data['entity']
            from core.utils import canonical_identity
            canonical_entity = canonical_identity(entity)
            safe_node_name = canonical_entity.replace('.', '_').replace(' ', '_').replace('/', '_')
            model_path = os.path.join(MODEL_DIR, f"unified_correlated_{safe_node_name}_forecast.pkl")
            
            # Use cached model for minimal updates
            cached_model = cached.get('model')
            
            # For unified mode, use recent_train_df (last 7 days) for minimal update
            # prepare_training_data will merge features by timestamp, so features only need
            # to have data that overlaps with recent_train_df timestamps
            update_train_df = recent_train_df
        else:
            # Per-signal mode: use recent 7 days
            train_df_sorted = train_df.sort_values('timestamp')
            cutoff_time = train_df_sorted['timestamp'].max() - pd.Timedelta(days=7)
            recent_train_df = train_df_sorted[train_df_sorted['timestamp'] >= cutoff_time]
            if len(recent_train_df) < 50:
                recent_train_df = train_df_sorted.tail(min(len(train_df_sorted), 7*24*6))
            
            df_host_cpu = data['df_host_cpu_node']
            df_host_mem = data['df_host_mem_node']
            df_pod_cpu = data['df_pod_cpu_node']
            df_pod_mem = data['df_pod_mem_node']
            df_disk_io_wait = data['df_disk_io_wait_node']
            df_net_tx_bw = data['df_net_tx_bw_node']
            
            model_path = None
            cached_model = None
            update_train_df = recent_train_df
        
        forecast_result = build_ensemble_forecast_model(
            df_cpu=update_train_df,
            df_mem=None,
            horizon_min=int(self.horizon_days * 24 * 60),
            model_path=model_path if self.unified_mode else None,
            context={'node': node, 'signal': name},
            save_forecast_plot=should_save_forecast,
            save_backtest_plot=should_save_backtest,
            print_backtest_metrics=False,  # Suppress immediate printing - will be grouped at end
            save_model=should_save_model,  # Only save in delta-training mode, not forecast mode
            dump_csv_dir=self.dump_csv_dir,
            enable_plots=should_save_forecast or should_save_backtest,
            df_host_cpu=df_host_cpu,
            df_host_mem=df_host_mem,
            df_pod_cpu=df_pod_cpu,
            df_pod_mem=df_pod_mem,
            df_disk_io_wait=df_disk_io_wait,
            df_net_tx_bw=df_net_tx_bw,
            cached_model=cached_model  # Pass cached model for minimal updates
        )
        
        if forecast_result is None:
            return cached  # Use cached if update fails
        
        result = {
            'model': forecast_result,
            'trained': True
        }
        
        # Add timestamp
        result = self._update_timestamp(result)
        
        return result
    
    def _predict(self, item: Any, model_result: Dict[str, Any], data: Dict[str, Any], mode: str) -> Optional[Dict[str, Any]]:
        """Generate predictions and detect crises."""
        # Unpack model result
        # Note: In forecast mode, we use cached forecast_df directly (no updates for speed)
        # If forecast is stale, anomaly detection may be less accurate, but --forecast stays fast
        # For fresh predictions, run --delta-training first
        if isinstance(model_result['model'], tuple):
            if len(model_result['model']) == 3:
                _, forecast_df, metrics = model_result['model']
            else:
                _, forecast_df = model_result['model']
                metrics = {"mae_ensemble": 0.0}
        else:
            log_verbose(f"   Warning: unexpected model_result type, skipping")
            return None
        
        # Ensure features_used is in metrics
        if 'features_used' not in metrics or not metrics.get('features_used'):
            if self.unified_mode:
                # Unified mode: all metrics are features
                features_list = data.get('metric_cols', [])
            else:
                # Per-signal mode: other metrics are features (exclude target)
                features_list = []
                if data['df_host_cpu_node'] is not None:
                    features_list.append('host_cpu')
                if data['df_host_mem_node'] is not None:
                    features_list.append('host_mem')
                if data['df_pod_cpu_node'] is not None:
                    features_list.append('pod_cpu')
                if data['df_pod_mem_node'] is not None:
                    features_list.append('pod_mem')
                if data['df_disk_io_wait_node'] is not None and data['name'] != 'DISK_IO_WAIT':
                    features_list.append('disk_io_wait')
                if data['df_net_tx_bw_node'] is not None and data['name'] != 'NET_TX_BW':
                    features_list.append('net_tx_bw')
            metrics['features_used'] = features_list
        
        # Crisis detection
        if self.unified_mode:
            # Unified mode: use composite target threshold (0.8)
            threshold = 0.8
            current = data['current']
        else:
            # Per-signal mode: use signal-specific threshold
            threshold = data["threshold"]
            current = data['current']
        
        future_threshold = forecast_df[forecast_df['yhat'] >= threshold]
        eta_days = 9999.0
        if not future_threshold.empty:
            eta_days_calc = (future_threshold.iloc[0]['ds'] - pd.Timestamp.now()).total_seconds() / 86400
            eta_days = max(0.0, eta_days_calc)
        
        crisis_result = None
        if eta_days < 30:
            severity = "CRITICAL" if eta_days < 3 else "WARNING" if eta_days < 7 else "SOON"
            
            # Correlation-based root cause analysis
            correlation_insights = []
            root_cause_features = []
            
            try:
                recent_window = pd.Timedelta(hours=24)
                now = pd.Timestamp.now()
                recent_start = now - recent_window
                
                ts = data['ts']
                recent_actual = ts[ts.index >= recent_start].sort_index()
                
                forecast_df_sorted = forecast_df.sort_values('ds')
                recent_forecast = forecast_df_sorted[
                    (forecast_df_sorted['ds'] >= recent_start) & 
                    (forecast_df_sorted['ds'] <= now)
                ].set_index('ds')['yhat'].sort_index()
                
                if len(recent_actual) >= 6 and len(recent_forecast) >= 6:
                    common_timestamps = recent_actual.index.intersection(recent_forecast.index)
                    if len(common_timestamps) >= 6:
                        residuals = recent_actual.loc[common_timestamps] - recent_forecast.loc[common_timestamps]
                        
                        # Prepare feature dataframes for correlation
                        feature_data = {}
                        feature_names = []
                        
                        for feat_name, feat_df in [
                            ('host_cpu', data['df_host_cpu_node']),
                            ('host_mem', data['df_host_mem_node']),
                            ('pod_cpu', data['df_pod_cpu_node']),
                            ('pod_mem', data['df_pod_mem_node']),
                            ('disk_io_wait', data['df_disk_io_wait_node'] if data['name'] != 'DISK_IO_WAIT' else None),
                            ('net_tx_bw', data['df_net_tx_bw_node'] if data['name'] != 'NET_TX_BW' else None)
                        ]:
                            if feat_df is not None and not feat_df.empty:
                                df_feat = feat_df[feat_df['timestamp'] >= recent_start].copy()
                                if not df_feat.empty:
                                    feat_ts = df_feat.set_index('timestamp')['value'].sort_index()
                                    common_ts = feat_ts.index.intersection(common_timestamps)
                                    if len(common_ts) >= 6:
                                        feature_data[feat_name] = feat_ts.loc[common_ts]
                                        feature_names.append(feat_name)
                        
                        # Calculate correlations
                        correlations = {}
                        for feat_name in feature_names:
                            if feat_name in feature_data:
                                try:
                                    aligned_residuals = residuals.loc[common_timestamps]
                                    aligned_feature = feature_data[feat_name].loc[common_timestamps]
                                    corr = aligned_residuals.corr(aligned_feature)
                                    if not pd.isna(corr):
                                        correlations[feat_name] = corr
                                except Exception as e:
                                    log_debug(f"  Correlation calculation failed for {feat_name}: {e}", level=2)
                                    continue
                        
                        # Find top 2 features with strongest correlation
                        if correlations:
                            sorted_correlations = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
                            top_2_features = sorted_correlations[:2]
                            
                            for feat_name, corr_value in top_2_features:
                                direction = "positive" if corr_value > 0 else "negative"
                                corr_pct = abs(corr_value) * 100
                                feat_display = feat_name.replace('_', ' ').title()
                                correlation_insights.append(f"{feat_display}: {corr_pct:.1f}% correlation ({direction})")
                                root_cause_features.append(feat_name)
            except Exception as e:
                log_debug(f"  Correlation-based root cause analysis failed: {e}", level=2)
            
            current = data['current']
            
            if self.unified_mode:
                # Unified mode: analyze metric contributions
                unified_df = data.get('unified_df')
                metric_cols = data.get('metric_cols', [])
                original_values = data.get('original_values', {})
                
                # Get latest normalized values and their contributions
                latest_timestamp = unified_df['timestamp'].iloc[-1] if unified_df is not None and not unified_df.empty else None
                metric_contributions = {}
                metric_current_values = {}
                weights = {
                    'host_cpu': 0.15, 'host_mem': 0.15, 'pod_cpu': 0.15, 'pod_mem': 0.15,
                    'disk_io_wait': 0.20, 'net_tx_bw': 0.20
                }
                
                if latest_timestamp is not None and unified_df is not None and not unified_df.empty:
                    latest_row = unified_df.iloc[-1]
                    for col in metric_cols:
                        if col in weights and col in latest_row.index:
                            normalized_val = latest_row[col]
                            contribution = normalized_val * weights[col]
                            metric_contributions[col] = contribution
                            
                            # Get original (unnormalized) value for display
                            if col in original_values:
                                orig_series = original_values[col]
                                if len(orig_series) > 0:
                                    if isinstance(orig_series, pd.Series):
                                        orig_val = orig_series.iloc[-1]
                                        if orig_val is not None and not pd.isna(orig_val):
                                            if 'cpu' in col or 'mem' in col:
                                                metric_current_values[col] = f"{orig_val*100:.1f}%"
                                            elif 'disk_io_wait' in col:
                                                metric_current_values[col] = f"{orig_val:.3f}"
                                            elif 'net_tx_bw' in col:
                                                metric_current_values[col] = f"{orig_val/1e6:.1f} MB/s"
                                            else:
                                                metric_current_values[col] = f"{orig_val:.2f}"
                
                # Sort by contribution (highest first)
                sorted_contributions = sorted(metric_contributions.items(), key=lambda x: x[1], reverse=True)
                top_contributors = [f"{col.replace('_', ' ').title()}: {metric_current_values.get(col, 'N/A')} (contribution: {contrib*100:.1f}%)" 
                                   for col, contrib in sorted_contributions[:3]]
                
                # Calculate correlations between metrics (for last 24 hours)
                correlation_insights = []
                if latest_timestamp is not None and unified_df is not None:
                    recent_window = pd.Timedelta(hours=24)
                    recent_start = latest_timestamp - recent_window
                    recent_df = unified_df[unified_df['timestamp'] >= recent_start]
                    
                    if len(recent_df) > 10:
                        for col1 in metric_cols:
                            for col2 in metric_cols:
                                if col1 < col2 and col1 in recent_df.columns and col2 in recent_df.columns:
                                    try:
                                        corr = recent_df[col1].corr(recent_df[col2])
                                        if not pd.isna(corr) and abs(corr) > 0.7:
                                            direction = "increases together" if corr > 0 else "opposite trends"
                                            correlation_insights.append(f"{col1.replace('_', ' ').title()} ↔ {col2.replace('_', ' ').title()}: {corr:.2f} ({direction})")
                                    except:
                                        pass
                
                primary_metric = sorted_contributions[0][0] if sorted_contributions else "unknown"
                primary_metric_name = primary_metric.replace('_', ' ').title()
                
                current_str = f"{current*100:.2f}%"
                crisis_result = {
                    "node": data['node'],
                    "signal": f"{primary_metric_name} Crisis (Multi-Metric)",
                    "current": current_str,
                    "mae_ensemble": round(metrics.get('mae_ensemble', 0.0), 6),
                    "hybrid_eta_days": round(max(0.0, eta_days), 1),
                    "severity": severity,
                    "top_contributors": top_contributors,
                    "metric_values": metric_current_values,
                    "correlations": correlation_insights[:5],
                    "primary_metric": primary_metric_name
                }
            else:
                # Per-signal mode: use correlation-based root cause analysis
                current_str = f"{current*100:.2f}%" if data['unit'] == "ratio" else f"{current/1e6:.1f} MB/s"
                
                crisis_result = {
                    "node": data['node'],
                    "signal": data['name'].replace("_", " "),
                    "current": current_str,
                    "mae_ensemble": round(metrics.get('mae_ensemble', 0.0), 6),
                    "hybrid_eta_days": round(max(0.0, eta_days), 1),
                    "severity": severity,
                    "correlation_insights": correlation_insights,
                    "root_cause_features": root_cause_features
                }
                
                if correlation_insights:
                    primary_cause = correlation_insights[0] if correlation_insights else None
                    if primary_cause:
                        crisis_result["description"] = f"Forecast error is {primary_cause.split(':')[1].split('%')[0].strip()}% correlated with {primary_cause.split(':')[0].strip()}"
        
        # Anomaly detection
        anomaly_result = None
        mae_ensemble = metrics.get('mae_ensemble', 0.0)
        recent_window = pd.Timedelta(hours=24)
        now = pd.Timestamp.now()
        recent_start = now - recent_window
        ts = data['ts']
        
        # Debug: Check timestamp range (verbose level 2: -vv)
        log_verbose = _get_log_verbose()
        if len(ts) > 0:
            ts_start = ts.index[0]
            ts_end = ts.index[-1]
            ts_age_hours = (now - ts_end).total_seconds() / 3600
            log_verbose(f"  [DEBUG] ts range: {ts_start} to {ts_end} (age: {ts_age_hours:.2f}h), total_points={len(ts)}", level=2)
            log_verbose(f"  [DEBUG] recent_window: {recent_start} to {now} (24h)", level=2)
        
        recent_actual = ts[ts.index >= recent_start]
        
        # Debug: Log anomaly detection setup (verbose level 2: -vv)
        if len(recent_actual) < 6:
            log_verbose(f"  [DEBUG] Anomaly detection SKIPPED: insufficient recent data ({len(recent_actual)} points, need 6+). ts_total={len(ts)}, ts_end={ts.index[-1] if len(ts) > 0 else 'N/A'}, now={now}, age={(now - ts.index[-1]).total_seconds()/3600:.2f}h" if len(ts) > 0 else "ts is empty", level=2)
        else:
            log_verbose(f"  [DEBUG] Anomaly detection RUNNING: recent_actual={len(recent_actual)} points, ts_total={len(ts)} points, mae_ensemble={mae_ensemble:.6f}, current={data.get('current', 'N/A')}", level=2)
        
        if len(recent_actual) >= 6:
            forecast_df_sorted = forecast_df.sort_values('ds')
            if not forecast_df_sorted.empty:
                # Debug: Show forecast_df time range (verbose level 2: -vv)
                log_verbose(f"  [DEBUG] forecast_df range: {forecast_df_sorted['ds'].min()} to {forecast_df_sorted['ds'].max()} (now: {now})", level=2)
                log_verbose(f"  [DEBUG] forecast_df has {len(forecast_df_sorted)} predictions", level=2)
                # Get baseline forecast for current time
                # Try to find exact match for "now", or use nearest prediction (within 5 minutes tolerance)
                tolerance = pd.Timedelta(minutes=5)
                past_forecasts = forecast_df_sorted[forecast_df_sorted['ds'] <= now + tolerance]
                
                # Also check for predictions very close to "now" (within tolerance)
                near_now_forecasts = forecast_df_sorted[
                    (forecast_df_sorted['ds'] >= now - tolerance) & 
                    (forecast_df_sorted['ds'] <= now + tolerance)
                ]
                
                if not near_now_forecasts.empty:
                    # Use the prediction closest to "now"
                    time_diffs = abs(near_now_forecasts['ds'] - now)
                    closest_idx = time_diffs.idxmin()
                    baseline_forecast = near_now_forecasts.loc[closest_idx, 'yhat']
                    baseline_time = near_now_forecasts.loc[closest_idx, 'ds']
                    time_diff = (now - baseline_time).total_seconds() / 60  # minutes
                    log_verbose(f"  [DEBUG] Using forecast at {baseline_time} (diff: {time_diff:.1f} min from now) as baseline", level=2)
                elif not past_forecasts.empty:
                    # Use the most recent past prediction
                    baseline_forecast = past_forecasts.iloc[-1]['yhat']
                    baseline_time = past_forecasts.iloc[-1]['ds']
                    time_diff = (now - baseline_time).total_seconds() / 60  # minutes
                    log_verbose(f"  [DEBUG] Using past forecast at {baseline_time} (diff: {time_diff:.1f} min from now) as baseline", level=2)
                else:
                    # No past predictions - forecast starts in the future
                    # Use the first (earliest) prediction as baseline
                    baseline_forecast = forecast_df_sorted.iloc[0]['yhat']
                    baseline_time = forecast_df_sorted.iloc[0]['ds']
                    time_diff = (baseline_time - now).total_seconds() / 60  # minutes
                    log_verbose(f"  [DEBUG] Warning: No past forecasts found, using first future prediction at {baseline_time} (diff: {time_diff:.1f} min from now) as baseline", level=2)
                    log_verbose(f"  Warning: No past forecasts found, using first future prediction as baseline", level=2)
                
                # If baseline is from the past (more than 1 hour ago), try to get a more recent prediction
                # by interpolating or using the nearest future prediction
                if time_diff < -60:  # More than 1 hour in the past
                    # Try to get a future prediction and interpolate
                    future_forecasts = forecast_df_sorted[forecast_df_sorted['ds'] > now]
                    if not future_forecasts.empty:
                        # Interpolate between past and future predictions
                        future_forecast = future_forecasts.iloc[0]['yhat']
                        future_time = future_forecasts.iloc[0]['ds']
                        total_diff = (future_time - baseline_time).total_seconds() / 3600
                        if total_diff > 0:
                            # Linear interpolation
                            weight = abs(time_diff / 60) / total_diff  # Convert minutes to hours
                            baseline_forecast = baseline_forecast * (1 - weight) + future_forecast * weight
                            log_verbose(f"  [DEBUG] Interpolated baseline forecast (past: {time_diff/60:.1f}h ago, future: {(future_time - now).total_seconds()/3600:.1f}h ahead)", level=2)
                
                recent_mean = recent_actual.mean()
                recent_std = recent_actual.std()
                recent_max = recent_actual.max()
                recent_min = recent_actual.min()
                
                current = data['current']
                current_deviation_abs = abs(current - baseline_forecast)
                current_deviation_pct = abs((current - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (current_deviation_abs if current != 0 else 0)
                
                # Debug logging for anomaly detection
                log_verbose(f"  Anomaly detection: current={current:.6f}, baseline={baseline_forecast:.6f}, deviation={current_deviation_pct*100:.1f}%", level=2)
                mean_deviation_abs = abs(recent_mean - baseline_forecast)
                mean_deviation_pct = abs((recent_mean - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (mean_deviation_abs if recent_mean != 0 else 0)
                spike_deviation_abs = abs(recent_max - baseline_forecast)
                spike_deviation = abs((recent_max - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (spike_deviation_abs if recent_max != 0 else 0)
                drop_deviation_abs = abs(baseline_forecast - recent_min)
                drop_deviation = abs((baseline_forecast - recent_min) / baseline_forecast) if baseline_forecast != 0 else (drop_deviation_abs if recent_min != 0 else 0)
                
                if self.unified_mode:
                    # Unified mode: normalized composite metric (0-1) - use configurable thresholds
                    min_abs_threshold = get_anomaly_setting('unified.min_abs_threshold', 0.05)  # Original hardcoded: 0.05
                    min_abs_value_threshold = get_anomaly_setting('unified.min_abs_value_threshold', 0)  # Default 0 = disabled (matches old behavior)
                    mae_threshold = get_anomaly_setting('unified.mae_threshold', 0.10)
                    concerning_threshold = get_anomaly_setting('unified.concerning_threshold', 0.70)  # Original hardcoded: 0.70
                    baseline_too_small_threshold = get_anomaly_setting('unified.baseline_too_small_threshold', 0.05)
                    min_pct_deviation = get_anomaly_setting('unified.min_pct_deviation', 0.50)  # Original hardcoded: 0.50
                    min_mean_pct_deviation = get_anomaly_setting('unified.min_mean_pct_deviation', 0.30)  # Original hardcoded: 0.30
                    baseline_too_small = baseline_forecast < baseline_too_small_threshold
                    mae_confidence_factor = 1.0 if mae_ensemble < 0.02 else (0.7 if mae_ensemble < 0.05 else 0.3)
                else:
                    # Per-signal mode: use signal-specific configurable thresholds
                    if data["unit"] == "ratio":
                        min_abs_threshold = get_anomaly_setting('per_signal.ratio.min_abs_threshold', 0.01)
                        min_abs_value_threshold = get_anomaly_setting('per_signal.ratio.min_abs_value_threshold', 0.01)
                        mae_threshold = get_anomaly_setting('per_signal.ratio.mae_threshold', 0.05)
                        concerning_threshold = get_anomaly_setting('per_signal.ratio.concerning_threshold', 0.05)
                        baseline_too_small_threshold = get_anomaly_setting('per_signal.ratio.baseline_too_small_threshold', 0.01)
                        baseline_too_small = baseline_forecast < baseline_too_small_threshold
                        mae_confidence_factor = 1.0 if mae_ensemble < 0.005 else (0.7 if mae_ensemble < 0.01 else 0.3)
                    else:
                        min_abs_threshold_multiplier = get_anomaly_setting('per_signal.absolute.min_abs_threshold_multiplier', 5000000)
                        mae_threshold_multiplier = get_anomaly_setting('per_signal.absolute.mae_threshold_multiplier', 0.10)
                        concerning_threshold_multiplier = get_anomaly_setting('per_signal.absolute.concerning_threshold_multiplier', 0.30)
                        baseline_too_small_threshold = get_anomaly_setting('per_signal.absolute.baseline_too_small_threshold', 5000000)
                        min_abs_threshold = min_abs_threshold_multiplier
                        mae_threshold = data["threshold"] * mae_threshold_multiplier
                        concerning_threshold = data["threshold"] * concerning_threshold_multiplier
                        baseline_too_small = baseline_forecast < baseline_too_small_threshold
                        mae_confidence_factor = 1.0 if mae_ensemble < mae_threshold * 0.1 else (0.7 if mae_ensemble < mae_threshold * 0.3 else 0.3)
                    
                    min_pct_deviation = get_anomaly_setting('per_signal.ratio.min_pct_deviation', 0.50) if data["unit"] == "ratio" else get_anomaly_setting('per_signal.absolute.min_pct_deviation', 0.50)
                    min_mean_pct_deviation = get_anomaly_setting('per_signal.ratio.min_mean_pct_deviation', 0.30) if data["unit"] == "ratio" else get_anomaly_setting('per_signal.absolute.min_mean_pct_deviation', 0.30)
                
                # Initialize variables for debug logging (may be set in conditional blocks below)
                is_anomaly = False
                has_significant_abs_diff = False
                has_significant_pct_diff = False
                is_concerning_value = False
                
                # Bypass all thresholds if flag is set (for testing)
                if SHOW_ALL_ANOMALIES:
                    # Show ALL anomalies regardless of thresholds - flag ANY deviation
                    current_deviation_abs = abs(current - baseline_forecast)
                    current_deviation_pct = abs((current - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (current_deviation_abs if current != 0 else float('inf') if current != 0 else 0)
                    # Flag as anomaly if there's ANY deviation (even tiny ones)
                    is_anomaly = current_deviation_abs > 0 or current_deviation_pct > 0
                    has_significant_abs_diff = current_deviation_abs > 0
                    has_significant_pct_diff = current_deviation_pct > 0
                    is_concerning_value = True  # Always true in bypass mode
                    mae_confidence_factor = 1.0  # Assume high confidence in test mode
                # Check if absolute value is too small to care about (even with high % deviation)
                # Only check if threshold is > 0 (disabled when 0 to match old behavior)
                elif self.unified_mode:
                    if min_abs_value_threshold > 0 and current < min_abs_value_threshold:
                        # Value is too small, ignore anomaly even if percentage deviation is high
                        is_anomaly = False
                    else:
                        # Normal mode: apply thresholds
                        # Only apply min_abs_value_threshold if > 0 (disabled when 0)
                        # Other thresholds are always applied (use original hardcoded defaults)
                        is_concerning_value = current >= concerning_threshold
                        has_significant_abs_diff = (
                            current_deviation_abs >= min_abs_threshold or
                            mean_deviation_abs >= min_abs_threshold
                        )
                        
                        if baseline_too_small:
                            is_anomaly = has_significant_abs_diff and is_concerning_value
                        else:
                            has_significant_pct_diff = (
                                current_deviation_pct > min_pct_deviation or
                                mean_deviation_pct > min_mean_pct_deviation
                            )
                            is_anomaly = (
                                has_significant_abs_diff and
                                has_significant_pct_diff and
                                (is_concerning_value or mae_confidence_factor < 0.5 or mae_ensemble > mae_threshold)
                            )
                else:
                    # Per-signal mode
                    # Only check if threshold is > 0 (disabled when 0 to match old behavior)
                    if data["unit"] == "ratio" and min_abs_value_threshold > 0 and current < min_abs_value_threshold:
                        # Value is too small, ignore anomaly even if percentage deviation is high
                        is_anomaly = False
                    else:
                        is_concerning_value = (
                            (data["unit"] == "ratio" and current >= concerning_threshold) or
                            (data["unit"] != "ratio" and current >= concerning_threshold)
                        )
                        has_significant_abs_diff = (
                            current_deviation_abs >= min_abs_threshold or
                            mean_deviation_abs >= min_abs_threshold
                        )
                        
                        if baseline_too_small:
                            is_anomaly = has_significant_abs_diff and is_concerning_value
                        else:
                            has_significant_pct_diff = (
                                current_deviation_pct > min_pct_deviation or
                                mean_deviation_pct > min_mean_pct_deviation
                            )
                            is_anomaly = (
                                has_significant_abs_diff and
                                has_significant_pct_diff and
                                (is_concerning_value or mae_confidence_factor < 0.5 or mae_ensemble > mae_threshold)
                            )
                
                # Debug: Log anomaly detection decision (verbose level 2: -vv)
                if not baseline_too_small:
                    log_verbose(f"  [DEBUG] Anomaly check: current={current:.6f}, baseline={baseline_forecast:.6f}, deviation_pct={current_deviation_pct*100:.1f}%, is_anomaly={is_anomaly}", level=2)
                    log_verbose(f"    has_significant_abs_diff={has_significant_abs_diff}, has_significant_pct_diff={has_significant_pct_diff}, is_concerning_value={is_concerning_value}, mae_confidence_factor={mae_confidence_factor:.2f}", level=2)
                else:
                    log_verbose(f"  [DEBUG] Anomaly check: baseline_too_small=True, current={current:.6f}, baseline={baseline_forecast:.6f}, is_anomaly={is_anomaly}", level=2)
                
                if is_anomaly:
                    anomaly_score = min(1.0, max(
                        current_deviation_pct,
                        mean_deviation_pct,
                        spike_deviation / 2.0,
                        drop_deviation / 2.0,
                        min(1.0, mae_ensemble / mae_threshold) if mae_threshold > 0 else 0
                    ))
                    
                    critical_threshold = get_anomaly_setting('severity.critical_threshold', 0.8)
                    warning_threshold = get_anomaly_setting('severity.warning_threshold', 0.5)
                    
                    if anomaly_score > critical_threshold:
                        severity = "CRITICAL"
                    elif anomaly_score > warning_threshold:
                        severity = "WARNING"
                    else:
                        severity = "INFO"
                    
                    if self.unified_mode:
                        # Unified mode: analyze metric contributions for anomaly
                        unified_df = data.get('unified_df')
                        metric_cols = data.get('metric_cols', [])
                        original_values = data.get('original_values', {})
                        
                        latest_timestamp = unified_df['timestamp'].iloc[-1] if unified_df is not None and not unified_df.empty else None
                        metric_contributions = {}
                        metric_current_values = {}
                        metric_deviations = {}
                        weights = {
                            'host_cpu': 0.15, 'host_mem': 0.15, 'pod_cpu': 0.15, 'pod_mem': 0.15,
                            'disk_io_wait': 0.20, 'net_tx_bw': 0.20
                        }
                        
                        if latest_timestamp is not None and unified_df is not None and not unified_df.empty:
                            latest_row = unified_df.iloc[-1]
                            recent_window = pd.Timedelta(hours=24)
                            recent_start = latest_timestamp - recent_window
                            recent_df = unified_df[unified_df['timestamp'] >= recent_start]
                            
                            for col in metric_cols:
                                if col in weights and col in latest_row.index:
                                    normalized_val = latest_row[col]
                                    contribution = normalized_val * weights[col]
                                    metric_contributions[col] = contribution
                                    
                                    # Calculate deviation from recent mean
                                    if col in recent_df.columns and len(recent_df) > 0:
                                        recent_mean = recent_df[col].mean()
                                        deviation = abs(normalized_val - recent_mean)
                                        metric_deviations[col] = deviation
                                    
                                    # Get original value for display
                                    if col in original_values:
                                        orig_series = original_values[col]
                                        if len(orig_series) > 0:
                                            orig_val = orig_series.iloc[-1]
                                            if orig_val is not None and not pd.isna(orig_val):
                                                if 'cpu' in col or 'mem' in col:
                                                    metric_current_values[col] = f"{orig_val*100:.1f}%"
                                                elif 'disk_io_wait' in col:
                                                    metric_current_values[col] = f"{orig_val:.3f}"
                                                elif 'net_tx_bw' in col:
                                                    metric_current_values[col] = f"{orig_val/1e6:.1f} MB/s"
                                                else:
                                                    metric_current_values[col] = f"{orig_val:.2f}"
                        
                        sorted_contributions = sorted(metric_contributions.items(), key=lambda x: x[1], reverse=True)
                        top_contributors = [f"{col.replace('_', ' ').title()}: {metric_current_values.get(col, 'N/A')} (contribution: {contrib*100:.1f}%)" 
                                           for col, contrib in sorted_contributions[:3]]
                        
                        sorted_deviations = sorted(metric_deviations.items(), key=lambda x: x[1], reverse=True) if metric_deviations else []
                        top_deviators = [f"{col.replace('_', ' ').title()}: {metric_current_values.get(col, 'N/A')} (deviation: {dev*100:.1f}%)" 
                                        for col, dev in sorted_deviations[:3]]
                        
                        # Calculate correlations
                        correlation_insights = []
                        if latest_timestamp is not None and unified_df is not None:
                            recent_window = pd.Timedelta(hours=24)
                            recent_start = latest_timestamp - recent_window
                            recent_df = unified_df[unified_df['timestamp'] >= recent_start]
                            
                            if len(recent_df) > 10:
                                for col1 in metric_cols:
                                    for col2 in metric_cols:
                                        if col1 < col2 and col1 in recent_df.columns and col2 in recent_df.columns:
                                            try:
                                                corr = recent_df[col1].corr(recent_df[col2])
                                                if not pd.isna(corr) and abs(corr) > 0.7:
                                                    direction = "increases together" if corr > 0 else "opposite trends"
                                                    correlation_insights.append(f"{col1.replace('_', ' ').title()} ↔ {col2.replace('_', ' ').title()}: {corr:.2f} ({direction})")
                                            except:
                                                pass
                        
                        primary_metric = sorted_contributions[0][0] if sorted_contributions else "unknown"
                        primary_metric_name = primary_metric.replace('_', ' ').title()
                        primary_value = metric_current_values.get(primary_metric, "N/A")
                        
                        current_str = f"{current*100:.2f}%"
                        description = f"⚠️  ANOMALY DETECTED: {data['node']} | {primary_metric_name} Anomaly\n\n"
                        description += f"Current system performance is {current_str}, which is {current_deviation_pct*100:.1f}% higher than forecasted baseline.\n"
                        description += f"Primary contributing metric: {primary_metric_name} at {primary_value}\n\n"
                        description += f"Top contributing metrics:\n"
                        for contrib in top_contributors:
                            description += f"  • {contrib}\n"
                        if top_deviators:
                            description += f"\nMetrics showing largest deviations:\n"
                            for dev in top_deviators:
                                description += f"  • {dev}\n"
                        if correlation_insights:
                            description += f"\nStrong correlations detected:\n"
                            for corr in correlation_insights[:3]:
                                description += f"  • {corr}\n"
                        description += f"\nModel confidence: MAE {mae_ensemble:.6f} | Anomaly score: {anomaly_score:.3f}"
                        
                        anomaly_result = {
                            "node": data['node'],
                            "signal": f"{primary_metric_name} Anomaly (Multi-Metric)",
                            "current": current_str,
                            "mae_ensemble": round(mae_ensemble, 6),
                            "score": round(anomaly_score, 3),
                            "severity": severity,
                            "deviation_pct": round(current_deviation_pct * 100, 1),
                            "description": description,
                            "top_contributors": top_contributors,
                            "top_deviators": top_deviators,
                            "metric_values": metric_current_values,
                            "correlations": correlation_insights[:5],
                            "primary_metric": primary_metric_name
                        }
                    else:
                        # Per-signal mode: use standard anomaly detection
                        signal_display = data['name'].replace("_", " ")
                        current_str = f"{current*100:.2f}%" if data["unit"] == "ratio" else f"{current/1e6:.1f} MB/s"
                        
                        format_anomaly_description = _get_format_anomaly_description()
                        if format_anomaly_description:
                            description = format_anomaly_description(
                                data['node'], signal_display, current, current_str, mae_ensemble, 
                                anomaly_score, severity, current_deviation_pct * 100, data["unit"]
                            )
                        else:
                            description = f"Anomaly detected: {signal_display} is {current_deviation_pct*100:.1f}% off from expected"
                        
                        anomaly_result = {
                            "node": data['node'],
                            "signal": signal_display,
                            "current": current_str,
                            "mae_ensemble": round(mae_ensemble, 6),
                            "score": round(anomaly_score, 3),
                            "severity": severity,
                            "deviation_pct": round(current_deviation_pct * 100, 1),
                            "description": description
                        }
        else:
            # Debug: Log if recent_actual is insufficient
            log_verbose(f"  Anomaly detection skipped: insufficient recent data ({len(recent_actual)} points, need 6+)", level=2)
        
        # Debug: Log final anomaly_result status (verbose level 2: -vv)
        if anomaly_result is not None:
            log_verbose(f"  [DEBUG] ✓ ANOMALY DETECTED: {anomaly_result.get('node', 'unknown')} | {anomaly_result.get('signal', 'unknown')} (score: {anomaly_result.get('score', 0):.3f})", level=2)
        else:
            log_verbose(f"  [DEBUG] No anomaly detected (anomaly_result is None)", level=2)
        
        return {
            'forecast_df': forecast_df,
            'metrics': metrics,
            'crisis_result': crisis_result,
            'anomaly_result': anomaly_result,
            'eta_days': eta_days,
            '_data': data  # Store data for _format_result to use
        }
    
    def _backtest(self, item: Any, model_result: Dict[str, Any], data: Dict[str, Any], predictions: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Backtest metrics are already computed by build_ensemble_forecast_model."""
        # Metrics are already in predictions['metrics']
        metrics = predictions.get('metrics', {})
        
        # If show_backtest is True and we're using a cached model without metrics, recompute them
        if self.show_backtest and not model_result.get('trained', False):
            # Check if model already has metrics
            model = model_result['model']
            if isinstance(model, tuple) and len(model) >= 3:
                _, _, cached_metrics = model
                if cached_metrics and cached_metrics.get('mae_ensemble') is not None:
                    # Metrics already available
                    metrics = cached_metrics
                else:
                    # Need to recompute metrics
                    train_df = data['train_df']
                    name = data['name']
                    node = data['node']
                    
                    should_save_forecast = self.enable_forecast_plots if self.enable_forecast_plots is not None else False
                    should_save_backtest = self.enable_backtest_plots if self.enable_backtest_plots is not None else (self.enable_plots and self.show_backtest)
                    
                    log_verbose(f"   Computing backtest metrics for cached model (display only, not saving)...")
                    forecast_result = build_ensemble_forecast_model(
                        df_cpu=train_df,
                        df_mem=None,
                        horizon_min=int(self.horizon_days * 24 * 60),
                        model_path=None,
                        context={'node': node, 'signal': name},
                        save_forecast_plot=should_save_forecast,
                        save_backtest_plot=should_save_backtest,
                        print_backtest_metrics=False,  # Suppress immediate printing - will be grouped at end
                        save_model=False,  # Don't save - just compute metrics
                        dump_csv_dir=self.dump_csv_dir,
                        enable_plots=should_save_forecast or should_save_backtest,
                        df_host_cpu=data['df_host_cpu_node'],
                        df_host_mem=data['df_host_mem_node'],
                        df_pod_cpu=data['df_pod_cpu_node'],
                        df_pod_mem=data['df_pod_mem_node'],
                        df_disk_io_wait=data['df_disk_io_wait_node'],
                        df_net_tx_bw=data['df_net_tx_bw_node']
                    )
                    
                    if forecast_result is not None and isinstance(forecast_result, tuple) and len(forecast_result) >= 3:
                        _, _, metrics = forecast_result
        
        # Ensure features_used is always populated
        if 'features_used' not in metrics or not metrics.get('features_used'):
            if self.unified_mode:
                # Unified mode: all metrics are features
                features_list = data.get('metric_cols', [])
            else:
                # Per-signal mode: other metrics are features (exclude target)
                features_list = []
                if data['df_host_cpu_node'] is not None:
                    features_list.append('host_cpu')
                if data['df_host_mem_node'] is not None:
                    features_list.append('host_mem')
                if data['df_pod_cpu_node'] is not None:
                    features_list.append('pod_cpu')
                if data['df_pod_mem_node'] is not None:
                    features_list.append('pod_mem')
                if data['df_disk_io_wait_node'] is not None and data['name'] != 'DISK_IO_WAIT':
                    features_list.append('disk_io_wait')
                if data['df_net_tx_bw_node'] is not None and data['name'] != 'NET_TX_BW':
                    features_list.append('net_tx_bw')
            metrics['features_used'] = features_list
        
        return metrics
    
    def _plot(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]]) -> None:
        """Plot generation is handled by build_ensemble_forecast_model."""
        # Plots are generated inside build_ensemble_forecast_model
        # No additional plotting needed here
        pass
    
    def _format_result(self, item: Any, predictions: Dict[str, Any], metrics: Optional[Dict[str, Any]], model_result: Dict[str, Any]) -> Dict[str, Any]:
        """Format final result."""
        # Get data from predictions (stored there for efficiency)
        data = predictions.get('_data')
        if data is None:
            # Fallback: re-prepare if not stored
            data = self._prepare_data(item)
        
        node = data['node']
        name = data['name']
        
        # Format backtest metrics if requested
        if (self.show_backtest or self.force_retrain) and metrics:
            current_str = f"{data['current']*100:.2f}%" if data['unit'] == "ratio" else f"{data['current']/1e9:.3f} GB/s"
            signal_name = name.replace('_', ' ')
            
            # Filter out LSTM if not available and LightGBM if disabled
            filtered_metrics = metrics.copy()
            
            if not _get_lstm_available():
                for key in ['mae_lstm', 'rmse_lstm', 'mape_lstm', 'confidence_lstm']:
                    filtered_metrics.pop(key, None)
            
            if not _get_lightgbm_enabled():
                for key in ['mae_lightgbm', 'rmse_lightgbm', 'mape_lightgbm', 'confidence_lightgbm']:
                    filtered_metrics.pop(key, None)
            else:
                # Check if LightGBM is identical to ARIMA (fallback case)
                mae_lightgbm = filtered_metrics.get('mae_lightgbm')
                mae_arima = filtered_metrics.get('mae_arima')
                if (mae_lightgbm is not None and not pd.isna(mae_lightgbm) and 
                    mae_arima is not None and not pd.isna(mae_arima) and 
                    abs(mae_lightgbm - mae_arima) < 1e-10):
                    for key in ['mae_lightgbm', 'rmse_lightgbm', 'mape_lightgbm', 'confidence_lightgbm']:
                        filtered_metrics.pop(key, None)
            
            format_backtest_metrics(
                metrics=filtered_metrics,
                context={'node': node, 'signal': signal_name},
                format_type='ensemble'
            )
        
        key = self._build_manifest_key(item)
        
        # For unified mode, always return model if it exists (even if just updated)
        # For per-signal mode, only return model if it was trained
        if self.unified_mode:
            # Unified mode: return model if it exists (trained or updated)
            model_to_return = model_result.get('model')
        else:
            # Per-signal mode: only return model if it was trained
            model_to_return = model_result['model'] if model_result.get('trained') else None
        
        result_dict = {
            'crisis_result': predictions.get('crisis_result'),
            'anomaly_result': predictions.get('anomaly_result'),
            'backtest_metrics': {
                'node': node,
                'signal': name,
                'metrics': metrics
            } if metrics else None,
            'retrained_node': f"{node} ({data['entity']})" if self._needs_retrain(item, 'training') else None,
            'key': key,
            'model': model_to_return,
            'needs_retrain': self._needs_retrain(item, 'training')
        }
        
        # Include last_update timestamp if present in model_result
        if 'last_update' in model_result:
            result_dict['last_update'] = model_result['last_update']
        
        return result_dict
    
    def _handle_invalid_data(self, item: Any, validation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handle invalid data case - return None to skip this item."""
        if self.unified_mode:
            entity, _, _, _, _, _, _ = item
            node = canonical_node_label(entity, with_ip=True)
            signal_name = 'UNIFIED_SYSTEM_PERFORMANCE'
        else:
            instance, group, res = item
            node = canonical_node_label(instance, with_ip=True)
            signal_name = res['name']
        
        errors = validation.get('errors', [])
        error_msg = ', '.join(errors) if errors else 'Unknown validation error'
        print(f"  ⚠ Skipping {node} | {signal_name}: {error_msg}")
        log_verbose(f"  Skipping {node} | {signal_name}: {error_msg}", level=2)
        return None
    
    def _build_manifest_key(self, item: Any) -> str:
        """Build manifest key for item."""
        if self.unified_mode:
            # Unified mode: key is based on canonical entity
            entity, _, _, _, _, _, _ = item
            canonical_entity = canonical_identity(entity)
            return f"unified_correlated_{canonical_entity}_ensemble"
        else:
            # Per-signal mode: key includes signal name
            instance, group, res = item
            entity = canonical_identity(instance)
            return f"{build_io_net_key(entity, res['name'])}_ensemble"


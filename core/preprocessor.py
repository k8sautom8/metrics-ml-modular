"""
Data Preprocessing Module - Single Implementation

Prepares data for training by:
- Aggregating main metrics (df_cpu, df_mem)
- Merging feature dataframes (df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, df_disk_io_wait, df_net_tx_bw)
- Determining target column
- Creating Prophet-format dataframe (pdf) with 'ds' and 'y' columns
- Train/test split

Extracted from working --training --parallel code: build_ensemble_forecast_model() lines 4727-5186
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple

from core.feature_engineering import add_temporal_features
from core.performance import time_function


@time_function("prepare_training_data", log_level=1)
def prepare_training_data(
    df_cpu: pd.DataFrame,
    df_mem: Optional[pd.DataFrame] = None,
    df_host_cpu: Optional[pd.DataFrame] = None,
    df_host_mem: Optional[pd.DataFrame] = None,
    df_pod_cpu: Optional[pd.DataFrame] = None,
    df_pod_mem: Optional[pd.DataFrame] = None,
    df_disk_io_wait: Optional[pd.DataFrame] = None,
    df_net_tx_bw: Optional[pd.DataFrame] = None,
    context: Optional[Dict[str, Any]] = None,
    train_fraction: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
    log_func: Optional[callable] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, List[str], str, List[str], Dict[str, Any]]:
    """
    Prepare training data - SINGLE IMPLEMENTATION.
    
    Extracted from working build_ensemble_forecast_model().
    
    Args:
        df_cpu: Main metric dataframe (columns: timestamp, value, instance/entity)
        df_mem: Optional memory dataframe (same structure)
        df_host_cpu: Optional host CPU feature dataframe
        df_host_mem: Optional host memory feature dataframe
        df_pod_cpu: Optional pod CPU feature dataframe
        df_pod_mem: Optional pod memory feature dataframe
        df_disk_io_wait: Optional disk I/O wait feature dataframe
        df_net_tx_bw: Optional network TX bandwidth feature dataframe
        context: Optional context dict (node, signal) for target determination
        train_fraction: Train/test split fraction (default: 0.8)
        log_func: Optional logging function (for compatibility with original code)
    
    Returns:
        Tuple of:
        - pdf: Preprocessed dataframe with 'ds' and 'y' columns (all data)
        - train: Training split dataframe
        - test_ts: Test split time series
        - available_features: List of feature column names
        - target: Target column name
        - instances_included: List of instance names
        - split_info: Dictionary with split information
    """
    # Helper function for logging (if not provided, use print)
    def log(msg, level=1):
        if log_func:
            log_func(msg, level=level)
        elif level <= 1:
            print(msg)
    
    # Load config if not provided (single source of truth)
    if config is None:
        from core.model_config import load_model_config, get_training_setting
        config = load_model_config()
    
    # Get train_fraction from config if not provided (single source of truth)
    if train_fraction is None:
        from core.model_config import get_training_setting
        train_fraction = get_training_setting('train_fraction', config) or 0.8
    
    # Extract instance metadata before aggregation
    instances_included = []
    if 'instance' in df_cpu.columns:
        instances_included = sorted(df_cpu['instance'].unique().tolist())
    elif 'entity' in df_cpu.columns:
        instances_included = sorted(df_cpu['entity'].unique().tolist())
    
    # Start with main metric (df_cpu is the target metric - could be CPU, I/O wait, Network, etc.)
    # Ensure timestamp is datetime type
    if not pd.api.types.is_datetime64_any_dtype(df_cpu['timestamp']):
        df_cpu = df_cpu.copy()
        df_cpu['timestamp'] = pd.to_datetime(df_cpu['timestamp'])
    
    # Aggregate main metric
    main_agg = df_cpu.groupby('timestamp')['value'].mean().reset_index(name='target')
    
    # Add initial temporal features
    main_agg['hour'] = main_agg['timestamp'].dt.hour
    main_agg['is_weekend'] = (main_agg['timestamp'].dt.dayofweek >= 5).astype(int)
    
    # Merge legacy df_mem if provided (for backward compatibility)
    if df_mem is not None:
        # Ensure timestamp is datetime
        if not pd.api.types.is_datetime64_any_dtype(df_mem['timestamp']):
            df_mem = df_mem.copy()
            df_mem['timestamp'] = pd.to_datetime(df_mem['timestamp'])
        
        mem_agg = df_mem.groupby('timestamp')['value'].mean().reset_index(name='mem')
        
        # Ensure timestamp types match for merge
        if not pd.api.types.is_datetime64_any_dtype(main_agg['timestamp']):
            main_agg['timestamp'] = pd.to_datetime(main_agg['timestamp'])
        if not pd.api.types.is_datetime64_any_dtype(mem_agg['timestamp']):
            mem_agg['timestamp'] = pd.to_datetime(mem_agg['timestamp'])
        
        main_agg = pd.merge(main_agg, mem_agg, on='timestamp', how='left')
        
        if 'mem' in main_agg.columns:
            # IMPORTANT: Do NOT fill NaN values in 'mem' if df_mem is provided (it will be the target)
            # If df_mem is provided, 'mem' will be the target, and we want to drop rows with NaN target values
            # If df_mem is NOT provided, 'mem' might be used as a feature, so we should fill NaN values
            if df_mem is None:
                # 'mem' is a feature, fill NaN values
                main_agg['mem'] = main_agg['mem'].ffill().bfill().fillna(0)
            # else: 'mem' is the target, leave NaN values (will be dropped later)
    
    # Determine what metric we're predicting to exclude it from features
    target_metric_name = None
    if context:
        signal = context.get('signal', '')
        node = context.get('node', '')
        # For UNIFIED_CORRELATED model, target is always 'target' (composite metric)
        if signal == 'UNIFIED_CORRELATED':
            target_metric_name = 'target'
        # For I/O/Network metrics, use signal
        elif signal == 'DISK_IO_WAIT':
            target_metric_name = 'disk_io_wait'
        elif signal == 'NET_TX_BW':
            target_metric_name = 'net_tx_bw'
        # For Host/Pod metrics, determine from node context and whether df_mem is provided
        elif 'host' in node.lower() or 'standalone' in node.lower():
            if df_mem is not None:
                target_metric_name = 'mem'
            else:
                target_metric_name = 'target'
        elif 'pod' in node.lower() or 'cluster' in node.lower():
            if df_mem is not None:
                target_metric_name = 'mem'
            else:
                target_metric_name = 'target'
    
    # If we couldn't determine from context, infer from df_cpu/df_mem
    if target_metric_name is None:
        if df_mem is not None:
            target_metric_name = 'mem'
        else:
            target_metric_name = 'target'
    
    # Merge ALL available feature metrics (they will be excluded from features if they match target)
    # Helper function to merge a feature dataframe
    def merge_feature(main_df, df_feat, feat_name, target_name):
        """Merge a feature dataframe into main_agg. Returns updated main_df."""
        if df_feat is None or target_name == feat_name:
            return main_df
        
        try:
            if not df_feat.empty and 'timestamp' in df_feat.columns and 'value' in df_feat.columns:
                # Ensure timestamp is datetime
                df_feat_copy = df_feat.copy()
                if not pd.api.types.is_datetime64_any_dtype(df_feat_copy['timestamp']):
                    df_feat_copy['timestamp'] = pd.to_datetime(df_feat_copy['timestamp'])
                
                feat_agg = df_feat_copy.groupby('timestamp')['value'].mean().reset_index(name=feat_name)
                
                # Ensure timestamp types match
                if not pd.api.types.is_datetime64_any_dtype(main_df['timestamp']):
                    main_df['timestamp'] = pd.to_datetime(main_df['timestamp'])
                if not pd.api.types.is_datetime64_any_dtype(feat_agg['timestamp']):
                    feat_agg['timestamp'] = pd.to_datetime(feat_agg['timestamp'])
                
                main_df = pd.merge(main_df, feat_agg, on='timestamp', how='left')
                
                if feat_name in main_df.columns:
                    main_df[feat_name] = main_df[feat_name].ffill().bfill().fillna(0)
        except (KeyError, Exception) as e:
            log(f"  Warning: Failed to merge {feat_name} feature: {e}", level=2)
        
        return main_df
    
    # Merge all feature dataframes
    main_agg = merge_feature(main_agg, df_host_cpu, 'host_cpu', target_metric_name)
    main_agg = merge_feature(main_agg, df_host_mem, 'host_mem', target_metric_name)
    main_agg = merge_feature(main_agg, df_pod_cpu, 'pod_cpu', target_metric_name)
    main_agg = merge_feature(main_agg, df_pod_mem, 'pod_mem', target_metric_name)
    main_agg = merge_feature(main_agg, df_disk_io_wait, 'disk_io_wait', target_metric_name)
    main_agg = merge_feature(main_agg, df_net_tx_bw, 'net_tx_bw', target_metric_name)
    
    # Determine target column
    if target_metric_name and target_metric_name in main_agg.columns:
        target = target_metric_name
    elif df_mem is not None and 'mem' in main_agg.columns:
        target = 'mem'
    else:
        target = 'target'
    
    # Ensure target column exists
    if target not in main_agg.columns:
        raise ValueError(f"Cannot find target column '{target}' in main_agg. Available columns: {list(main_agg.columns)}")
    
    # Ensure timestamp is datetime before extracting temporal features
    if not pd.api.types.is_datetime64_any_dtype(main_agg['timestamp']):
        main_agg['timestamp'] = pd.to_datetime(main_agg['timestamp'])
    
    # Add temporal features (using feature_engineering module)
    main_agg = add_temporal_features(main_agg, timestamp_col='timestamp')
    
    # Build feature columns list
    temporal_features = ['hour', 'is_weekend', 'day_of_week', 'month', 'day_of_month']
    feature_cols = ['timestamp', target] + [f for f in temporal_features if f in main_agg.columns]
    available_features = []
    
    # Add metric features (exclude target)
    for feat in ['mem', 'host_cpu', 'host_mem', 'pod_cpu', 'pod_mem', 'disk_io_wait', 'net_tx_bw']:
        if feat in main_agg.columns and feat != target:
            feature_cols.append(feat)
            available_features.append(feat)
    
    # Create pdf with target column renamed to 'y'
    # Ensure all feature_cols exist in main_agg
    missing_cols = [col for col in feature_cols if col not in main_agg.columns]
    if missing_cols:
        log(f"Warning: Missing columns in main_agg: {missing_cols}. Available columns: {list(main_agg.columns)}", level=1)
        feature_cols = [col for col in feature_cols if col in main_agg.columns or col in ['timestamp', target]]
    
    pdf_before_dropna = main_agg[feature_cols].rename(columns={'timestamp': 'ds', target: 'y'})
    
    # Drop rows with NaN y values
    pdf = pdf_before_dropna.dropna(subset=['y'])
    
    # Ensure temporal features exist in pdf (they should be there, but double-check)
    pdf = add_temporal_features(pdf, timestamp_col='ds')
    
    # Set frequency for time series
    pdf = pdf.set_index('ds')
    freq = pd.infer_freq(pdf.index)
    if freq:
        pdf.index.freq = freq
    pdf = pdf.reset_index()
    
    # Re-add temporal features after reset_index (they might be lost during index operations)
    pdf = add_temporal_features(pdf, timestamp_col='ds')
    
    # Train/Test Split (time-ordered, chronological)
    if len(pdf) == 0:
        raise ValueError(f"No valid data points after dropna for target '{target}'. Check data quality.")
    
    split_idx = max(1, int(len(pdf) * train_fraction))
    if split_idx >= len(pdf):
        split_idx = len(pdf) - 1
    
    test_cutoff = pdf.iloc[split_idx]['ds']
    test_ts = pdf[pdf['ds'] > test_cutoff].set_index('ds')['y']
    train = pdf[pdf['ds'] <= test_cutoff]
    
    # Build split info
    split_info = {
        "train_fraction": train_fraction,
        "train_points": int(len(train)),
        "test_points": int(len(test_ts)),
        "train_start": str(train['ds'].min()) if not train.empty else None,
        "train_end": str(train['ds'].max()) if not train.empty else None,
        "test_start": str(test_ts.index.min()) if len(test_ts) else None,
        "test_end": str(test_ts.index.max()) if len(test_ts) else None
    }
    
    return pdf, train, test_ts, available_features, target, instances_included, split_info


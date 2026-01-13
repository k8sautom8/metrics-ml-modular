"""
Metrics Formatter - Simple, Unified Backtest Results Display

One function to format and print all backtest metrics across all models/sections.
Keep it simple - just pass metrics dict and context, it handles the rest.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Union


def format_backtest_metrics(
    metrics: Union[Dict[str, Any], tuple],
    context: Optional[Dict[str, Any]] = None,
    format_type: str = 'auto',
    log_func: Optional[callable] = None
) -> None:
    """
    Format and print backtest metrics - ONE function for ALL cases.
    
    Simple: Just pass metrics dict and context, it figures out the rest.
    
    Args:
        metrics: Dictionary with backtest metrics (any format)
        context: Optional dict with 'node' and 'signal' info
        format_type: 'auto' (detect), 'ensemble', 'io_network', 'disk'
        log_func: Optional logging function (defaults to print)
    
    Metrics dict can have:
        - For ensemble: 'mae_ensemble', 'mae_prophet', etc. + 'split_info'
        - For I/O Network: 'linear_mae', 'prophet_mae', 'ensemble_mae', etc. + train/test info
        - For disk: Same as ensemble format
    """
    def log(msg, level=1):
        if log_func:
            log_func(msg, level=level)
        else:
            print(msg)
    
    # Auto-detect format type
    if format_type == 'auto':
        if 'linear_mae' in metrics or 'hybrid_eta' in metrics:
            format_type = 'io_network'
        elif 'mae_ensemble' in metrics or 'mae_prophet' in metrics:
            format_type = 'ensemble'
        else:
            format_type = 'ensemble'  # Default
    
    node = context.get('node', '') if context else ''
    signal = context.get('signal', '') if context else ''
    
    # Header - same for all formats
    log(f"\n  Node: {node} | Signal: {signal}")
    log(f"  {'─'*76}")
    
    # Print Features Used if available (just above Model Performance)
    features_used = metrics.get('features_used')
    if features_used and isinstance(features_used, list) and len(features_used) > 0:
        features_str = ', '.join(features_used)
        log(f"  Features Used: {features_str}")
    
    log(f"  Model Performance:")
    
    # Helper functions (shared across all formats)
    def format_confidence(conf):
        if conf is None or pd.isna(conf):
            return "N/A"
        conf_int = int(conf)
        quality = "Excellent" if conf_int <= 2 else "Good" if conf_int <= 4 else "Moderate" if conf_int <= 6 else "Low" if conf_int <= 8 else "Very Low"
        return f"{conf_int}/10 ({quality})"
    
    def format_smape(smape_val, mae_val):
        if smape_val is None or pd.isna(smape_val):
            return ""
        smape_str = f"{smape_val:.2f}%"
        if smape_val > 50 and mae_val < 0.01:
            smape_str += " (inflated)"
        return smape_str
    
    def calculate_error_rate(mae_val, signal_name):
        if pd.isna(mae_val) or mae_val <= 0:
            return None
        signal_upper = signal_name.upper()
        if 'NET_TX_BW' in signal_upper or 'NET TX BW' in signal_upper:
            return (mae_val / (50 * 1e6)) * 100
        elif 'DISK_IO_WAIT' in signal_upper or 'DISK IO WAIT' in signal_upper:
            return (mae_val / 0.05) * 100
        elif 'DISK' in signal_upper and ('FULL' in signal_upper or 'USAGE' in signal_upper):
            return mae_val
        elif 'CPU' in signal_upper or 'MEM' in signal_upper or 'MEMORY' in signal_upper:
            return mae_val
        elif 'UNIFIED' in signal_upper or 'COMPOSITE' in signal_upper or signal_upper == '':
            return mae_val * 100
        return None
    
    # Collect all model metrics
    model_data = []
    
    if format_type == 'io_network':
        # I/O Network: Linear, Prophet, Ensemble
        models_to_check = [
            ('linear', 'Linear', 'linear_mae', 'linear_rmse', 'linear_mape', 'linear_confidence', 'linear_eta'),
            ('prophet', 'Prophet', 'prophet_mae', 'prophet_rmse', 'prophet_mape', 'prophet_confidence', 'prophet_eta'),
            ('ensemble', 'Ensemble', 'ensemble_mae', 'ensemble_rmse', 'ensemble_mape', 'ensemble_confidence', 'hybrid_eta')
        ]
        
        for model_key, display_name, mae_key, rmse_key, mape_key, conf_key, eta_key in models_to_check:
            mae_val = metrics.get(mae_key, metrics.get('mae') if model_key == 'ensemble' else None)
            if mae_val is not None and not pd.isna(mae_val):
                rmse_val = metrics.get(rmse_key, metrics.get('rmse') if model_key == 'ensemble' else None)
                mape_val = metrics.get(mape_key, metrics.get('mape') if model_key == 'ensemble' else None)
                conf_val = metrics.get(conf_key, metrics.get('confidence') if model_key == 'ensemble' else None)
                eta_val = metrics.get(eta_key, 9999.0)
                severity = metrics.get('severity', 'OK') if model_key == 'ensemble' else None
                
                metric_parts = [f"MAE: {mae_val:.6f}"]
                if rmse_val is not None and not pd.isna(rmse_val):
                    metric_parts.append(f"RMSE: {rmse_val:.6f}")
                if mape_val is not None and not pd.isna(mape_val):
                    smape_str = format_smape(mape_val, mae_val)
                    if smape_str:
                        metric_parts.append(f"SMAPE: {smape_str}")
                error_rate = calculate_error_rate(mae_val, signal)
                if error_rate is not None:
                    metric_parts.append(f"Error: {error_rate:.1f}%")
                if conf_val is not None:
                    metric_parts.append(f"Confidence: {format_confidence(conf_val)}")
                if eta_val < 9999.0:
                    if severity:
                        metric_parts.append(f"ETA: {eta_val:.1f} days → {severity}")
                    else:
                        metric_parts.append(f"ETA: {eta_val:.1f} days")
                
                model_data.append({'name': display_name, 'metrics': ' | '.join(metric_parts)})
    else:
        # Ensemble/Disk format: ensemble, prophet, arima, lstm, lightgbm, linear
        models_to_check = ['ensemble', 'prophet', 'arima', 'lstm', 'lightgbm', 'linear']
        
        for model_name in models_to_check:
            mae_key = f'mae_{model_name}'
            rmse_key = f'rmse_{model_name}'
            mape_key = f'mape_{model_name}'
            conf_key = f'confidence_{model_name}'
            
            mae_val = metrics.get(mae_key)
            if mae_val is not None and not pd.isna(mae_val):
                rmse_val = metrics.get(rmse_key)
                mape_val = metrics.get(mape_key)
                conf_val = metrics.get(conf_key)
                
                display_name = model_name.capitalize()
                if model_name == 'arima':
                    display_name = 'ARIMA'
                elif model_name == 'lstm':
                    display_name = 'LSTM'
                elif model_name == 'lightgbm':
                    display_name = 'LightGBM'
                
                metric_parts = [f"MAE: {mae_val:.6f}"]
                if rmse_val is not None and not pd.isna(rmse_val):
                    metric_parts.append(f"RMSE: {rmse_val:.6f}")
                if mape_val is not None and not pd.isna(mape_val):
                    smape_str = format_smape(mape_val, mae_val)
                    if smape_str:
                        metric_parts.append(f"SMAPE: {smape_str}")
                error_rate = calculate_error_rate(mae_val, signal)
                if error_rate is not None:
                    metric_parts.append(f"Error: {error_rate:.1f}%")
                if conf_val is not None:
                    metric_parts.append(f"Confidence: {format_confidence(conf_val)}")
                
                model_data.append({'name': display_name, 'metrics': ' | '.join(metric_parts)})
    
    # Print in aligned table format
    if model_data:
        max_name_len = max(len(m['name']) for m in model_data)
        for model in model_data:
            log(f"    {model['name']:<{max_name_len}}  {model['metrics']}")
    
    # Print split info (same for all formats)
    split_info = metrics.get('split_info', {})
    if not split_info:
        # Try to get from direct keys (for I/O Network format)
        split_info = {
            'train_start': metrics.get('train_start', 'N/A'),
            'train_end': metrics.get('train_end', 'N/A'),
            'train_points': metrics.get('train_points', 0),
            'test_start': metrics.get('test_start', 'N/A'),
            'test_end': metrics.get('test_end', 'N/A'),
            'test_points': metrics.get('test_points', 0)
        }
    
    if split_info:
        train_points = split_info.get('train_points', 0)
        test_points = split_info.get('test_points', 0)
        total_points = train_points + test_points
        
        if total_points > 0:
            train_pct = round((train_points / total_points) * 100)
            test_pct = 100 - train_pct
        else:
            train_pct = split_info.get('train_fraction', 0.8) * 100
            test_pct = 100 - train_pct
        
        log(f"  Train/Test Split: {int(train_pct)}% / {int(test_pct)}%")
        log(f"    Train: {train_points:,} points ({split_info.get('train_start', 'N/A')} → {split_info.get('train_end', 'N/A')})")
        log(f"    Test:  {test_points:,} points ({split_info.get('test_start', 'N/A')} → {split_info.get('test_end', 'N/A')})")

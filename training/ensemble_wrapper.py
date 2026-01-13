"""
Ensemble Wrapper - Integration Point

This module provides a drop-in replacement for build_ensemble_forecast_model()
that uses the new modular components.

This is the integration point that connects:
- core/preprocessor.py (data preparation)
- training/trainer.py (training orchestration)
- training/backtest.py (backtest orchestration)
- training/predictor.py (prediction orchestration)
- training/forecast_updater.py (forecast updates)

Extracted from working --training --parallel code: build_ensemble_forecast_model()
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
import os
import sys
import joblib

# Add current directory to path for imports (when running from modular-metrics-ai as base)
_current_dir = os.path.dirname(os.path.abspath(__file__))
_base_dir = os.path.dirname(_current_dir)
if _base_dir not in sys.path:
    sys.path.insert(0, _base_dir)

# Import modular components (absolute imports from base directory)
from core.preprocessor import prepare_training_data
from core.data_validator import validate_training_data
from training.trainer import train_ensemble
from training.backtest import backtest_ensemble
from training.predictor import predict_ensemble

# Import algorithm modules for model saving
from algorithms.prophet import PROPHET_AVAILABLE
from algorithms.arima import ARIMA_AVAILABLE
from algorithms.lstm import LSTM_AVAILABLE
from algorithms.lightgbm import LIGHTGBM_AVAILABLE

# Import visualization for metrics formatting
from visualization.metrics_formatter import format_backtest_metrics
from visualization.plot_generator import generate_ensemble_forecast_plot, generate_ensemble_backtest_plot, MATPLOTLIB_AVAILABLE


def build_ensemble_forecast_model(
    df_cpu: pd.DataFrame,
    df_mem: Optional[pd.DataFrame] = None,
    horizon_min: int = 1440,
    model_path: Optional[str] = 'model.pkl',
    context: Optional[Dict[str, Any]] = None,
    save_forecast_plot: bool = True,
    save_backtest_plot: bool = True,
    print_backtest_metrics: bool = True,
    save_model: bool = True,
    dump_csv_dir: Optional[str] = None,
    enable_plots: bool = True,
    df_host_cpu: Optional[pd.DataFrame] = None,
    df_host_mem: Optional[pd.DataFrame] = None,
    df_pod_cpu: Optional[pd.DataFrame] = None,
    df_pod_mem: Optional[pd.DataFrame] = None,
    df_disk_io_wait: Optional[pd.DataFrame] = None,
    df_net_tx_bw: Optional[pd.DataFrame] = None,
    log_func: Optional[callable] = None,
    cached_model: Optional[Tuple[Any, pd.DataFrame, Dict[str, Any]]] = None
) -> Optional[Tuple[Any, pd.DataFrame, Dict[str, Any]]]:
    """
    Build an ensemble forecasting model - UNIFIED IMPLEMENTATION.
    
    Handles both cached and non-cached models in one unified function.
    Uses new modular components to eliminate code duplication.
    
    Args:
        df_cpu: DataFrame with CPU metrics (columns: timestamp, value, instance/entity)
        df_mem: Optional DataFrame with Memory metrics
        horizon_min: Forecast horizon in minutes
        model_path: Path to save/load model artifacts
        context: Optional dict with metadata (node, signal, cluster_id)
        save_forecast_plot: Whether to generate forecast visualization
        save_backtest_plot: Whether to generate backtest visualization
        print_backtest_metrics: Whether to print metrics to console
        save_model: Whether to persist model artifacts to disk
        dump_csv_dir: Optional directory to export training datasets
        enable_plots: Master flag to enable/disable all plot generation
        df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, df_disk_io_wait, df_net_tx_bw: Feature dataframes
        log_func: Optional logging function
        cached_model: Optional tuple (prophet_model, forecast_df, metrics) from cached model.
                     If provided, uses cached models with minimal updates (last 7 days) instead of full training.
    
    Returns:
        tuple: (prophet_model, forecast_dataframe, metrics_dict)
            - prophet_model: Trained Prophet model object (or first model if Prophet not available)
            - forecast_dataframe: DataFrame with columns ['ds', 'yhat']
            - metrics_dict: Dictionary containing MAE, SMAPE (symmetric MAPE), confidence levels, split_info
    """
    # Helper function for logging
    def log(msg, level=1):
        if log_func:
            log_func(msg, level=level)
        elif level <= 1:
            print(msg)
    
    try:
        # Load config (single source of truth)
        from core.model_config import load_model_config, get_training_setting, is_model_enabled
        config = load_model_config()
        
        # Get training settings from config (single source of truth)
        train_fraction = get_training_setting('train_fraction', config) or 0.8
        min_data_points = get_training_setting('min_data_points', config) or 100
        
        # Determine model_type from context
        model_type = 'ensemble'  # Default
        if context:
            signal = context.get('signal', '').upper()
            if 'CPU' in signal:
                model_type = 'cpu'
            elif 'MEMORY' in signal:
                model_type = 'memory'
            elif 'IO' in signal or 'NETWORK' in signal:
                model_type = 'io'
            elif 'DISK' in signal:
                model_type = 'disk'
            elif 'UNIFIED' in signal:
                model_type = 'ensemble'
        
        # Step 1: Prepare training data using preprocessor
        pdf, train, test_ts, available_features, target, instances_included, split_info = prepare_training_data(
            df_cpu=df_cpu,
            df_mem=df_mem,
            df_host_cpu=df_host_cpu,
            df_host_mem=df_host_mem,
            df_pod_cpu=df_pod_cpu,
            df_pod_mem=df_pod_mem,
            df_disk_io_wait=df_disk_io_wait,
            df_net_tx_bw=df_net_tx_bw,
            context=context,
            train_fraction=train_fraction,
            config=config,
            log_func=log_func
        )
        
        # Step 2: Validate data quality after feature engineering
        validation = validate_training_data(
            pdf,
            target_col='y',
            timestamp_col='ds',
            min_data_points=min_data_points,
            mode='training'
        )
        
        if not validation['is_valid']:
            log(f"Data validation failed: {validation['errors']}", level=1)
            return None
        
        # Get algorithm enable flags and hyperparameters from config (single source of truth)
        # These are needed in both cached and non-cached paths
        from core.model_config import get_hyperparameter
        skip_arima_for_unified = (context and context.get('signal') == 'UNIFIED_CORRELATED')
        enable_prophet = is_model_enabled('prophet', model_type, config)
        enable_arima = is_model_enabled('arima', model_type, config) and not skip_arima_for_unified
        enable_lstm = is_model_enabled('lstm', model_type, config)
        enable_lightgbm = is_model_enabled('lightgbm', model_type, config)
        lstm_seq_len = get_hyperparameter('lstm', 'sequence_length', model_type, config) or 60
        
        # Step 3: Use cached model with minimal updates OR train new
        if cached_model is not None and isinstance(cached_model, tuple) and len(cached_model) >= 3:
            # Use cached model with minimal updates (forecast mode)
            # Extract models from cached tuple
            cached_prophet, cached_forecast_df, cached_metrics = cached_model
            
            # Load saved models from disk if model_path provided
            saved_models = {}
            saved_params = {}
            if model_path and os.path.exists(model_path):
                try:
                    artifact = joblib.load(model_path)
                    if isinstance(artifact, dict):
                        saved_models = {
                            'prophet': artifact.get('prophet', cached_prophet),
                            'arima': artifact.get('arima'),
                            'lstm': artifact.get('lstm'),
                            'lightgbm': artifact.get('lightgbm')
                        }
                        saved_params = {
                            'prophet_params': artifact.get('prophet_params')
                        }
                except Exception as e:
                    log(f"Failed to load saved models: {e}, using cached tuple", level=1)
                    saved_models = {'prophet': cached_prophet}
            
            # Prepare time series for updates
            ts = pd.Series(pdf.set_index('ds')['y'])
            if ts.index.freq is None:
                ts.index.freq = pd.infer_freq(ts.index)
            
            # In forecast mode (save_model=False), skip minimal updates for speed
            # Just use cached model and forecast directly
            # Model updates are handled by --delta-training command
            node_name = context.get('node', 'unknown') if context else 'unknown'
            signal_name = context.get('signal', '') if context else ''
            
            if not save_model:
                # Forecast mode: use cached models directly without updates
                log(f"  ✓ Using cached model (no updates): {node_name} | {signal_name}", level=1)
                updated_models = {
                    'prophet': cached_prophet,
                    'arima': None,  # ARIMA models aren't cached separately
                    'lstm': None,   # LSTM models aren't cached separately
                    'lightgbm': None  # LightGBM models aren't cached separately
                }
                updated_count = 0
            else:
                # Training/delta-training mode: do minimal updates
                log(f"  ✓ Using cached model with minimal updates (last 7 days): {node_name} | {signal_name}", level=1)
                from training.forecast_updater import update_forecast_ensemble
                
                updated_models = update_forecast_ensemble(
                    pdf=pdf,
                    ts=ts,
                    saved_models=saved_models,
                    saved_params=saved_params,
                    available_features=available_features,
                    lstm_seq_len=lstm_seq_len,
                    horizon_min=horizon_min,
                    enable_prophet=enable_prophet,
                    enable_arima=enable_arima,
                    enable_lstm=enable_lstm,
                    enable_lightgbm=enable_lightgbm,
                    model_type=model_type,
                    config=config,
                    log_func=log_func
                )
                
                # Log successful minimal update
                updated_count = sum(1 for v in updated_models.values() if v is not None)
                log(f"  ✓ Minimal update successful: {updated_count} model(s) updated", level=1)
            
            # Build training_results dict for compatibility (unified with non-cached path)
            # Don't include ARIMA for unified correlated models (even if it exists in cached model)
            training_results = {
                'prophet': updated_models.get('prophet', cached_prophet),
                'arima': None if skip_arima_for_unified else updated_models.get('arima'),
                'lstm': updated_models.get('lstm'),
                'lightgbm': updated_models.get('lightgbm'),
                'prophet_params': saved_params.get('prophet_params')
            }
            
            # Use cached metrics (no backtest for cached models in forecast mode)
            metrics = cached_metrics.copy() if isinstance(cached_metrics, dict) else {}
            metrics['split_info'] = split_info
            metrics['features_used'] = available_features
            
            # If print_backtest_metrics is True, use cached backtest metrics if available
            # Only recompute if cached metrics don't have backtest data
            if print_backtest_metrics:
                # Check if cached metrics already have backtest data
                has_cached_backtest = any(key.startswith('mae_') or key.startswith('rmse_') or key.startswith('mape_') 
                                         for key in metrics.keys())
                
                if has_cached_backtest:
                    # Use cached backtest metrics - no need to recompute
                    log("  → Using cached backtest metrics (no recomputation needed)", level=2)
                    backtest_results = None  # Not needed, using cached metrics
                else:
                    # Cached metrics don't have backtest data, need to compute it
                    log("  → Computing backtest metrics (not in cache)", level=2)
                    backtest_results = backtest_ensemble(
                        train=train,
                        test_ts=test_ts,
                        pdf=pdf,
                        available_features=available_features,
                        context=context,
                        lstm_seq_len=lstm_seq_len,
                        skip_arima_for_unified=(context and context.get('signal') == 'UNIFIED_CORRELATED'),
                        enable_prophet=enable_prophet,
                        enable_arima=enable_arima,
                        enable_lstm=enable_lstm,
                        enable_lightgbm=enable_lightgbm,
                        model_type=model_type,
                        config=config,
                        log_func=log_func
                    )
                    
                    # Update metrics with fresh backtest results
                    if backtest_results:
                        metrics.update({
                            'mae_ensemble': backtest_results.get('mae_ensemble', np.nan),
                            'mae_prophet': backtest_results.get('mae_prophet', np.nan),
                            'mae_arima': backtest_results.get('mae_arima', np.nan),
                            'mae_lstm': backtest_results.get('mae_lstm', np.nan),
                            'mae_lightgbm': backtest_results.get('mae_lightgbm', np.nan),
                            'rmse_ensemble': backtest_results.get('rmse_ensemble', np.nan),
                            'rmse_prophet': backtest_results.get('rmse_prophet', np.nan),
                            'rmse_arima': backtest_results.get('rmse_arima', np.nan),
                            'rmse_lstm': backtest_results.get('rmse_lstm', np.nan),
                            'rmse_lightgbm': backtest_results.get('rmse_lightgbm', np.nan),
                            'mape_ensemble': backtest_results.get('mape_ensemble', np.nan),
                            'mape_prophet': backtest_results.get('mape_prophet', np.nan),
                            'mape_arima': backtest_results.get('mape_arima', np.nan),
                            'mape_lstm': backtest_results.get('mape_lstm', np.nan),
                            'mape_lightgbm': backtest_results.get('mape_lightgbm', np.nan),
                            'confidence_ensemble': backtest_results.get('confidence_ensemble', 10),
                            'confidence_prophet': backtest_results.get('confidence_prophet', 10),
                            'confidence_arima': backtest_results.get('confidence_arima', 10),
                            'confidence_lstm': backtest_results.get('confidence_lstm', 10),
                            'confidence_lightgbm': backtest_results.get('confidence_lightgbm', 10),
                        })
            else:
                # Skip backtest for cached models (use cached metrics)
                backtest_results = None
            
            # OPTIMIZATION: Skip saving if no models were actually updated (use cached as-is)
            # This avoids unnecessary I/O when models haven't changed
            # BUT: Don't return early if we need to print backtest metrics or save models
            # In forecast mode, we want to save models even if they weren't updated (to update forecast_df and metrics)
            if updated_count == 0 and not print_backtest_metrics and not save_model:
                log("  → No models updated, skipping save (using cached models)", level=2)
                # Return cached result without saving
                return (cached_prophet, cached_forecast_df, metrics)
            elif updated_count == 0:
                if print_backtest_metrics:
                    log("  → No models updated, but continuing to print backtest metrics", level=2)
                if save_model:
                    log("  → No models updated, but save_model=True - will save updated forecast and metrics", level=1)
                # Continue to generate forecast, print backtest metrics, and/or save models if requested
                # forecast_df will be generated below in the unified section (with fresh forecast)
                # This ensures models are saved with latest forecast_df and metrics even if models weren't retrained
        else:
            # Step 3: Train ensemble models (non-cached path)
            # Algorithm flags already set above (before if/else block)
            # Just ensure ARIMA is disabled for unified if needed
            if skip_arima_for_unified:
                enable_arima = False
            
            training_results = train_ensemble(
                df_cpu=df_cpu,
                df_mem=df_mem,
                df_host_cpu=df_host_cpu,
                df_host_mem=df_host_mem,
                df_pod_cpu=df_pod_cpu,
                df_pod_mem=df_pod_mem,
                df_disk_io_wait=df_disk_io_wait,
                df_net_tx_bw=df_net_tx_bw,
                horizon_min=horizon_min,
                context=context,
                train_fraction=train_fraction,
                enable_prophet=enable_prophet,
                enable_arima=enable_arima,
                enable_lstm=enable_lstm,
                enable_lightgbm=enable_lightgbm,
                skip_arima_for_unified=skip_arima_for_unified,
                model_type=model_type,
                config=config,
                log_func=log_func
            )
            
            # Step 4: Backtest ensemble models (only for non-cached)
            backtest_results = backtest_ensemble(
                train=train,
                test_ts=test_ts,
                pdf=pdf,
                available_features=available_features,
                context=context,
                lstm_seq_len=lstm_seq_len,
                skip_arima_for_unified=skip_arima_for_unified,
                enable_prophet=enable_prophet,
                enable_arima=enable_arima,
                enable_lstm=enable_lstm,
                enable_lightgbm=enable_lightgbm,
                model_type=model_type,
                config=config,
                log_func=log_func
            )
            
            # Step 5: Combine metrics from backtest
            metrics = {
                'mae_ensemble': backtest_results.get('mae_ensemble', np.nan),
                'mae_prophet': backtest_results.get('mae_prophet', np.nan),
                'mae_arima': backtest_results.get('mae_arima', np.nan),
                'mae_lstm': backtest_results.get('mae_lstm', np.nan),
                'mae_lightgbm': backtest_results.get('mae_lightgbm', np.nan),
                'rmse_ensemble': backtest_results.get('rmse_ensemble', np.nan),
                'rmse_prophet': backtest_results.get('rmse_prophet', np.nan),
                'rmse_arima': backtest_results.get('rmse_arima', np.nan),
                'rmse_lstm': backtest_results.get('rmse_lstm', np.nan),
                'rmse_lightgbm': backtest_results.get('rmse_lightgbm', np.nan),
                'mape_ensemble': backtest_results.get('mape_ensemble', np.nan),
                'mape_prophet': backtest_results.get('mape_prophet', np.nan),
                'mape_arima': backtest_results.get('mape_arima', np.nan),
                'mape_lstm': backtest_results.get('mape_lstm', np.nan),
                'mape_lightgbm': backtest_results.get('mape_lightgbm', np.nan),
                'confidence_ensemble': backtest_results.get('confidence_ensemble', 10),
                'confidence_prophet': backtest_results.get('confidence_prophet', 10),
                'confidence_arima': backtest_results.get('confidence_arima', 10),
                'confidence_lstm': backtest_results.get('confidence_lstm', 10),
                'confidence_lightgbm': backtest_results.get('confidence_lightgbm', 10),
                'split_info': split_info,
                'features_used': available_features
            }
        
        # UNIFIED: Generate predictions and build forecast dataframe (same for both paths)
        from training.predictor import predict_ensemble
        
        
        # Build models dict (unified structure)
        # training_results is defined in both cached and non-cached paths above
        models_dict = {
            'prophet': training_results.get('prophet'),
            'arima': training_results.get('arima'),
            'lstm': training_results.get('lstm', {}).get('model') if isinstance(training_results.get('lstm'), dict) else training_results.get('lstm'),
            'lightgbm': training_results.get('lightgbm')
        }
        
        predictions = predict_ensemble(
            models=models_dict,
            pdf=pdf,
            horizon_min=horizon_min,
            available_features=available_features,
            prophet_params=training_results.get('prophet_params'),
            lstm_seq_len=lstm_seq_len,
            enable_prophet=enable_prophet,
            enable_arima=enable_arima,
            enable_lstm=enable_lstm,
            enable_lightgbm=enable_lightgbm,
            model_type=model_type,
            config=config,
            log_func=log_func
        )
        
        # Build forecast dataframe (unified for both paths)
        ensemble_pred = predictions.get('ensemble')
        if ensemble_pred is not None and len(ensemble_pred) > 0:
            forecast_df = pd.DataFrame({
                'ds': ensemble_pred.index,
                'yhat': ensemble_pred.values
            })
        else:
            forecast_df = pd.DataFrame(columns=['ds', 'yhat'])
        
        # Step 8: Save models if requested
        if save_model and model_path:
            try:
                # Save consolidated model artifact (compatible with original format)
                artifact = {
                    'prophet': training_results.get('prophet'),
                    'arima': training_results.get('arima'),
                    'lstm': training_results.get('lstm'),
                    'lightgbm': training_results.get('lightgbm'),
                    'prophet_params': training_results.get('prophet_params'),
                    'metrics': metrics
                }
                joblib.dump(artifact, model_path)
                log(f"Saved ensemble model to {model_path}", level=1)
                
                # Save Prophet params separately (for forecast mode minimal updates)
                # Always save if we have prophet_params in training_results
                # If not in training_results, try to load from existing model file OR from separate params file
                prophet_params_to_save = training_results.get('prophet_params')
                if not prophet_params_to_save and model_path:
                    # Try to load from existing model file (dict format)
                    if os.path.exists(model_path):
                        try:
                            existing_artifact = joblib.load(model_path)
                            if isinstance(existing_artifact, dict):
                                prophet_params_to_save = existing_artifact.get('prophet_params')
                        except:
                            pass
                    
                    # If still not found, try loading from separate params file
                    if not prophet_params_to_save:
                        try:
                            from core.utils import build_model_artifact_path
                            prophet_params_path = build_model_artifact_path(model_path, 'prophet_params')
                            if os.path.exists(prophet_params_path):
                                prophet_params_to_save = joblib.load(prophet_params_path)
                        except:
                            pass
                
                # Always save prophet_params if we have them (even if unchanged, to update timestamp)
                if prophet_params_to_save:
                    from core.utils import build_model_artifact_path
                    prophet_params_path = build_model_artifact_path(model_path, 'prophet_params')
                    joblib.dump(prophet_params_to_save, prophet_params_path)
                    log(f"Saved Prophet params to {prophet_params_path}", level=1)
                
                # Save ARIMA separately (for forecast mode minimal updates)
                # Skip ARIMA for unified correlated models (normalized composite targets not suitable for ARIMA)
                skip_arima_for_unified = (context and context.get('signal') == 'UNIFIED_CORRELATED')
                if training_results.get('arima') and not skip_arima_for_unified:
                    from core.utils import build_model_artifact_path
                    arima_path = build_model_artifact_path(model_path, 'arima')
                    joblib.dump({
                        'model': training_results['arima'],
                        'order': (2, 1, 0),  # Default order
                        'last_training_point': str(pdf['ds'].max()) if 'ds' in pdf.columns else None
                    }, arima_path)
                elif skip_arima_for_unified:
                    # Clean up any existing ARIMA files for unified models (shouldn't exist, but clean up if they do)
                    from core.utils import build_model_artifact_path
                    arima_path = build_model_artifact_path(model_path, 'arima')
                    if os.path.exists(arima_path):
                        try:
                            os.remove(arima_path)
                            log(f"Removed orphaned ARIMA file for unified model: {arima_path}", level=2)
                        except Exception as e:
                            log(f"Warning: Failed to remove orphaned ARIMA file {arima_path}: {e}", level=2)
                    
            except Exception as e:
                log(f"Warning: Failed to save model: {e}", level=1)
        
        # Step 9: Print backtest metrics if requested
        if print_backtest_metrics:
            # Always print if requested - use cached metrics if available
            _print_backtest_metrics(metrics, context, log_func)
        
        # Step 10: Generate plots if requested
        if enable_plots and MATPLOTLIB_AVAILABLE and model_path:
            # Get node and signal from context
            node = context.get('node', 'Unknown') if context else 'Unknown'
            signal = context.get('signal', 'Ensemble') if context else 'Ensemble'
            
            # Forecast plot
            if save_forecast_plot:
                from core.utils import build_plot_file_path
                forecast_plot_file = build_plot_file_path(model_path, 'forecast')
                generate_ensemble_forecast_plot(
                    pdf=pdf,
                    forecast_df=forecast_df,
                    horizon_min=horizon_min,
                    node=node,
                    signal=signal,
                    plot_file=forecast_plot_file
                )
                log(f"Saved forecast plot: {forecast_plot_file}", level=2)
            
            # Backtest plot
            # Check conditions for backtest plot generation
            test_ts_len = len(test_ts) if test_ts is not None and hasattr(test_ts, '__len__') else 0
            has_backtest_results = backtest_results is not None and isinstance(backtest_results, dict) and len(backtest_results) > 0
            log(f"Backtest plot conditions: save_backtest_plot={save_backtest_plot}, test_ts_len={test_ts_len}, has_backtest_results={has_backtest_results}, enable_plots={enable_plots}, model_path={model_path}", level=2)
            
            if save_backtest_plot:
                if test_ts_len < 50:
                    log(f"Skipping backtest plot: insufficient test data ({test_ts_len} points, need 50+)", level=1)
                elif not has_backtest_results:
                    log(f"Skipping backtest plot: no backtest results available (backtest_results={type(backtest_results)})", level=1)
                else:
                    from core.utils import build_plot_file_path
                    backtest_plot_file = build_plot_file_path(model_path, 'backtest')
                    # Add metrics to backtest_results for title
                    backtest_results_with_metrics = backtest_results.copy() if isinstance(backtest_results, dict) else {}
                    backtest_results_with_metrics['metrics'] = metrics
                    # Extract predictions from 'predictions' dict to direct keys (for plot function)
                    if 'predictions' in backtest_results_with_metrics and isinstance(backtest_results_with_metrics['predictions'], dict):
                        preds = backtest_results_with_metrics['predictions']
                        backtest_results_with_metrics['p_back'] = preds.get('prophet')
                        backtest_results_with_metrics['a_pred'] = preds.get('arima')
                        backtest_results_with_metrics['l_back'] = preds.get('lstm')
                        backtest_results_with_metrics['lg_back'] = preds.get('lightgbm')
                        backtest_results_with_metrics['ens_pred'] = preds.get('ensemble')
                    generate_ensemble_backtest_plot(
                        train=train,
                        test_ts=test_ts,
                        backtest_results=backtest_results_with_metrics,
                        node=node,
                        signal=signal,
                        plot_file=backtest_plot_file
                    )
                    log(f"Saved backtest plot: {backtest_plot_file}", level=1)
            else:
                log(f"Skipping backtest plot: save_backtest_plot={save_backtest_plot}", level=2)
        
        # Return in original format: (prophet_model, forecast_dataframe, metrics_dict)
        prophet_model = training_results.get('prophet')
        if prophet_model is None:
            # Fallback to first available model
            prophet_model = training_results.get('arima') or training_results.get('lstm') or training_results.get('lightgbm')
        
        return (prophet_model, forecast_df, metrics)
        
    except Exception as e:
        log(f"Error in build_ensemble_forecast_model: {e}", level=1)
        import traceback
        log(f"Traceback: {traceback.format_exc()}", level=2)
        return None


def _print_backtest_metrics(metrics: Dict[str, Any], context: Optional[Dict[str, Any]] = None, log_func: Optional[callable] = None):
    """
    Print backtest metrics - delegates to visualization module.
    
    This is a wrapper that calls the visualization formatter.
    """
    format_backtest_metrics(metrics, context, log_func)


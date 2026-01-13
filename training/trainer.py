"""
Training Module - Single Implementation

Orchestrates training for all algorithms using flags.
Calls algorithm modules (prophet, arima, lstm, lightgbm) based on flags.

Extracted from working --training --parallel code: build_ensemble_forecast_model()
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
import os

# Import algorithm modules
from algorithms.prophet import (
    create_prophet_model, add_regressor_to_prophet, 
    add_monthly_seasonality_to_prophet, fit_prophet,
    make_future_dataframe_prophet, predict_prophet, PROPHET_AVAILABLE
)
from algorithms.arima import (
    create_arima_model, fit_arima, forecast_arima, ARIMA_AVAILABLE
)
from algorithms.lstm import (
    create_lstm_model, create_scaler, fit_lstm, predict_lstm, LSTM_AVAILABLE
)
from algorithms.lightgbm import (
    create_lightgbm_model, fit_lightgbm, predict_lightgbm, LIGHTGBM_AVAILABLE
)

# Import feature engineering and validation
from core.feature_engineering import (
    add_temporal_features, add_lag_features, prepare_prophet_regressors,
    prepare_lightgbm_features
)
from core.data_validator import validate_training_data
from core.preprocessor import prepare_training_data
from algorithms.prophet import has_sufficient_data_for_monthly_seasonality
from core.performance import time_function, time_block


@time_function("train_ensemble", log_level=1)
def train_ensemble(
    df_cpu: pd.DataFrame,
    df_mem: Optional[pd.DataFrame] = None,
    df_host_cpu: Optional[pd.DataFrame] = None,
    df_host_mem: Optional[pd.DataFrame] = None,
    df_pod_cpu: Optional[pd.DataFrame] = None,
    df_pod_mem: Optional[pd.DataFrame] = None,
    df_disk_io_wait: Optional[pd.DataFrame] = None,
    df_net_tx_bw: Optional[pd.DataFrame] = None,
    horizon_min: int = 1440,
    context: Optional[Dict[str, Any]] = None,
    train_fraction: Optional[float] = None,
    lstm_seq_len: Optional[int] = None,
    lstm_epochs: Optional[int] = None,
    # Algorithm flags (deprecated - use config file instead)
    enable_prophet: Optional[bool] = None,
    enable_arima: Optional[bool] = None,
    enable_lstm: Optional[bool] = None,
    enable_lightgbm: Optional[bool] = None,
    skip_arima_for_unified: bool = False,
    model_type: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    log_func: Optional[callable] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Train ensemble models - SINGLE IMPLEMENTATION.
    
    Extracted from working build_ensemble_forecast_model().
    Uses flags to enable/disable algorithms.
    
    Args:
        df_cpu: Main metric dataframe (columns: timestamp, value, instance/entity)
        df_mem: Optional memory dataframe
        df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, df_disk_io_wait, df_net_tx_bw: Feature dataframes
        horizon_min: Forecast horizon in minutes
        context: Optional context dict (node, signal)
        train_fraction: Train/test split fraction
        lstm_seq_len: LSTM sequence length
        lstm_epochs: LSTM training epochs
        enable_prophet, enable_arima, enable_lstm, enable_lightgbm: Algorithm flags
        skip_arima_for_unified: Skip ARIMA for unified correlated models
        log_func: Optional logging function
    
    Returns: {
        'prophet': model/None,
        'prophet_params': dict,
        'arima': model/None,
        'lstm': {'model': model, 'scaler': scaler}/None,
        'lightgbm': model/None,
        'prophet_active': bool,
        'arima_active': bool,
        'lstm_active': bool,
        'lightgbm_active': bool,
        'predictions': {
            'prophet': Series,
            'arima': Series,
            'lstm': Series/None,
            'lightgbm': Series/None,
            'ensemble': Series
        },
        'pdf': DataFrame,  # Full preprocessed data
        'train': DataFrame,  # Training split
        'test_ts': Series,  # Test split
        'available_features': List[str],
        'split_info': dict
    }
    """
    # Load config (single source of truth)
    from core.model_config import (
        load_model_config, is_model_enabled, get_hyperparameter, get_training_setting
    )
    
    if config is None:
        config = load_model_config()
    
    # Determine model_type from context if not provided
    if model_type is None and context:
        signal = context.get('signal', '').upper()
        if 'CPU' in signal or 'MEMORY' in signal:
            model_type = 'cpu' if 'CPU' in signal else 'memory'
        elif 'IO' in signal or 'NETWORK' in signal:
            model_type = 'io'
        elif 'DISK' in signal:
            model_type = 'disk'
        elif 'UNIFIED' in signal or 'ENSEMBLE' in signal:
            model_type = 'ensemble'
        else:
            model_type = 'ensemble'  # Default to ensemble
    
    if model_type is None:
        model_type = 'ensemble'  # Default fallback
    
    # Get training settings from config (single source of truth)
    if train_fraction is None:
        train_fraction = get_training_setting('train_fraction', config) or 0.8
    
    if lstm_seq_len is None:
        lstm_seq_len = get_hyperparameter('lstm', 'sequence_length', model_type, config) or 60
    
    if lstm_epochs is None:
        lstm_epochs = get_hyperparameter('lstm', 'epochs', model_type, config) or 10
    
    # Get algorithm enable flags from config (single source of truth)
    if enable_prophet is None:
        enable_prophet = is_model_enabled('prophet', model_type, config)
    if enable_arima is None:
        enable_arima = is_model_enabled('arima', model_type, config)
    if enable_lstm is None:
        enable_lstm = is_model_enabled('lstm', model_type, config)
    if enable_lightgbm is None:
        enable_lightgbm = is_model_enabled('lightgbm', model_type, config)
    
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
    
    results = {
        'prophet': None,
        'prophet_params': None,
        'arima': None,
        'lstm': None,
        'lightgbm': None,
        'prophet_active': False,
        'arima_active': False,
        'lstm_active': False,
        'lightgbm_active': False,
        'predictions': {},
        'pdf': pdf,
        'train': train,
        'test_ts': test_ts,
        'available_features': available_features,
        'split_info': split_info,
        'target': target,
        'instances_included': instances_included
    }
    
    # Store future dataframe for LightGBM (created by Prophet)
    future_df = None
    
    # --- Prophet Training ---
    if enable_prophet and PROPHET_AVAILABLE:
        try:
            with time_block("train_prophet", log_level=1):
                # Get Prophet hyperparameters from config (single source of truth)
                daily_seasonality = get_hyperparameter('prophet', 'daily_seasonality', model_type, config)
                if daily_seasonality is None:
                    daily_seasonality = True  # Default fallback
                
                weekly_seasonality = get_hyperparameter('prophet', 'weekly_seasonality', model_type, config)
                if weekly_seasonality is None:
                    weekly_seasonality = True  # Default fallback
                
                changepoint_prior_scale = get_hyperparameter('prophet', 'changepoint_prior_scale', model_type, config)
                if changepoint_prior_scale is None:
                    changepoint_prior_scale = 0.05  # Default fallback
                
                n_changepoints = get_hyperparameter('prophet', 'n_changepoints', model_type, config)
                mcmc_samples = get_hyperparameter('prophet', 'mcmc_samples', model_type, config) or 0
                
                # Create Prophet model with config values
                prophet_params = {
                    'daily_seasonality': daily_seasonality,
                    'weekly_seasonality': weekly_seasonality,
                    'changepoint_prior_scale': changepoint_prior_scale
                }
                if n_changepoints is not None:
                    prophet_params['n_changepoints'] = n_changepoints
                if mcmc_samples is not None:
                    prophet_params['mcmc_samples'] = mcmc_samples
                
                m = create_prophet_model(**prophet_params)
                
                # Add regressors
                add_regressor_to_prophet(m, 'hour')
                add_regressor_to_prophet(m, 'is_weekend')
                regressors_added = []
                if available_features:
                    for feat in available_features:
                        if feat in pdf.columns:
                            add_regressor_to_prophet(m, feat)
                            regressors_added.append(feat)
                
                prophet_params['regressors'] = ['hour', 'is_weekend'] + regressors_added
                
                # Add monthly seasonality if sufficient data
                if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
                    add_monthly_seasonality_to_prophet(m)
                
                # Fit model
                fit_prophet(m, pdf)
                
                # Generate predictions
                future_df = make_future_dataframe_prophet(m, periods=horizon_min, freq='min')
                future_df = add_temporal_features(future_df, timestamp_col='ds')
                
                # Add feature values to future dataframe
                if available_features:
                    for feat in available_features:
                        if feat in pdf.columns:
                            last_value = pdf[feat].iloc[-1] if len(pdf) > 0 else 0
                            future_df[feat] = last_value
                        elif feat not in ['hour', 'is_weekend']:
                            future_df[feat] = 0
                
                forecast = predict_prophet(m, future_df)
                f_prophet = forecast['yhat'].tail(horizon_min)
                
                # Create index for predictions (use future_df timestamps)
                f_prophet_index = future_df.tail(horizon_min)['ds'].values
                f_prophet = pd.Series(f_prophet.values, index=f_prophet_index)
                
                results['prophet'] = m
                results['prophet_params'] = prophet_params
                results['prophet_active'] = True
                results['predictions']['prophet'] = f_prophet
                results['future_df'] = future_df  # Store for LightGBM
            
        except Exception as e:
            # Prophet failed, continue with other models
            pass
    
    # --- ARIMA Training ---
    f_arima = None
    if enable_arima and ARIMA_AVAILABLE and not skip_arima_for_unified:
        try:
            with time_block("train_arima", log_level=1):
                ts = pd.Series(pdf.set_index('ds')['y'])
                if ts.index.freq is None:
                    ts.index.freq = pd.infer_freq(ts.index)
                
                # Get ARIMA hyperparameters from config (single source of truth)
                arima_order = get_hyperparameter('arima', 'order', model_type, config)
                if arima_order is None:
                    arima_order = [2, 1, 0]  # Default fallback
                
                # Create and fit ARIMA
                arima_model = create_arima_model(ts, order=tuple(arima_order))
                arima = fit_arima(arima_model)
                
                # Generate predictions
                f_arima = forecast_arima(arima, horizon_min, ts.index[-1], freq='min')
                
                results['arima'] = arima
                results['arima_active'] = True
                results['predictions']['arima'] = f_arima
            
        except Exception as e:
            # ARIMA failed, continue with other models
            pass
    
    # Use ARIMA index as fallback for other models if needed
    arima_index = f_arima.index if f_arima is not None else None
    
    # --- LSTM Training ---
    if enable_lstm and LSTM_AVAILABLE:
        try:
            with time_block("train_lstm", log_level=1):
                # Get LSTM hyperparameters from config (single source of truth)
                lstm_units = get_hyperparameter('lstm', 'units', model_type, config) or 50
                lstm_dropout = get_hyperparameter('lstm', 'dropout', model_type, config) or 0.2
                lstm_learning_rate = get_hyperparameter('lstm', 'learning_rate', model_type, config) or 0.001
                lstm_batch_size = get_hyperparameter('lstm', 'batch_size', model_type, config) or 32
                
                ts = pd.Series(pdf.set_index('ds')['y'])
                if len(ts) > lstm_seq_len + horizon_min:
                    # Note: LSTM uses sequences of target values, not explicit cyclical features
                    # However, cyclical patterns in the data are learned implicitly through sequences
                    if log_func:
                        log_func(f"  ✓ LSTM using sequence-based learning (seq_len={lstm_seq_len}, horizon={horizon_min})", level=2)
                        log_func(f"  ✓ LSTM learns cyclical patterns implicitly from {len(ts)} data points", level=2)
                        log_func(f"  ✓ Note: LSTM doesn't use explicit cyclical features (hour_sin, etc.) - patterns learned from sequences", level=2)
                    
                    # Scale data
                    scaler = create_scaler()
                    scaled = scaler.fit_transform(ts.values.reshape(-1, 1))
                    
                    # Prepare sequences
                    X, y = [], []
                    for i in range(lstm_seq_len, len(scaled) - horizon_min):
                        X.append(scaled[i-lstm_seq_len:i])
                        y.append(scaled[i:i+horizon_min])
                    X, y = np.array(X), np.array(y)
                    
                    if log_func:
                        log_func(f"  ✓ LSTM sequences prepared: {len(X)} training sequences, shape {X.shape}", level=2)
                    
                    # Create and fit model with config hyperparameters
                    model = create_lstm_model(lstm_seq_len, horizon_min, units=lstm_units)
                    fit_lstm(model, X, y, epochs=lstm_epochs, batch_size=lstm_batch_size, verbose=0)
                    
                    # Generate predictions
                    last_seq = scaled[-lstm_seq_len:].reshape(1, lstm_seq_len, 1)
                    lstm_pred = predict_lstm(model, last_seq, verbose=0)
                    # Use ARIMA index if available, otherwise create default index
                    if arima_index is not None:
                        lstm_index = arima_index
                    else:
                        lstm_index = pd.date_range(start=ts.index[-1] + pd.Timedelta(minutes=1), 
                                                 periods=horizon_min, freq='min')
                    f_lstm = pd.Series(
                        scaler.inverse_transform(lstm_pred)[0],
                        index=lstm_index
                    )
                    
                    results['lstm'] = {'model': model, 'scaler': scaler}
                    results['lstm_active'] = True
                    results['predictions']['lstm'] = f_lstm
                    
        except Exception as e:
            # LSTM failed, continue with other models
            pass
    
    # --- LightGBM Training ---
    if enable_lightgbm and LIGHTGBM_AVAILABLE and len(pdf) > 200:
        try:
            with time_block("train_lightgbm", log_level=1):
                # Prepare features with cyclical encoding (sine/cosine) + lags
                from core.feature_engineering import prepare_lightgbm_features
                if log_func:
                    log_func("  → Preparing LightGBM features with cyclical encoding (sine/cosine)...", level=2)
                lgb_features, df_lgb, success = prepare_lightgbm_features(
                    pdf.copy(),
                    target_col='y',
                    timestamp_col='ds',
                    available_features=available_features,
                    include_lags=True,
                    min_data_points=200,
                    log_func=log_func  # Pass log_func for verbose output
                )
                
                if success and len(df_lgb) >= 100:
                    # lgb_features already includes cyclical features (hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, day_of_month_sin, day_of_month_cos)
                    # plus is_weekend, lag features, and external features
                    
                    # Validate and log features for LightGBM
                    cyclical_features = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
                    cyclical_present = [f for f in cyclical_features if f in lgb_features]
                    if log_func:
                        log_func(f"  ✓ LightGBM feature engineering complete: {len(lgb_features)} features", level=2)
                        log_func(f"  ✓ Cyclical features (sine/cosine): {', '.join(cyclical_present) if cyclical_present else 'MISSING!'}", level=2)
                        lag_features = ['lag_1', 'lag_3', 'lag_day', 'rolling_mean_3']
                        lag_present = [f for f in lag_features if f in lgb_features]
                        if lag_present:
                            log_func(f"  ✓ Lag features: {', '.join(lag_present)}", level=2)
                        if available_features:
                            external_present = [f for f in available_features if f in lgb_features]
                            if external_present:
                                log_func(f"  ✓ External features: {', '.join(external_present)}", level=2)
                        # Show sample feature values
                        if len(df_lgb) > 0:
                            sample_idx = min(5, len(df_lgb) - 1)
                            sample_vals = {f: df_lgb[f].iloc[sample_idx] for f in cyclical_present[:2] if f in df_lgb.columns}
                            if sample_vals:
                                sample_str = ', '.join([f"{k}={v:.4f}" for k, v in sample_vals.items()])
                                log_func(f"  ✓ Sample cyclical values (row {sample_idx}): {sample_str}", level=2)
                    
                    if len(lgb_features) >= 4:
                        # Train/test split for LightGBM
                        split_idx_lgb = int(len(df_lgb) * train_fraction)
                        train_lgb = df_lgb.iloc[:split_idx_lgb].copy()
                        
                        X_train = train_lgb[lgb_features].fillna(0)
                        y_train = train_lgb['y'].values
                        
                        # Get LightGBM hyperparameters from config (single source of truth)
                        lgb_num_leaves = get_hyperparameter('lightgbm', 'num_leaves', model_type, config)
                        lgb_learning_rate = get_hyperparameter('lightgbm', 'learning_rate', model_type, config) or 0.05
                        lgb_feature_fraction = get_hyperparameter('lightgbm', 'feature_fraction', model_type, config) or 0.9
                        lgb_bagging_fraction = get_hyperparameter('lightgbm', 'bagging_fraction', model_type, config) or 0.8
                        lgb_bagging_freq = get_hyperparameter('lightgbm', 'bagging_freq', model_type, config) or 5
                        lgb_min_data_in_leaf = get_hyperparameter('lightgbm', 'min_data_in_leaf', model_type, config) or 20
                        lgb_n_estimators = get_hyperparameter('lightgbm', 'n_estimators', model_type, config) or 100
                        
                        # Create model with config hyperparameters (adaptive params still used if config values not set)
                        n_samples = len(X_train)
                        lgb_model = create_lightgbm_model(
                            n_samples=n_samples,
                            n_estimators=lgb_n_estimators,
                            learning_rate=lgb_learning_rate,
                            num_leaves=lgb_num_leaves,
                            min_data_in_leaf=lgb_min_data_in_leaf,
                            feature_fraction=lgb_feature_fraction,
                            bagging_fraction=lgb_bagging_fraction,
                            bagging_freq=lgb_bagging_freq
                        )
                        
                        # Validation split
                        min_val_size = 100
                        val_size = max(int(len(X_train) * 0.2), min_val_size)
                        
                        if len(X_train) > min_val_size * 2:
                            X_train_split = X_train[:-val_size]
                            X_val_split = X_train[-val_size:]
                            y_train_split = y_train[:-val_size]
                            y_val_split = y_train[-val_size:]
                            fit_result = fit_lightgbm(
                                lgb_model, X_train_split.values, y_train_split,
                                X_val_split.values, y_val_split, stopping_rounds=50
                            )
                        else:
                            fit_lightgbm(lgb_model, X_train.values, y_train)
                            fit_result = {'actual_trees': lgb_model.n_estimators, 'used_early_stopping': False}
                        
                        # Prepare future features for prediction (extracted from working code)
                        # Need future_df from Prophet - if not available, create a simple one
                        if future_df is None:
                            # Create future dataframe if Prophet wasn't run
                            last_timestamp = pdf['ds'].iloc[-1] if len(pdf) > 0 else pd.Timestamp.now()
                            future_df = pd.DataFrame({
                                'ds': pd.date_range(start=last_timestamp + pd.Timedelta(minutes=1),
                                                   periods=horizon_min, freq='min')
                            })
                            future_df = add_temporal_features(future_df, timestamp_col='ds')
                        
                        future_lgb = future_df.tail(horizon_min).copy()
                        
                        # Ensure temporal features exist
                        future_lgb = add_temporal_features(future_lgb, timestamp_col='ds')
                        
                        # Calculate step size for lag_day
                        step_minutes = 1
                        if len(pdf) > 2:
                            diff = (pdf['ds'].iloc[1] - pdf['ds'].iloc[0]).total_seconds() / 60
                            step_minutes = int(diff) if diff > 0 else 1
                        steps_per_day = int(1440 / max(1, step_minutes))
                        
                        # Fill lag features for future
                        last_y = train_lgb['y'].iloc[-1] if len(train_lgb) > 0 else 0
                        future_lgb['lag_1'] = last_y
                        
                        if len(train_lgb) >= 3:
                            lag_3_val = train_lgb['y'].iloc[-3]
                        else:
                            lag_3_val = last_y
                        future_lgb['lag_3'] = lag_3_val
                        
                        # lag_day: use value from 24h ago if available
                        if len(df_lgb) > steps_per_day:
                            lag_day_val = df_lgb['y'].iloc[-steps_per_day]
                        else:
                            lag_day_val = last_y
                        future_lgb['lag_day'] = lag_day_val
                        
                        # rolling_mean_3
                        if len(train_lgb) >= 3:
                            rolling_mean_val = train_lgb['y'].tail(3).mean()
                        else:
                            rolling_mean_val = last_y
                        future_lgb['rolling_mean_3'] = rolling_mean_val
                        
                        # Add external features (use last known value)
                        if available_features:
                            for feat in available_features:
                                if feat in train_lgb.columns:
                                    last_value = train_lgb[feat].iloc[-1] if len(train_lgb) > 0 else 0
                                    future_lgb[feat] = last_value
                        
                        # Prepare features for prediction
                        X_future = future_lgb[lgb_features].fillna(0)
                        
                        # Predict
                        lgb_pred = predict_lightgbm(lgb_model, X_future.values)
                        
                        # Use ARIMA index if available, otherwise use future_df
                        if arima_index is not None:
                            lgb_index = arima_index
                        else:
                            lgb_index = future_lgb['ds'].values
                        
                        f_lightgbm = pd.Series(lgb_pred, index=lgb_index)
                        
                        results['lightgbm'] = lgb_model
                        results['lightgbm_active'] = True
                        results['lightgbm_features'] = lgb_features
                        results['predictions']['lightgbm'] = f_lightgbm
                    
        except Exception as e:
            # LightGBM failed, continue
            pass
    
    # --- Ensemble Combination ---
    active_predictions = []
    if results['prophet_active'] and 'prophet' in results['predictions']:
        active_predictions.append(results['predictions']['prophet'])
    if results['arima_active'] and 'arima' in results['predictions']:
        active_predictions.append(results['predictions']['arima'])
    if results['lstm_active'] and 'lstm' in results['predictions']:
        active_predictions.append(results['predictions']['lstm'])
    if results['lightgbm_active'] and 'lightgbm' in results['predictions']:
        active_predictions.append(results['predictions']['lightgbm'])
    
    if active_predictions:
        # Simple average of all active models (from working code)
        ensemble = sum(active_predictions) / len(active_predictions)
        results['predictions']['ensemble'] = ensemble
    
    return results

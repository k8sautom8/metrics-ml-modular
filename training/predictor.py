"""
Prediction Module - Single Implementation

Orchestrates prediction for all algorithms using flags.
Calls algorithm modules (prophet, arima, lstm, lightgbm) based on flags.

Extracted from working --training --parallel code: generate_forecast_from_cached_model()
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List

# Import algorithm modules
from algorithms.prophet import (
    predict_prophet, make_future_dataframe_prophet, 
    add_regressor_to_prophet, add_monthly_seasonality_to_prophet,
    fit_prophet, create_prophet_model, has_sufficient_data_for_monthly_seasonality,
    PROPHET_AVAILABLE
)
from algorithms.arima import (
    forecast_arima, create_arima_model, fit_arima, ARIMA_AVAILABLE
)
from algorithms.lstm import (
    predict_lstm, create_scaler, LSTM_AVAILABLE
)
from algorithms.lightgbm import (
    predict_lightgbm, LIGHTGBM_AVAILABLE
)

# Import feature engineering
from core.feature_engineering import add_temporal_features, add_lag_features
from core.preprocessor import prepare_training_data


def predict_ensemble(
    models: Dict[str, Any],
    pdf: pd.DataFrame,
    horizon_min: int,
    available_features: Optional[List[str]] = None,
    prophet_params: Optional[Dict[str, Any]] = None,
    lstm_seq_len: Optional[int] = None,
    # Algorithm flags (deprecated - use config instead)
    enable_prophet: Optional[bool] = None,
    enable_arima: Optional[bool] = None,
    enable_lstm: Optional[bool] = None,
    enable_lightgbm: Optional[bool] = None,
    model_type: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    log_func: Optional[callable] = None
) -> Dict[str, pd.Series]:
    """
    Generate predictions from ensemble models - SINGLE IMPLEMENTATION.
    
    Extracted from working generate_forecast_from_cached_model().
    Uses flags to enable/disable algorithms.
    
    Args:
        models: Dictionary with trained models:
            - 'prophet': Prophet model
            - 'arima': ARIMA model (or None)
            - 'lstm': Dict with 'model' and 'scaler' (or None)
            - 'lightgbm': LightGBM model (or None)
        pdf: Preprocessed dataframe with 'ds' and 'y' columns (latest data)
        horizon_min: Forecast horizon in minutes
        available_features: List of available feature names
        prophet_params: Prophet parameters dict (for minimal update mode)
        lstm_seq_len: LSTM sequence length
        enable_prophet, enable_arima, enable_lstm, enable_lightgbm: Algorithm flags
        log_func: Optional logging function
    
    Returns:
        Dictionary with predictions:
        {
            'prophet': Series or None,
            'arima': Series or None,
            'lstm': Series or None,
        'lightgbm': Series or None,
        'ensemble': Series
    }
    """
    # Import config functions (needed regardless of whether config is provided)
    from core.model_config import load_model_config, is_model_enabled, get_hyperparameter
    
    # Load config if not provided (single source of truth)
    if config is None:
        config = load_model_config()
    
    # Determine model_type from context if not provided
    if model_type is None:
        model_type = 'ensemble'  # Default fallback
    
    # Get algorithm enable flags from config if not provided (single source of truth)
    if enable_prophet is None:
        enable_prophet = is_model_enabled('prophet', model_type, config)
    if enable_arima is None:
        enable_arima = is_model_enabled('arima', model_type, config)
    if enable_lstm is None:
        enable_lstm = is_model_enabled('lstm', model_type, config)
    if enable_lightgbm is None:
        enable_lightgbm = is_model_enabled('lightgbm', model_type, config)
    
    # Get LSTM sequence length from config if not provided
    if lstm_seq_len is None:
        lstm_seq_len = get_hyperparameter('lstm', 'sequence_length', model_type, config) or 60
    # Helper function for logging
    def log(msg, level=1):
        if log_func:
            log_func(msg, level=level)
        elif level <= 1:
            print(msg)
    
    predictions = {}
    ts = pd.Series(pdf.set_index('ds')['y'])
    if ts.index.freq is None:
        ts.index.freq = pd.infer_freq(ts.index)
    
    # Create forecast index (starting from last timestamp to include current time)
    # This ensures anomaly detection can compare current values to current predictions
    last_timestamp = ts.index[-1]
    forecast_index = pd.date_range(
        start=last_timestamp,  # Start from current time, not 1 minute after
        periods=horizon_min + 1,  # +1 to include current time
        freq='min'
    )
    
    # --- Prophet Prediction ---
    if enable_prophet and PROPHET_AVAILABLE and 'prophet' in models and models['prophet'] is not None:
        try:
            prophet_model = models['prophet']
            
            # Option 1: Minimal update mode (if prophet_params provided)
            if prophet_params:
                try:
                    # Create new Prophet with same structure, fit on recent data
                    m_updated = create_prophet_model(
                        daily_seasonality=prophet_params.get('daily_seasonality', True),
                        weekly_seasonality=prophet_params.get('weekly_seasonality', True),
                        changepoint_prior_scale=prophet_params.get('changepoint_prior_scale', 0.05)
                    )
                    
                    # Add regressors
                    add_regressor_to_prophet(m_updated, 'hour')
                    add_regressor_to_prophet(m_updated, 'is_weekend')
                    saved_regressors = prophet_params.get('regressors', [])
                    
                    # Check which regressors are actually available in the dataframe
                    missing_regressors = []
                    for reg in saved_regressors:
                        if reg not in ['hour', 'is_weekend']:
                            if reg in pdf.columns:
                                add_regressor_to_prophet(m_updated, reg)
                            else:
                                missing_regressors.append(reg)
                    
                    # If any regressors are missing, add them as zeros to the dataframe
                    if missing_regressors:
                        for reg in missing_regressors:
                            if reg not in pdf.columns:
                                pdf[reg] = 0.0
                                log(f"  Warning: Regressor '{reg}' missing from dataframe, adding as zeros", level=2)
                                # Re-add the regressor now that the column exists
                                add_regressor_to_prophet(m_updated, reg)
                    
                    # Add monthly seasonality if sufficient data
                    if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
                        add_monthly_seasonality_to_prophet(m_updated)
                    
                    # Fit on recent data only (last 7 days) - minimal update
                    recent_data = pdf.tail(min(len(pdf), 7*24*60))
                    fit_prophet(m_updated, recent_data)
                    
                    # Generate forecast
                    future = make_future_dataframe_prophet(m_updated, periods=horizon_min, freq='min')
                    future = add_temporal_features(future, timestamp_col='ds')
                    
                    # Add regressor values to future dataframe
                    for reg in saved_regressors:
                        if reg not in ['hour', 'is_weekend']:
                            if reg in pdf.columns:
                                last_value = pdf[reg].iloc[-1] if len(pdf) > 0 else 0
                                future[reg] = last_value
                            else:
                                future[reg] = 0
                    
                    forecast = predict_prophet(m_updated, future)
                    # Get predictions starting from last_timestamp (current time)
                    # Prophet's forecast includes historical data, so find the row for last_timestamp
                    forecast_at_last = forecast[forecast['ds'] == last_timestamp]
                    if not forecast_at_last.empty:
                        # Start from last_timestamp prediction (includes current time)
                        forecast_from_last = forecast[forecast['ds'] >= last_timestamp].head(horizon_min + 1)
                        f_prophet = pd.Series(forecast_from_last['yhat'].values, index=forecast_from_last['ds'].values)
                    else:
                        # Fallback: use tail if exact match not found (shouldn't happen normally)
                        f_prophet = pd.Series(forecast['yhat'].tail(horizon_min + 1).values, index=forecast['ds'].tail(horizon_min + 1).values)
                    # Align with forecast_index (may need to resample if frequencies don't match)
                    f_prophet = f_prophet.reindex(forecast_index[:len(f_prophet)], method='nearest')
                    log("Using Prophet minimal update mode", level=2)
                    
                except Exception as e:
                    log(f"Prophet minimal update failed: {e}, using pre-trained model", level=1)
                    # Fall through to Option 2
                    prophet_params = None
            
            # Option 2: Use pre-trained model directly (no update)
            if not prophet_params:
                # Get regressors from model
                model_regressors = []
                if hasattr(prophet_model, 'extra_regressors'):
                    model_regressors = list(prophet_model.extra_regressors.keys())
                
                # Generate forecast
                future = make_future_dataframe_prophet(prophet_model, periods=horizon_min, freq='min')
                future = add_temporal_features(future, timestamp_col='ds')
                
                # Add regressor values to future dataframe
                for reg in model_regressors:
                    if reg not in ['hour', 'is_weekend']:
                        if reg in pdf.columns:
                            last_value = pdf[reg].iloc[-1] if len(pdf) > 0 else 0
                            future[reg] = last_value
                        else:
                            future[reg] = 0
                
                forecast = predict_prophet(prophet_model, future)
                # Get predictions starting from last_timestamp (current time)
                # Prophet's forecast includes historical data, so find the row for last_timestamp
                forecast_at_last = forecast[forecast['ds'] == last_timestamp]
                if not forecast_at_last.empty:
                    # Start from last_timestamp prediction (includes current time)
                    forecast_from_last = forecast[forecast['ds'] >= last_timestamp].head(horizon_min + 1)
                    f_prophet = pd.Series(forecast_from_last['yhat'].values, index=forecast_from_last['ds'].values)
                else:
                    # Fallback: use tail if exact match not found (shouldn't happen normally)
                    f_prophet = pd.Series(forecast['yhat'].tail(horizon_min + 1).values, index=forecast['ds'].tail(horizon_min + 1).values)
                # Align with forecast_index (may need to resample if frequencies don't match)
                f_prophet = f_prophet.reindex(forecast_index[:len(f_prophet)], method='nearest')
            
            predictions['prophet'] = f_prophet
            
        except Exception as e:
            log(f"Prophet prediction failed: {e}", level=1)
            predictions['prophet'] = None
    
    # --- ARIMA Prediction ---
    if enable_arima and ARIMA_AVAILABLE and 'arima' in models and models['arima'] is not None:
        try:
            arima_model = models['arima']
            
            # ARIMA needs to be updated with latest data for forecasting
            # Use pre-trained order but fit on latest data (minimal update)
            arima_order = (2, 1, 0)  # Default, could be extracted from saved model
            arima_updated = create_arima_model(ts, order=arima_order)
            arima_updated = fit_arima(arima_updated)
            
            # ARIMA forecasts future steps only, so we need to pad with current value
            # Get the last fitted value as the "current" prediction (ARIMA's estimate of current time)
            # Use the model's fitted values to get the prediction for the last timestamp
            try:
                # Get fitted values - the last one is the model's prediction for current time
                fitted_values = arima_updated.fittedvalues
                last_fitted_value = fitted_values.iloc[-1] if len(fitted_values) > 0 else ts.iloc[-1]
            except:
                # Fallback: use last actual value
                last_fitted_value = ts.iloc[-1] if len(ts) > 0 else 0.0
            
            f_arima_future = forecast_arima(arima_updated, horizon_min, last_timestamp, freq='min')
            # Prepend current value to include current time in forecast
            f_arima = pd.Series([last_fitted_value] + f_arima_future.values.tolist(), 
                               index=forecast_index[:len(f_arima_future) + 1])
            
            predictions['arima'] = f_arima
            
        except Exception as e:
            log(f"ARIMA prediction failed: {e}", level=1)
            predictions['arima'] = None
    
    # --- LSTM Prediction ---
    if enable_lstm and LSTM_AVAILABLE and 'lstm' in models and models['lstm'] is not None:
        try:
            lstm_data = models['lstm']
            lstm_model = lstm_data.get('model')
            lstm_scaler = lstm_data.get('scaler')
            
            if lstm_model is not None and lstm_scaler is not None and len(ts) >= lstm_seq_len + horizon_min:
                # Scale data
                scaled = lstm_scaler.transform(ts.values.reshape(-1, 1))
                
                # Use last sequence for prediction
                last_seq = scaled[-lstm_seq_len:].reshape(1, lstm_seq_len, 1)
                lstm_pred = predict_lstm(lstm_model, last_seq, verbose=0)
                lstm_values = lstm_scaler.inverse_transform(lstm_pred)[0]
                
                # Create Series with forecast index (include current time: horizon_min + 1)
                expected_len = horizon_min + 1
                if len(lstm_values) >= expected_len:
                    f_lstm = pd.Series(lstm_values[:expected_len], index=forecast_index[:expected_len])
                else:
                    # Pad with last value if needed
                    padded = np.pad(lstm_values, (0, expected_len - len(lstm_values)), mode='edge')
                    f_lstm = pd.Series(padded, index=forecast_index[:expected_len])
                
                predictions['lstm'] = f_lstm
            else:
                predictions['lstm'] = None
                
        except Exception as e:
            log(f"LSTM prediction failed: {e}", level=1)
            predictions['lstm'] = None
    
    # --- LightGBM Prediction ---
    if enable_lightgbm and LIGHTGBM_AVAILABLE and 'lightgbm' in models and models['lightgbm'] is not None and len(pdf) > 200:
        try:
            lgb_model = models['lightgbm']
            
            # Prepare features (same as training) - use prepare_lightgbm_features for consistency
            from core.feature_engineering import prepare_lightgbm_features
            lgb_features, df_lgb, success = prepare_lightgbm_features(
                pdf.copy(),
                target_col='y',
                timestamp_col='ds',
                available_features=available_features,
                include_lags=True,
                min_data_points=100,
                log_func=log_func
            )
            
            if success and len(df_lgb) >= 100:
                
                if len(lgb_features) >= 4:
                    # Prepare future dataframe with cyclical features (same as training)
                    from core.feature_engineering import add_cyclical_features
                    future_lgb = pd.DataFrame({'ds': forecast_index[:horizon_min]})
                    future_lgb = add_cyclical_features(future_lgb, timestamp_col='ds', log_func=log_func)
                    # Also add non-cyclical temporal features
                    future_lgb = add_temporal_features(future_lgb, timestamp_col='ds')
                    
                    # Calculate step size for lag_day
                    step_minutes = 1
                    if len(pdf) > 2:
                        diff = (pdf['ds'].iloc[1] - pdf['ds'].iloc[0]).total_seconds() / 60
                        step_minutes = int(diff) if diff > 0 else 1
                    steps_per_day = int(1440 / max(1, step_minutes))
                    
                    # Fill lag features for future (use last known values)
                    train_lgb = df_lgb.iloc[-100:].copy()  # Use last 100 points for lag calculation
                    last_y = train_lgb['y'].iloc[-1] if len(train_lgb) > 0 else 0
                    
                    # Lag features
                    future_lgb['lag_1'] = last_y
                    
                    if len(train_lgb) >= 3:
                        lag_3_val = train_lgb['y'].iloc[-3]
                    else:
                        lag_3_val = last_y
                    future_lgb['lag_3'] = lag_3_val
                    
                    if len(train_lgb) >= 6:
                        lag_6_val = train_lgb['y'].iloc[-6]
                    else:
                        lag_6_val = last_y
                    future_lgb['lag_6'] = lag_6_val
                    
                    if len(train_lgb) >= 12:
                        lag_12_val = train_lgb['y'].iloc[-12]
                    else:
                        lag_12_val = last_y
                    future_lgb['lag_12'] = lag_12_val
                    
                    if len(df_lgb) > steps_per_day:
                        lag_day_val = df_lgb['y'].iloc[-steps_per_day]
                    else:
                        lag_day_val = last_y
                    future_lgb['lag_day'] = lag_day_val
                    
                    # Rolling mean features
                    if len(train_lgb) >= 3:
                        rolling_mean_3_val = train_lgb['y'].tail(3).mean()
                    else:
                        rolling_mean_3_val = last_y
                    future_lgb['rolling_mean_3'] = rolling_mean_3_val
                    
                    if len(train_lgb) >= 6:
                        rolling_mean_6_val = train_lgb['y'].tail(6).mean()
                    else:
                        rolling_mean_6_val = last_y
                    future_lgb['rolling_mean_6'] = rolling_mean_6_val
                    
                    if len(train_lgb) >= 12:
                        rolling_mean_12_val = train_lgb['y'].tail(12).mean()
                    else:
                        rolling_mean_12_val = last_y
                    future_lgb['rolling_mean_12'] = rolling_mean_12_val
                    
                    # Add external features (use last known value)
                    if available_features:
                        for feat in available_features:
                            if feat in train_lgb.columns:
                                last_value = train_lgb[feat].iloc[-1] if len(train_lgb) > 0 else 0
                                future_lgb[feat] = last_value
                            elif feat in pdf.columns:
                                last_value = pdf[feat].iloc[-1] if len(pdf) > 0 else 0
                                future_lgb[feat] = last_value
                    
                    # Prepare features for prediction
                    X_future = future_lgb[lgb_features].fillna(0)
                    
                    # Predict
                    lgb_pred = predict_lightgbm(lgb_model, X_future.values)
                    # Include current time: use horizon_min + 1
                    expected_len = horizon_min + 1
                    f_lightgbm = pd.Series(lgb_pred[:expected_len] if len(lgb_pred) >= expected_len else lgb_pred, 
                                         index=forecast_index[:min(expected_len, len(lgb_pred))])
                    
                    predictions['lightgbm'] = f_lightgbm
                else:
                    predictions['lightgbm'] = None
            else:
                predictions['lightgbm'] = None
                
        except Exception as e:
            log(f"LightGBM prediction failed: {e}", level=1)
            predictions['lightgbm'] = None
    
    # --- Ensemble Combination ---
    active_predictions = []
    if predictions.get('prophet') is not None:
        active_predictions.append(predictions['prophet'])
    if predictions.get('arima') is not None:
        active_predictions.append(predictions['arima'])
    if predictions.get('lstm') is not None:
        active_predictions.append(predictions['lstm'])
    if predictions.get('lightgbm') is not None:
        active_predictions.append(predictions['lightgbm'])
    
    if len(active_predictions) > 0:
        # Align all predictions to same index and length
        # Use forecast_index which includes current time (horizon_min + 1 periods)
        base_index = forecast_index
        aligned = []
        for pred in active_predictions:
            # Keep all predictions including current time (horizon_min + 1)
            expected_len = horizon_min + 1
            if len(pred) == expected_len:
                aligned.append(pd.Series(pred.values, index=base_index))
            else:
                # Pad or truncate to expected_len (horizon_min + 1 to include current time)
                if len(pred) < expected_len:
                    padded = np.pad(pred.values, (0, expected_len - len(pred)), mode='edge')
                    aligned.append(pd.Series(padded, index=base_index))
                else:
                    aligned.append(pd.Series(pred.values[:expected_len], index=base_index))
        
        # Simple average
        ensemble = sum(aligned) / len(aligned)
        predictions['ensemble'] = ensemble
    else:
        # Fallback: use first available prediction or create empty series
        if predictions.get('prophet') is not None:
            predictions['ensemble'] = predictions['prophet']
        elif predictions.get('arima') is not None:
            predictions['ensemble'] = predictions['arima']
        else:
            predictions['ensemble'] = pd.Series(dtype=float)
    
    return predictions

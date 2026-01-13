"""
Forecast Update Module - Single Implementation

Orchestrates forecast mode minimal updates for all algorithms using flags.
Calls algorithm modules (prophet, arima, lstm, lightgbm) based on flags.

Extracted from working --training --parallel code: generate_forecast_from_cached_model()
Minimal updates preserve learned patterns while incorporating recent trends.

Update strategies per algorithm:
- Prophet: Last 7 days (preserves seasonality, incorporates trends)
- ARIMA: Rolling window 14 days (optimized - was full data)
- LSTM: Last 2 days, 2 epochs fine-tuning
- LightGBM: Last 7 days (uses cached model - no refitting)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List

# Import algorithm modules
from algorithms.prophet import (
    create_prophet_model, add_regressor_to_prophet,
    add_monthly_seasonality_to_prophet, fit_prophet,
    has_sufficient_data_for_monthly_seasonality, PROPHET_AVAILABLE
)
from algorithms.arima import (
    create_arima_model, fit_arima, ARIMA_AVAILABLE
)
from algorithms.lstm import (
    create_scaler, fit_lstm, LSTM_AVAILABLE
)
from algorithms.lightgbm import (
    create_lightgbm_model, fit_lightgbm, LIGHTGBM_AVAILABLE
)

# Import feature engineering
from core.feature_engineering import add_temporal_features, add_lag_features


def update_forecast_ensemble(
    pdf: pd.DataFrame,
    ts: pd.Series,
    saved_models: Dict[str, Any],
    saved_params: Optional[Dict[str, Any]] = None,
    available_features: Optional[List[str]] = None,
    lstm_seq_len: Optional[int] = None,
    horizon_min: int = 1440,
    # Algorithm flags (deprecated - use config instead)
    enable_prophet: Optional[bool] = None,
    enable_arima: Optional[bool] = None,
    enable_lstm: Optional[bool] = None,
    enable_lightgbm: Optional[bool] = None,
    model_type: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    log_func: Optional[callable] = None
) -> Dict[str, Any]:
    """
    Update ensemble models for forecast mode - SINGLE IMPLEMENTATION.
    
    Extracted from working generate_forecast_from_cached_model().
    Uses flags to enable/disable algorithms (from config if provided).
    
    Args:
        pdf: Preprocessed dataframe with 'ds' and 'y' columns (latest data)
        ts: Time series (indexed by timestamp) - full data for ARIMA
        saved_models: Dictionary with saved models:
            - 'prophet': Prophet model (or None)
            - 'arima': ARIMA model data dict (or None)
            - 'lstm': Dict with 'model' and 'scaler' (or None)
            - 'lightgbm': LightGBM model (or None)
        saved_params: Dictionary with saved parameters:
            - 'prophet_params': Prophet parameters dict
        available_features: List of available feature names
        lstm_seq_len: LSTM sequence length (from config if not provided)
        horizon_min: Forecast horizon in minutes
        enable_prophet, enable_arima, enable_lstm, enable_lightgbm: Algorithm flags (from config if not provided)
        model_type: Model type for config lookup ('cpu', 'memory', 'io', 'disk', 'ensemble')
        config: Optional pre-loaded config (loads from file if not provided)
        log_func: Optional logging function
    
    Returns:
        Dictionary with updated models:
        {
            'prophet': updated_model or None,
            'arima': updated_model or None,
            'lstm': {'model': updated_model, 'scaler': scaler} or None,
            'lightgbm': updated_model or None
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
    
    updated_models = {}
    
    # --- Prophet Minimal Update ---
    if enable_prophet and PROPHET_AVAILABLE:
        try:
            prophet_params = saved_params.get('prophet_params') if saved_params else None
            
            if prophet_params:
                # Create new Prophet model with same structure, fit on recent data
                m_updated = create_prophet_model(
                    daily_seasonality=prophet_params.get('daily_seasonality', True),
                    weekly_seasonality=prophet_params.get('weekly_seasonality', True),
                    changepoint_prior_scale=prophet_params.get('changepoint_prior_scale', 0.05),
                    n_changepoints=10  # Optimized for speed (30-40% faster)
                )
                
                # Add regressors
                add_regressor_to_prophet(m_updated, 'hour')
                add_regressor_to_prophet(m_updated, 'is_weekend')
                saved_regressors = prophet_params.get('regressors', [])
                
                # Check which regressors are actually available in the dataframe
                available_regressors = []
                missing_regressors = []
                for reg in saved_regressors:
                    if reg not in ['hour', 'is_weekend']:
                        if reg in pdf.columns:
                            available_regressors.append(reg)
                            add_regressor_to_prophet(m_updated, reg)
                        else:
                            missing_regressors.append(reg)
                
                # If any regressors are missing, add them as zeros to the dataframe
                # This ensures Prophet can fit the model even if features weren't provided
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
                # Optimize: Use iloc for faster slicing instead of tail()
                recent_size = min(len(pdf), 7*24*60)  # Last 7 days or all if less
                if recent_size >= 50:  # Only update if we have enough recent data
                    # Use iloc for faster slicing (avoids creating intermediate Series)
                    recent_data = pdf.iloc[-recent_size:] if recent_size < len(pdf) else pdf
                    fit_prophet(m_updated, recent_data)
                    updated_models['prophet'] = m_updated
                    log("Prophet minimal update completed (last 7 days)", level=2)
                else:
                    # Not enough recent data, use saved model as-is
                    updated_models['prophet'] = saved_models.get('prophet')
                    log("Prophet: Not enough recent data for update, using saved model", level=2)
            else:
                # No saved params, use saved model as-is
                updated_models['prophet'] = saved_models.get('prophet')
                log("Prophet: No saved params, using saved model as-is", level=2)
                
        except Exception as e:
            log(f"Prophet minimal update failed: {e}, using saved model", level=1)
            updated_models['prophet'] = saved_models.get('prophet')
    
    # --- ARIMA Minimal Update ---
    if enable_arima and ARIMA_AVAILABLE:
        try:
            arima_data = saved_models.get('arima')
            
            if arima_data and isinstance(arima_data, dict):
                cached_order = arima_data.get('order', (2, 1, 0))
                cached_model = arima_data.get('model')
                
                # OPTIMIZATION: Use rolling window approach for ARIMA
                # Instead of fitting on full data every time, use last 14 days (2 weeks)
                # This maintains stationarity while being much faster than full data
                # ARIMA needs sufficient data for stationarity, but 14 days is usually enough
                window_size = min(len(ts), 14*24*60)  # 14 days or all if less
                if window_size >= 100:  # Need at least 100 points for ARIMA
                    ts_window = ts.iloc[-window_size:] if window_size < len(ts) else ts
                    arima_updated = create_arima_model(ts_window, order=cached_order)
                    arima_updated = fit_arima(arima_updated)
                    
                    updated_models['arima'] = {
                        'model': arima_updated,
                        'order': cached_order
                    }
                    log(f"ARIMA minimal update completed (rolling window: {window_size} points)", level=2)
                else:
                    # Not enough data, use cached model as-is
                    updated_models['arima'] = arima_data
                    log("ARIMA: Not enough data for update, using cached model", level=2)
            else:
                # No saved ARIMA, create new one (use rolling window for speed)
                window_size = min(len(ts), 14*24*60)  # 14 days or all if less
                if window_size >= 100:
                    ts_window = ts.iloc[-window_size:] if window_size < len(ts) else ts
                    arima_updated = create_arima_model(ts_window, order=(2, 1, 0))
                    arima_updated = fit_arima(arima_updated)
                    updated_models['arima'] = {
                        'model': arima_updated,
                        'order': (2, 1, 0)
                    }
                    log(f"ARIMA: No saved model, created new (rolling window: {window_size} points)", level=2)
                else:
                    updated_models['arima'] = None
                    log("ARIMA: Not enough data to create model", level=2)
                
        except Exception as e:
            log(f"ARIMA minimal update failed: {e}", level=1)
            updated_models['arima'] = saved_models.get('arima')
    else:
        # ARIMA disabled (e.g., for unified correlated models)
        updated_models['arima'] = None
    
    # --- LSTM Minimal Update (Fine-tuning) ---
    if enable_lstm and LSTM_AVAILABLE:
        try:
            lstm_data = saved_models.get('lstm')
            
            if lstm_data and isinstance(lstm_data, dict):
                cached_lstm_model = lstm_data.get('model')
                cached_lstm_scaler = lstm_data.get('scaler')
                
                if (cached_lstm_model is not None and cached_lstm_scaler is not None and 
                    len(ts) >= lstm_seq_len + horizon_min):
                    
                    # Prepare data for minimal fine-tuning (use recent data only)
                    scaled = cached_lstm_scaler.transform(ts.values.reshape(-1, 1))
                    # Use recent data (last 2 days) for fine-tuning - minimal update
                    # Optimize: Use iloc for faster slicing
                    recent_size = min(len(scaled), 2*24*60)  # Last 2 days or all if less
                    recent_scaled = scaled[-recent_size:] if recent_size < len(scaled) else scaled
                    
                    X_fine, y_fine = [], []
                    for i in range(lstm_seq_len, len(recent_scaled) - horizon_min):
                        X_fine.append(recent_scaled[i-lstm_seq_len:i])
                        y_fine.append(recent_scaled[i:i+horizon_min])
                    
                    if X_fine:
                        X_fine, y_fine = np.array(X_fine), np.array(y_fine)
                        # Minimal fine-tuning: just 2 epochs on recent data
                        # This adapts the pre-trained model to recent trends without losing learned patterns
                        try:
                            fit_lstm(
                                cached_lstm_model, X_fine, y_fine,
                                epochs=2, batch_size=min(32, len(X_fine)), verbose=0
                            )
                            log("LSTM minimal fine-tuning completed (2 epochs on last 2 days)", level=2)
                        except Exception as fine_tune_error:
                            log(f"LSTM fine-tuning failed, using pre-trained model as-is: {fine_tune_error}", level=1)
                    
                    updated_models['lstm'] = {
                        'model': cached_lstm_model,
                        'scaler': cached_lstm_scaler
                    }
                else:
                    # Not enough data or missing model/scaler
                    updated_models['lstm'] = saved_models.get('lstm')
                    log("LSTM: Not enough data or missing model/scaler, using saved model", level=2)
            else:
                # No saved LSTM
                updated_models['lstm'] = saved_models.get('lstm')
                log("LSTM: No saved model, skipping update", level=2)
                
        except Exception as e:
            log(f"LSTM minimal update failed: {e}", level=1)
            updated_models['lstm'] = saved_models.get('lstm')
    
    # --- LightGBM Minimal Update ---
    if enable_lightgbm and LIGHTGBM_AVAILABLE and len(pdf) > 200:
        try:
            lgb_model = saved_models.get('lightgbm')
            
            if lgb_model is not None:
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
                        # Use recent data (last 7 days) for minimal update
                        # Optimize: Use iloc for faster slicing
                        recent_size = min(len(df_lgb), 7*24*60)
                        recent_lgb = df_lgb.iloc[-recent_size:] if recent_size < len(df_lgb) else df_lgb
                        
                        if len(recent_lgb) >= 100:
                            X_recent = recent_lgb[lgb_features].fillna(0)
                            y_recent = recent_lgb['y'].values
                            
                            # Minimal update: fit on recent data only
                            # Note: This is a simplified approach - in practice, you might want to
                            # fine-tune the existing model rather than refit from scratch
                            # For now, we'll use the saved model as-is (LightGBM doesn't support incremental updates easily)
                            # In a production system, you might want to implement incremental learning
                            updated_models['lightgbm'] = lgb_model
                            log("LightGBM: Using saved model (incremental update not implemented)", level=2)
                        else:
                            updated_models['lightgbm'] = lgb_model
                    else:
                        updated_models['lightgbm'] = lgb_model
                else:
                    updated_models['lightgbm'] = lgb_model
            else:
                updated_models['lightgbm'] = None
                log("LightGBM: No saved model, skipping update", level=2)
                
        except Exception as e:
            log(f"LightGBM minimal update failed: {e}", level=1)
            updated_models['lightgbm'] = saved_models.get('lightgbm')
    
    return updated_models

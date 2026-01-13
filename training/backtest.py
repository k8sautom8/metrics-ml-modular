"""
Backtest Module - Single Implementation

Orchestrates backtesting for all algorithms using flags.
Calls algorithm modules (prophet, arima, lstm, lightgbm) based on flags.

Extracted from working --training --parallel code: build_ensemble_forecast_model() backtest section
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Import algorithm modules
from algorithms.prophet import (
    create_prophet_model, add_regressor_to_prophet, 
    add_monthly_seasonality_to_prophet, fit_prophet,
    make_future_dataframe_prophet, predict_prophet,
    has_sufficient_data_for_monthly_seasonality, PROPHET_AVAILABLE
)
from algorithms.arima import (
    create_arima_model, fit_arima, get_forecast_arima, ARIMA_AVAILABLE
)
from algorithms.lstm import (
    create_lstm_model, create_scaler, fit_lstm, predict_lstm, LSTM_AVAILABLE
)
from algorithms.lightgbm import (
    create_lightgbm_model, fit_lightgbm, predict_lightgbm, LIGHTGBM_AVAILABLE
)

# Import feature engineering
from core.feature_engineering import add_temporal_features, add_lag_features


def calculate_model_confidence(mae: float, smape: Optional[float], signal_name: Optional[str] = None) -> int:
    """
    Calculate confidence level (1-10, where 1 is highest confidence).
    Based on both MAE and SMAPE, with special handling for small values where SMAPE can be misleading.
    Uses context-aware thresholds for specific metric types (NET_TX_BW, DISK_IO_WAIT, etc.).
    
    SMAPE (Symmetric MAPE) is bounded between 0% and 200%, making it more robust than traditional MAPE.
    The thresholds are calibrated for SMAPE's bounded, symmetric nature.
    
    Args:
        mae: Mean Absolute Error
        smape: Symmetric Mean Absolute Percentage Error (can be None or NaN)
        signal_name: Optional signal name (e.g., 'NET_TX_BW', 'DISK_IO_WAIT') for context-aware thresholds
    
    Returns:
        int: Confidence level from 1 (highest) to 10 (lowest)
    """
    if pd.isna(mae) or np.isinf(mae):
        return 10  # Lowest confidence if MAE is invalid
    
    signal_upper = (signal_name or '').upper()
    
    # For NET_TX_BW, use relative error rate (MAE relative to typical traffic) for confidence
    # This aligns with the Error column calculation and provides meaningful confidence
    if 'NET_TX_BW' in signal_upper or 'NET TX BW' in signal_upper:
        # Calculate error rate relative to 50 MB/s (same as Error column)
        traffic_mb = 50
        traffic_bytes = traffic_mb * 1e6
        error_rate_pct = (mae / traffic_bytes) * 100
        
        # Use error rate for confidence (0.1% error = excellent, 1% error = good, etc.)
        if error_rate_pct < 0.1:
            return 1  # Excellent - < 0.1% error
        elif error_rate_pct < 0.5:
            return 2  # Excellent - 0.1-0.5% error
        elif error_rate_pct < 1.0:
            return 3  # Good - 0.5-1% error
        elif error_rate_pct < 2.0:
            return 4  # Good - 1-2% error
        elif error_rate_pct < 5.0:
            return 5  # Moderate - 2-5% error
        elif error_rate_pct < 10.0:
            return 6  # Moderate - 5-10% error
        elif error_rate_pct < 20.0:
            return 7  # Low - 10-20% error
        elif error_rate_pct < 50.0:
            return 8  # Low - 20-50% error
        elif error_rate_pct < 100.0:
            return 9  # Very Low - 50-100% error
        else:
            return 10  # Very Low - > 100% error
    
    # Calculate confidence based on SMAPE if available (SMAPE is more reliable for relative error)
    # BUT: Skip SMAPE if it's inflated (SMAPE > 50% with MAE < 0.01 indicates small-value inflation)
    smape_conf = None
    smape_is_inflated = False
    if not (pd.isna(smape) or np.isinf(smape) or smape <= 0):
        # Check if SMAPE is inflated (common for very small values like DISK_IO_WAIT ratios)
        # When actual values are tiny (e.g., 0.01), SMAPE denominator is small, making percentage error appear huge
        # even though absolute error (MAE) is tiny. In these cases, trust MAE instead.
        if smape > 50 and mae < 0.01:
            smape_is_inflated = True
            # Don't use SMAPE for confidence when inflated - it's misleading
        else:
            # Use SMAPE for confidence scoring (SMAPE is bounded 0-200%)
            # Thresholds calibrated for SMAPE's bounded, symmetric nature.
            # Quality labels (as displayed by format_confidence):
            # - Confidence 1-2: "Excellent"
            # - Confidence 3-4: "Good"
            # - Confidence 5-6: "Moderate"
            # - Confidence 7-8: "Low"
            # - Confidence 9-10: "Very Low"
            if smape < 5:
                smape_conf = 1  # Excellent - < 5% error
            elif smape < 10:
                smape_conf = 2  # Excellent - 5-10% error
            elif smape < 15:
                smape_conf = 3  # Good - 10-15% error
            elif smape < 20:
                smape_conf = 4  # Good - 15-20% error
            elif smape < 30:
                smape_conf = 5  # Moderate - 20-30% error
            elif smape < 40:
                smape_conf = 6  # Moderate - 30-40% error
            elif smape < 50:
                smape_conf = 7  # Low - 40-50% error
            elif smape < 70:
                smape_conf = 8  # Low - 50-70% error
            elif smape < 100:
                smape_conf = 9  # Very Low - 70-100% error
            else:
                smape_conf = 10  # Very Low - > 100% error (approaching SMAPE's 200% bound)
    
    # Calculate confidence based on MAE (fallback or for very small values where SMAPE might be misleading)
    # Note: These thresholds are for normalized metrics (0-1 range) like CPU, memory, disk usage
    mae_conf = None
    if mae < 0.001:
        mae_conf = 1  # Highest confidence - extremely small absolute error
    elif mae < 0.005:
        mae_conf = 2  # Very high confidence
    elif mae < 0.01:
        mae_conf = 3  # High confidence
    elif mae < 0.05:
        mae_conf = 4
    elif mae < 0.1:
        mae_conf = 5
    elif mae < 0.5:
        mae_conf = 6
    elif mae < 1.0:
        mae_conf = 7
    elif mae < 5.0:
        mae_conf = 8
    elif mae < 10.0:
        mae_conf = 9
    else:
        mae_conf = 10
    
    # Use the better (lower) confidence score, but ignore SMAPE if it's inflated
    # When SMAPE is inflated (small values), trust MAE instead
    if smape_is_inflated:
        # SMAPE is misleading for small values - trust MAE only
        return mae_conf
    elif smape_conf is not None:
        # SMAPE is valid - use it, prioritizing excellent scores
        # If SMAPE indicates excellent performance (< 10%), trust it over MAE
        # Otherwise, use the minimum (best) of both
        if smape_conf <= 2:
            return smape_conf  # Trust excellent SMAPE scores
        else:
            return min(smape_conf, mae_conf)  # Use the better of the two
    else:
        return mae_conf  # Fallback to MAE if SMAPE unavailable


def calculate_smape(actual, predicted):
    """
    Calculate Symmetric Mean Absolute Percentage Error (SMAPE).
    
    This metric bounds the error and is robust to near-zero actual values.
    
    Args:
        actual: Actual values (Series or array-like)
        predicted: Predicted values (Series or array-like)
    
    Returns:
        float: SMAPE percentage (or 0.0 if cannot calculate)
    """
    if len(actual) == 0:
        return 0.0
    
    # Convert to numpy arrays
    actual = np.array(actual)
    predicted = np.array(predicted)
    
    # The SMAPE formula
    numerator = np.abs(actual - predicted)
    denominator = (np.abs(actual) + np.abs(predicted)) / 2.0
    
    # Handle near-zero denominators by masking or using a tiny epsilon
    valid_mask = denominator > 1e-7
    if valid_mask.sum() == 0:
        return 0.0  # No valid data points
        
    return np.mean(numerator[valid_mask] / denominator[valid_mask]) * 100


# Alias for backward compatibility (will be removed after all references updated)
def calculate_mape(actual, predicted):
    """Deprecated: Use calculate_smape instead."""
    return calculate_smape(actual, predicted)


def backtest_ensemble(
    train: pd.DataFrame,
    test_ts: pd.Series,
    pdf: pd.DataFrame,
    available_features: Optional[List[str]] = None,
    context: Optional[Dict[str, Any]] = None,
    lstm_seq_len: Optional[int] = None,
    skip_arima_for_unified: bool = False,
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
    Backtest ensemble models - SINGLE IMPLEMENTATION.
    
    Extracted from working build_ensemble_forecast_model() backtest section.
    Uses flags to enable/disable algorithms (from config if provided).
    
    Args:
        train: Training dataframe with 'ds' and 'y' columns
        test_ts: Test time series (indexed by timestamp)
        pdf: Full preprocessed dataframe (for LightGBM lag features)
        available_features: List of available feature names
        context: Optional context dict (for skipping ARIMA for unified models)
        lstm_seq_len: LSTM sequence length (from config if not provided)
        skip_arima_for_unified: Skip ARIMA for unified correlated models
        enable_prophet, enable_arima, enable_lstm, enable_lightgbm: Algorithm flags (from config if not provided)
        model_type: Model type for config lookup ('cpu', 'memory', 'io', 'disk', 'ensemble')
        config: Optional pre-loaded config (loads from file if not provided)
        log_func: Optional logging function
    
    Returns:
        Dictionary with backtest metrics:
        {
            'mae_ensemble': float,
            'mae_prophet': float,
            'mae_arima': float,
            'mae_lstm': float,
            'mae_lightgbm': float,
            'mape_ensemble': float,
            'mape_prophet': float,
            'mape_arima': float,
            'mape_lstm': float,
            'mape_lightgbm': float,
            'confidence_ensemble': int,
            'confidence_prophet': int,
            'confidence_arima': int,
            'confidence_lstm': int,
            'confidence_lightgbm': int,
            'predictions': {
                'prophet': Series,
                'arima': Series,
                'lstm': Series,
                'lightgbm': Series,
                'ensemble': Series
            }
        }
    """
    # Import config functions (needed regardless of whether config is provided)
    from core.model_config import load_model_config, is_model_enabled, get_hyperparameter
    
    # Load config if not provided (single source of truth)
    if config is None:
        config = load_model_config()
    
    # Determine model_type from context if not provided
    if model_type is None and context:
        signal = context.get('signal', '').upper()
        if 'CPU' in signal:
            model_type = 'cpu'
        elif 'MEMORY' in signal:
            model_type = 'memory'
        elif 'IO' in signal or 'NETWORK' in signal:
            model_type = 'io'
        elif 'DISK' in signal:
            model_type = 'disk'
        elif 'UNIFIED' in signal or 'ENSEMBLE' in signal:
            model_type = 'ensemble'
        else:
            model_type = 'ensemble'  # Default
    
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
    test_mean = test_ts.mean() if not test_ts.empty else 0.0
    if pd.isna(test_mean) or np.isinf(test_mean):
        test_mean = 0.0
    
    # Clean test_ts
    test_ts_clean = pd.to_numeric(test_ts, errors='coerce').replace([np.inf, -np.inf], np.nan)
    
    # --- Prophet Backtest ---
    p_back = None
    if enable_prophet and PROPHET_AVAILABLE and len(test_ts) >= 50:
        try:
            # Create Prophet model (same as training) - use config hyperparameters
            daily_seasonality = get_hyperparameter('prophet', 'daily_seasonality', model_type, config)
            if daily_seasonality is None:
                daily_seasonality = True  # Default fallback
            weekly_seasonality = get_hyperparameter('prophet', 'weekly_seasonality', model_type, config)
            if weekly_seasonality is None:
                weekly_seasonality = True  # Default fallback
            changepoint_prior_scale = get_hyperparameter('prophet', 'changepoint_prior_scale', model_type, config)
            if changepoint_prior_scale is None:
                changepoint_prior_scale = 0.05  # Default fallback
            
            mb = create_prophet_model(
                daily_seasonality=daily_seasonality,
                weekly_seasonality=weekly_seasonality,
                changepoint_prior_scale=changepoint_prior_scale
            )
            
            # Add regressors
            add_regressor_to_prophet(mb, 'hour')
            add_regressor_to_prophet(mb, 'is_weekend')
            if available_features:
                for feat in available_features:
                    if feat in train.columns:
                        add_regressor_to_prophet(mb, feat)
            
            # Add monthly seasonality if sufficient data
            if has_sufficient_data_for_monthly_seasonality(train, min_days=30):
                add_monthly_seasonality_to_prophet(mb)
            
            # Prepare training data
            train_b = train.copy()
            train_b = add_temporal_features(train_b, timestamp_col='ds')
            
            # Fit model
            fit_prophet(mb, train_b)
            
            # Generate future dataframe for test period
            fut_b = make_future_dataframe_prophet(mb, periods=len(test_ts), freq='min')
            fut_b = add_temporal_features(fut_b, timestamp_col='ds')
            
            # Add feature values to future dataframe (use last known values)
            if available_features:
                for feat in available_features:
                    if feat in train_b.columns:
                        last_value = train_b[feat].iloc[-1] if len(train_b) > 0 else 0
                        fut_b[feat] = last_value
            
            # Predict
            prophet_pred_full = predict_prophet(mb, fut_b).set_index('ds')
            p_back_raw = prophet_pred_full.reindex(test_ts.index, method='nearest')['yhat']
            p_back = pd.to_numeric(p_back_raw, errors='coerce').replace([np.inf, -np.inf], np.nan)
            
            # Check if all NaN or constant
            if p_back is not None and len(p_back) > 0:
                if p_back.isna().all():
                    p_back = None
                elif p_back.nunique() == 1:
                    log(f"Warning: Prophet backtest produced constant predictions", level=1)
            
        except Exception as e:
            log(f"Prophet backtest failed: {e}", level=1)
            p_back = None
    
    # Fallback for Prophet
    if p_back is None or (len(p_back) > 0 and p_back.isna().all()):
        fallback_value = train.set_index('ds')['y'].mean() if not train.empty else test_mean
        if pd.isna(fallback_value) or np.isinf(fallback_value):
            fallback_value = test_mean
        p_back = pd.Series([fallback_value] * len(test_ts), index=test_ts.index)
    
    p_back_clean = pd.to_numeric(p_back, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(test_mean)
    predictions['prophet'] = p_back_clean
    
    # --- ARIMA Backtest ---
    a_pred = None
    if enable_arima and ARIMA_AVAILABLE and not skip_arima_for_unified:
        train_ts = train.set_index('ds')['y']
        train_std = train_ts.std()
        
        if len(train_ts) >= 10 and train_std >= 1e-10:
            try:
                # Try ARIMA(2,1,0) first
                a_model = create_arima_model(train_ts, order=(2, 1, 0))
                a_model = fit_arima(a_model)
                
                # Try get_forecast() first
                try:
                    forecast_result = get_forecast_arima(a_model, len(test_ts))
                    a_pred_raw = forecast_result.predicted_mean
                except:
                    # Fallback to forecast()
                    a_pred_raw = a_model.forecast(steps=len(test_ts))
                
                if a_pred_raw is not None:
                    a_pred = pd.Series(a_pred_raw, index=test_ts.index)
                    a_pred = pd.to_numeric(a_pred, errors='coerce').replace([np.inf, -np.inf], np.nan)
                    
            except Exception as e:
                log(f"ARIMA backtest failed: {e}", level=1)
                a_pred = None
    
    # Fallback for ARIMA
    if a_pred is None or (len(a_pred) > 0 and a_pred.isna().all()):
        fallback_value = train.set_index('ds')['y'].mean() if not train.empty else test_mean
        if pd.isna(fallback_value) or np.isinf(fallback_value):
            fallback_value = test_mean
        a_pred = pd.Series([fallback_value] * len(test_ts), index=test_ts.index)
    
    a_pred_clean = pd.to_numeric(a_pred, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(test_mean)
    predictions['arima'] = a_pred_clean
    
    # --- LSTM Backtest ---
    l_back = None
    lstm_backtest_active = False
    if enable_lstm and LSTM_AVAILABLE and len(train) > lstm_seq_len + len(test_ts):
        try:
            train_ts = train.set_index('ds')['y']
            scaler_b = create_scaler()
            values = train_ts.values.reshape(-1, 1)
            scaled_b = scaler_b.fit_transform(values)
            
            # Prepare sequences
            Xb, yb = [], []
            for i in range(lstm_seq_len, len(scaled_b) - len(test_ts)):
                Xb.append(scaled_b[i-lstm_seq_len:i])
                yb.append(scaled_b[i:i + len(test_ts)])
            
            if Xb:
                Xb, yb = np.array(Xb), np.array(yb)
                model_b = create_lstm_model(lstm_seq_len, len(test_ts), units=50)
                fit_lstm(model_b, Xb, yb, epochs=5, batch_size=32, verbose=0)
                
                # Predict
                last_seq = scaled_b[-lstm_seq_len:].reshape(1, lstm_seq_len, 1)
                l_pred = predict_lstm(model_b, last_seq, verbose=0)
                l_back = pd.Series(scaler_b.inverse_transform(l_pred)[0], index=test_ts.index)
                l_back = pd.to_numeric(l_back, errors='coerce').replace([np.inf, -np.inf], np.nan)
                lstm_backtest_active = True
                
        except Exception as e:
            log(f"LSTM backtest failed: {e}", level=1)
            l_back = None
    
    # Fallback for LSTM
    if l_back is None:
        l_back = a_pred_clean.copy()
    
    l_back_clean = pd.to_numeric(l_back, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(test_mean)
    predictions['lstm'] = l_back_clean
    
    # --- LightGBM Backtest ---
    lg_back = None
    lightgbm_backtest_active = False
    if enable_lightgbm and LIGHTGBM_AVAILABLE and len(train) > 200:
        try:
            # Prepare features with cyclical encoding (sine/cosine) + lags (same as training)
            from core.feature_engineering import prepare_lightgbm_features
            lgb_features, df_lgb_backtest, success = prepare_lightgbm_features(
                pdf.copy(),
                target_col='y',
                timestamp_col='ds',
                available_features=available_features,
                include_lags=True,
                min_data_points=200,
                log_func=log_func  # Pass log_func for verbose output
            )
            
            if success and len(df_lgb_backtest) >= 100:
                # lgb_features already includes cyclical features (hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, day_of_month_sin, day_of_month_cos)
                # plus is_weekend, lag features, and external features
                
                # Validate and log features for LightGBM backtest
                cyclical_features = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
                cyclical_present = [f for f in cyclical_features if f in lgb_features]
                if log_func:
                    log_func(f"  ✓ LightGBM backtest features: {len(lgb_features)} total", level=2)
                    log_func(f"  ✓ Cyclical features (sine/cosine): {', '.join(cyclical_present) if cyclical_present else 'MISSING!'}", level=2)
                
                if len(lgb_features) >= 4:
                    # Train/test split for backtest
                    split_idx_lgb = int(len(df_lgb_backtest) * 0.8)
                    train_lgb = df_lgb_backtest.iloc[:split_idx_lgb].copy()
                    test_lgb = df_lgb_backtest.iloc[split_idx_lgb:].copy()
                    
                    if len(test_lgb) > 0:
                        X_train = train_lgb[lgb_features].fillna(0)
                        y_train = train_lgb['y'].values
                        X_test = test_lgb[lgb_features].fillna(0)
                        
                        # Create and fit model
                        n_samples = len(X_train)
                        lgb_model = create_lightgbm_model(n_samples=n_samples)
                        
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
                        
                        # Predict on test
                        lg_pred = predict_lightgbm(lgb_model, X_test.values)
                        
                        # Align to test_ts index
                        if len(test_lgb) > 0:
                            lg_back = pd.Series(lg_pred, index=test_lgb['ds'].values)
                            lg_back = lg_back.reindex(test_ts.index, method='nearest')
                            lg_back = pd.to_numeric(lg_back, errors='coerce').replace([np.inf, -np.inf], np.nan)
                            lightgbm_backtest_active = True
                            
        except Exception as e:
            log(f"LightGBM backtest failed: {e}", level=1)
            lg_back = None
    
    # Fallback for LightGBM
    if lg_back is None:
        lg_back = None  # Don't create fallback - skip if not available
    
    lg_back_clean = None
    if lg_back is not None:
        lg_back_clean = pd.to_numeric(lg_back, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(test_mean)
        predictions['lightgbm'] = lg_back_clean
    
    # --- Ensemble Backtest ---
    # Combine active models
    active_models = [p_back_clean, a_pred_clean]
    if lstm_backtest_active and l_back_clean is not None:
        active_models.append(l_back_clean)
    if lightgbm_backtest_active and lg_back_clean is not None:
        active_models.append(lg_back_clean)
    
    # Ensure all have same index
    for i, pred in enumerate(active_models):
        if pred is not None:
            active_models[i] = pred.reindex(test_ts.index, fill_value=test_mean)
    
    # Calculate ensemble
    ens_pred = sum(active_models) / len(active_models)
    ens_pred = pd.to_numeric(ens_pred, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(test_mean)
    predictions['ensemble'] = ens_pred
    
    # --- Calculate Metrics ---
    # Align all series and drop rows where test has NaN
    valid_mask = ~test_ts_clean.isna()
    if valid_mask.sum() > 0:
        test_valid = test_ts_clean[valid_mask]
        ens_valid = ens_pred[valid_mask]
        p_back_valid = p_back_clean[valid_mask]
        a_pred_valid = a_pred_clean[valid_mask]
        l_back_valid = l_back_clean[valid_mask]
        lg_back_valid = lg_back_clean[valid_mask] if lg_back_clean is not None else None
        
        # Calculate MAE, RMSE, and MAPE for each model
        mae_ens = mean_absolute_error(test_valid, ens_valid) if len(ens_valid) > 0 else np.nan
        rmse_ens = np.sqrt(mean_squared_error(test_valid, ens_valid)) if len(ens_valid) > 0 else np.nan
        smape_ens = calculate_smape(test_valid, ens_valid)
        
        mae_prophet = mean_absolute_error(test_valid, p_back_valid) if len(p_back_valid) > 0 else np.nan
        rmse_prophet = np.sqrt(mean_squared_error(test_valid, p_back_valid)) if len(p_back_valid) > 0 else np.nan
        smape_prophet = calculate_smape(test_valid, p_back_valid)
        
        mae_arima = mean_absolute_error(test_valid, a_pred_valid) if len(a_pred_valid) > 0 else np.nan
        rmse_arima = np.sqrt(mean_squared_error(test_valid, a_pred_valid)) if len(a_pred_valid) > 0 else np.nan
        smape_arima = calculate_smape(test_valid, a_pred_valid)
        
        mae_lstm = mean_absolute_error(test_valid, l_back_valid) if lstm_backtest_active and len(l_back_valid) > 0 else np.nan
        rmse_lstm = np.sqrt(mean_squared_error(test_valid, l_back_valid)) if lstm_backtest_active and len(l_back_valid) > 0 else np.nan
        smape_lstm = calculate_smape(test_valid, l_back_valid) if lstm_backtest_active else np.nan
        
        mae_lightgbm = mean_absolute_error(test_valid, lg_back_valid) if lightgbm_backtest_active and lg_back_valid is not None and len(lg_back_valid) > 0 else np.nan
        rmse_lightgbm = np.sqrt(mean_squared_error(test_valid, lg_back_valid)) if lightgbm_backtest_active and lg_back_valid is not None and len(lg_back_valid) > 0 else np.nan
        smape_lightgbm = calculate_smape(test_valid, lg_back_valid) if lightgbm_backtest_active and lg_back_valid is not None else np.nan
    else:
        mae_ens = mae_prophet = mae_arima = mae_lstm = mae_lightgbm = np.nan
        rmse_ens = rmse_prophet = rmse_arima = rmse_lstm = rmse_lightgbm = np.nan
        smape_ens = smape_prophet = smape_arima = smape_lstm = smape_lightgbm = np.nan
    
    # Calculate confidence levels (using SMAPE)
    conf_ensemble = calculate_model_confidence(mae_ens, smape_ens)
    conf_prophet = calculate_model_confidence(mae_prophet, smape_prophet)
    conf_arima = calculate_model_confidence(mae_arima, smape_arima)
    conf_lstm = calculate_model_confidence(mae_lstm, smape_lstm)
    conf_lightgbm = calculate_model_confidence(mae_lightgbm, smape_lightgbm)
    
    return {
        'mae_ensemble': mae_ens,
        'mae_prophet': mae_prophet,
        'mae_arima': mae_arima,
        'mae_lstm': mae_lstm,
        'mae_lightgbm': mae_lightgbm,
        'rmse_ensemble': rmse_ens,
        'rmse_prophet': rmse_prophet,
        'rmse_arima': rmse_arima,
        'rmse_lstm': rmse_lstm,
        'rmse_lightgbm': rmse_lightgbm,
        'smape_ensemble': smape_ens,
        'smape_prophet': smape_prophet,
        'smape_arima': smape_arima,
        'smape_lstm': smape_lstm,
        'smape_lightgbm': smape_lightgbm,
        # Backward compatibility: also include mape_* keys (aliased to smape_*)
        'mape_ensemble': smape_ens,
        'mape_prophet': smape_prophet,
        'mape_arima': smape_arima,
        'mape_lstm': smape_lstm,
        'mape_lightgbm': smape_lightgbm,
        'confidence_ensemble': conf_ensemble,
        'confidence_prophet': conf_prophet,
        'confidence_arima': conf_arima,
        'confidence_lstm': conf_lstm,
        'confidence_lightgbm': conf_lightgbm,
        'predictions': predictions
    }

"""
Plot Generator - Unified Plot Generation

Simple, unified plot generation for all time series plots.
One function handles all cases: forecast, backtest, crisis, disk, ensemble.

All plots are just line graphs with time series - no need for complexity.
"""

import os
import pandas as pd
from typing import Dict, Any, Optional, List, Union

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def plot_time_series(
    series_dict: Dict[str, Union[pd.Series, pd.DataFrame]],
    title: str,
    plot_file: str,
    xlabel: str = 'Time',
    ylabel: str = 'Value',
    threshold: Optional[float] = None,
    threshold_label: Optional[str] = None,
    vertical_line: Optional[Dict[str, Any]] = None,
    figsize: tuple = (16, 6),
    dpi: int = 180
) -> bool:
    """
    Unified plot function for all time series plots.
    
    Args:
        series_dict: Dictionary of series to plot
            - Keys are labels (e.g., 'Train Data', 'Forecast', 'Prophet Backtest')
            - Values are pd.Series (indexed by time) or pd.DataFrame with 'ds' and 'yhat' columns
        title: Plot title
        plot_file: Path to save plot
        xlabel: X-axis label
        ylabel: Y-axis label
        threshold: Optional horizontal threshold line value
        threshold_label: Optional label for threshold line
        vertical_line: Optional dict with 'x' (timestamp) and 'label' for vertical line
        figsize: Figure size (width, height)
        dpi: DPI for saved plot
    
    Returns:
        bool: True if plot was generated successfully
    """
    if not MATPLOTLIB_AVAILABLE:
        return False
    
    try:
        plt.figure(figsize=figsize)
        
        # Plot all series
        for label, data in series_dict.items():
            if data is None or (isinstance(data, pd.Series) and data.empty):
                continue
            
            # Handle DataFrame (e.g., forecast with 'ds' and 'yhat')
            if isinstance(data, pd.DataFrame):
                if 'ds' in data.columns and 'yhat' in data.columns:
                    # Ensure 'ds' is datetime
                    if not pd.api.types.is_datetime64_any_dtype(data['ds']):
                        data['ds'] = pd.to_datetime(data['ds'])
                    plt.plot(data['ds'], data['yhat'], label=label, linewidth=2)
                    # Plot confidence intervals if available
                    if 'yhat_lower' in data.columns and 'yhat_upper' in data.columns:
                        plt.fill_between(data['ds'], data['yhat_lower'], data['yhat_upper'], alpha=0.2)
                continue
            
            # Handle Series
            if isinstance(data, pd.Series):
                plt.plot(data.index, data.values, label=label, linewidth=1.5)
        
        # Add threshold line if specified
        if threshold is not None:
            # Format threshold label
            if threshold_label is None:
                if threshold >= 1_000_000:
                    threshold_label = f"Threshold ({threshold/1_000_000:.1f}M)"
                elif threshold >= 1_000:
                    threshold_label = f"Threshold ({threshold/1_000:.1f}K)"
                else:
                    threshold_label = f"Threshold ({threshold:.2f})"
            plt.axhline(threshold, color="red", linestyle="--", linewidth=2, label=threshold_label)
        
        # Add vertical line if specified
        if vertical_line is not None:
            x_val = vertical_line.get('x')
            label = vertical_line.get('label', '')
            color = vertical_line.get('color', 'gray')
            linestyle = vertical_line.get('linestyle', ':')
            alpha = vertical_line.get('alpha', 0.7)
            plt.axvline(x_val, color=color, linestyle=linestyle, alpha=alpha, linewidth=2, label=label)
        
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(plot_file), exist_ok=True)
        plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
        plt.close()
        return True
    except Exception as e:
        if MATPLOTLIB_AVAILABLE:
            plt.close()
        return False


# Convenience wrappers for backward compatibility and common cases

def generate_crisis_backtest_plot(
    train: pd.Series,
    test: pd.Series,
    forecast: pd.DataFrame,
    threshold: float,
    test_cutoff: pd.Timestamp,
    node: str,
    signal_name: str,
    mae: Optional[float],
    rmse: Optional[float],
    hybrid_eta: float,
    severity: str,
    plot_file: str
) -> bool:
    """Generate backtest plot for crisis prediction."""
    series_dict = {
        'Train Data': train,
        'Test (Actual)': test
    }
    
    # Add forecast if available
    if forecast is not None and not forecast.empty and 'ds' in forecast.columns:
        if not pd.api.types.is_datetime64_any_dtype(forecast['ds']):
            forecast['ds'] = pd.to_datetime(forecast['ds'])
        # Filter to test period
        test_start = test.index[0] if len(test) > 0 else train.index[-1]
        test_end = test.index[-1] if len(test) > 0 else train.index[-1]
        forecast_test = forecast[(forecast['ds'] >= test_start) & (forecast['ds'] <= test_end)]
        if not forecast_test.empty:
            series_dict['Forecast'] = forecast_test
    
    title = f"{node} — {signal_name} Backtest"
    if mae is not None:
        title += f"\nMAE: {mae:.6f}"
    if rmse is not None:
        title += f" | RMSE: {rmse:.6f}"
    
    return plot_time_series(
        series_dict=series_dict,
        title=title,
        plot_file=plot_file,
        threshold=threshold,
        vertical_line={'x': test_cutoff, 'label': 'Train/Test Split', 'color': 'gray', 'linestyle': ':', 'alpha': 0.7}
    )


def generate_crisis_forecast_plot(
    historical: pd.Series,
    forecast: pd.DataFrame,
    threshold: float,
    current_time: pd.Timestamp,
    current_value: float,
    node: str,
    signal_name: str,
    hybrid_eta: float,
    severity: str,
    horizon_days: int,
    plot_file: str
) -> bool:
    """Generate forecast plot for crisis prediction."""
    series_dict = {
        'Historical Data': historical
    }
    
    # Add forecast if available
    if forecast is not None and not forecast.empty and 'ds' in forecast.columns:
        if not pd.api.types.is_datetime64_any_dtype(forecast['ds']):
            forecast['ds'] = pd.to_datetime(forecast['ds'])
        # Filter to future predictions
        future_pred = forecast[forecast['ds'] > current_time]
        if not future_pred.empty:
            max_points = min(len(future_pred), int(horizon_days * 24 * 60))
            series_dict['Forecast'] = future_pred.head(max_points)
    
    title = f"{node} — {signal_name} Forecast\n"
    title += f"Current: {current_value:,.6f} | Hybrid ETA: {hybrid_eta:.1f} days → {severity}\n"
    title += f"Forecast horizon: {horizon_days} days"
    
    return plot_time_series(
        series_dict=series_dict,
        title=title,
        plot_file=plot_file,
        threshold=threshold,
        vertical_line={'x': current_time, 'label': 'Now', 'color': 'gray', 'linestyle': ':', 'alpha': 0.7}
    )


def generate_disk_backtest_plot(
    train: pd.Series,
    test: pd.Series,
    forecast: pd.DataFrame,
    threshold_pct: float,
    test_cutoff: pd.Timestamp,
    node: str,
    mountpoint: str,
    mae: Optional[float],
    rmse: Optional[float],
    plot_file: str
) -> bool:
    """Generate backtest plot for disk capacity forecasting."""
    # Convert to percentages
    series_dict = {
        'Train Data': train * 100,
        'Test (Actual)': test * 100
    }
    
    # Add forecast if available
    if forecast is not None and not forecast.empty and 'ds' in forecast.columns:
        if not pd.api.types.is_datetime64_any_dtype(forecast['ds']):
            forecast['ds'] = pd.to_datetime(forecast['ds'])
        # Filter to test period
        test_start = test.index[0] if len(test) > 0 else train.index[-1]
        test_end = test.index[-1] if len(test) > 0 else train.index[-1]
        forecast_test = forecast[(forecast['ds'] >= test_start) & (forecast['ds'] <= test_end)]
        if not forecast_test.empty:
            forecast_pct = forecast_test.copy()
            forecast_pct['yhat'] = forecast_pct['yhat'] * 100
            if 'yhat_lower' in forecast_pct.columns:
                forecast_pct['yhat_lower'] = forecast_pct['yhat_lower'] * 100
            if 'yhat_upper' in forecast_pct.columns:
                forecast_pct['yhat_upper'] = forecast_pct['yhat_upper'] * 100
            series_dict['Forecast'] = forecast_pct
    
    title = f"{node} — {mountpoint} Backtest"
    if mae is not None:
        title += f"\nMAE: {mae:.6f}"
    if rmse is not None:
        title += f" | RMSE: {rmse:.6f}"
    
    return plot_time_series(
        series_dict=series_dict,
        title=title,
        plot_file=plot_file,
        ylabel='Disk Usage (%)',
        threshold=threshold_pct,
        threshold_label=f"Threshold ({threshold_pct}%)",
        vertical_line={'x': test_cutoff, 'label': 'Train/Test Split', 'color': 'gray', 'linestyle': ':', 'alpha': 0.7}
    )


def generate_disk_forecast_plot(
    historical: pd.Series,
    forecast: pd.DataFrame,
    threshold_pct: float,
    current_time: pd.Timestamp,
    current_pct: float,
    node: str,
    mountpoint: str,
    hybrid_eta: float,
    severity: str,
    horizon_days: int,
    plot_file: str
) -> bool:
    """Generate forecast plot for disk capacity forecasting."""
    # Convert to percentages
    series_dict = {
        'Historical Data': historical * 100
    }
    
    # Add forecast if available
    if forecast is not None and not forecast.empty and 'ds' in forecast.columns:
        if not pd.api.types.is_datetime64_any_dtype(forecast['ds']):
            forecast['ds'] = pd.to_datetime(forecast['ds'])
        # Filter to future predictions
        future_pred = forecast[forecast['ds'] > current_time]
        if not future_pred.empty:
            max_points = min(len(future_pred), int(horizon_days * 24 * 10))
            forecast_pct = future_pred.head(max_points).copy()
            forecast_pct['yhat'] = forecast_pct['yhat'] * 100
            if 'yhat_lower' in forecast_pct.columns:
                forecast_pct['yhat_lower'] = forecast_pct['yhat_lower'] * 100
            if 'yhat_upper' in forecast_pct.columns:
                forecast_pct['yhat_upper'] = forecast_pct['yhat_upper'] * 100
            series_dict['Forecast'] = forecast_pct
    
    title = f"{node} — {mountpoint} Forecast\n"
    title += f"Current: {current_pct:.2f}% | Hybrid ETA: {hybrid_eta:.1f} days → {severity}\n"
    title += f"Forecast horizon: {horizon_days} days"
    
    return plot_time_series(
        series_dict=series_dict,
        title=title,
        plot_file=plot_file,
        ylabel='Disk Usage (%)',
        threshold=threshold_pct,
        threshold_label=f"Threshold ({threshold_pct}%)",
        vertical_line={'x': current_time, 'label': 'Now', 'color': 'gray', 'linestyle': ':', 'alpha': 0.7}
    )


def generate_ensemble_forecast_plot(
    pdf: pd.DataFrame,
    forecast_df: pd.DataFrame,
    horizon_min: int,
    node: str,
    signal: str,
    plot_file: str
) -> bool:
    """Generate forecast plot for ensemble models."""
    series_dict = {}
    
    # Add historical data (last 24 hours)
    pdf_ts = pdf.set_index('ds')['y']
    if not pdf_ts.empty:
        historical = pdf_ts.last('24h')
        if not historical.empty:
            series_dict['Last 24 hours (historical)'] = historical
    
    # Add forecast
    if forecast_df is not None and not forecast_df.empty and 'ds' in forecast_df.columns and 'yhat' in forecast_df.columns:
        if not pd.api.types.is_datetime64_any_dtype(forecast_df['ds']):
            forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])
        # Filter to future predictions
        if not pdf_ts.empty:
            last_historical_time = pdf_ts.index[-1]
            future_pred = forecast_df[forecast_df['ds'] > last_historical_time]
        else:
            future_pred = forecast_df
        if not future_pred.empty:
            max_points = min(len(future_pred), int(horizon_min))
            series_dict['Forecast'] = future_pred.head(max_points)
    
    title = f"{node} — {signal} Forecast\nForecast horizon: {horizon_min} minutes"
    
    return plot_time_series(
        series_dict=series_dict,
        title=title,
        plot_file=plot_file,
        ylabel='Value (normalized)'
    )


def generate_ensemble_backtest_plot(
    train: pd.DataFrame,
    test_ts: pd.Series,
    backtest_results: Dict[str, Any],
    node: str,
    signal: str,
    plot_file: str
) -> bool:
    """Generate backtest plot for ensemble models."""
    series_dict = {
        'Train Data': train.set_index('ds')['y'],
        'Test Data (Actual)': test_ts
    }
    
    # Add backtest predictions
    p_back = backtest_results.get('p_back')
    a_pred = backtest_results.get('a_pred')
    l_back = backtest_results.get('l_back')
    lg_back = backtest_results.get('lg_back')
    ens_pred = backtest_results.get('ens_pred')
    
    if p_back is not None:
        series_dict['Prophet Backtest'] = p_back
    if a_pred is not None:
        series_dict['ARIMA Backtest'] = a_pred
    if l_back is not None:
        series_dict['LSTM Backtest'] = l_back
    if lg_back is not None:
        series_dict['LightGBM Backtest'] = lg_back
    if ens_pred is not None:
        series_dict['Ensemble Backtest'] = ens_pred
    
    # Build title with MAE values
    metrics = backtest_results.get('metrics', {})
    title_parts = [f"MAE: Ensemble={metrics.get('mae_ensemble', 0):.6f}"]
    if metrics.get('mae_prophet') is not None:
        title_parts.append(f"Prophet={metrics['mae_prophet']:.6f}")
    if metrics.get('mae_arima') is not None:
        title_parts.append(f"ARIMA={metrics['mae_arima']:.6f}")
    if metrics.get('mae_lightgbm') is not None:
        title_parts.append(f"LightGBM={metrics['mae_lightgbm']:.6f}")
    
    title = f"{node} — {signal} Backtest\n{', '.join(title_parts)}"
    
    vertical_line = None
    if not test_ts.empty:
        vertical_line = {'x': test_ts.index[0], 'label': 'Train/Test Split', 'color': 'gray', 'linestyle': ':', 'alpha': 0.7}
    
    return plot_time_series(
        series_dict=series_dict,
        title=title,
        plot_file=plot_file,
        ylabel='Value (normalized)',
        vertical_line=vertical_line
    )

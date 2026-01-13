"""
Configuration Module - Centralized Configuration Management

Handles all environment variable reading, default values, and configuration constants.
Extracted from metrics.py to follow single source of truth principle.

All configuration is read from environment variables with safe defaults.
"""

import os
import sys
from typing import Tuple, Callable, Any


def get_env_value(key: str, default: str, cast: Callable) -> Tuple[Any, bool]:
    """
    Get environment variable value with type casting and default fallback.
    
    Args:
        key: Environment variable name
        default: Default value (as string, will be cast)
        cast: Type casting function (int, float, str, etc.)
    
    Returns:
        Tuple of (value, used_default) where used_default is True if default was used
    """
    raw = os.getenv(key)
    if raw is None:
        return cast(default), True
    try:
        return cast(raw), False
    except Exception:
        print(f"Warning: invalid value for {key}; using default {default}")
        return cast(default), True


def get_model_dir() -> str:
    """
    Get the model files directory.
    
    - If MODEL_FILES_DIR env var is set and is an absolute path, use it
    - If MODEL_FILES_DIR env var is set and is relative, use it relative to current dir
    - Otherwise, default to 'model_files' in current directory
    
    Creates the directory if it doesn't exist.
    
    Returns:
        Absolute path to model directory
    """
    model_dir_env = os.getenv("MODEL_FILES_DIR")
    if model_dir_env:
        # If it's an absolute path, use it as-is
        if os.path.isabs(model_dir_env):
            model_dir = model_dir_env
        else:
            # Relative path, use it relative to current directory
            model_dir = os.path.join(os.getcwd(), model_dir_env)
    else:
        # Default to 'model_files' in current directory
        model_dir = os.path.join(os.getcwd(), "model_files")
    
    # Create directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    return model_dir


def get_forecast_plots_dir() -> str:
    """
    Get the forecast plots directory.
    
    - If FORECAST_PLOTS_DIR env var is set and is an absolute path, use it
    - If FORECAST_PLOTS_DIR env var is set and is relative, use it relative to current dir
    - Otherwise, default to 'forecast_plots' in current directory
    
    Creates the directory if it doesn't exist.
    
    Returns:
        Absolute path to forecast plots directory
    """
    plots_dir_env = os.getenv("FORECAST_PLOTS_DIR")
    if plots_dir_env:
        # If it's an absolute path, use it as-is
        if os.path.isabs(plots_dir_env):
            plots_dir = plots_dir_env
        else:
            # Relative path, use it relative to current directory
            plots_dir = os.path.join(os.getcwd(), plots_dir_env)
    else:
        # Default to 'forecast_plots' in current directory
        plots_dir = os.path.join(os.getcwd(), "forecast_plots")
    
    # Create directory if it doesn't exist
    os.makedirs(plots_dir, exist_ok=True)
    return plots_dir


def get_model_path(env_var: str, default_filename: str, model_dir: str) -> str:
    """
    Get model file path.
    
    - If env var is set and is absolute, use it as-is
    - Otherwise, use model_dir + default_filename
    
    Args:
        env_var: Environment variable name for model path
        default_filename: Default filename if env var not set
        model_dir: Base directory for models (if env var is relative)
    
    Returns:
        Absolute path to model file
    """
    env_path = os.getenv(env_var)
    if env_path:
        if os.path.isabs(env_path):
            return env_path
        else:
            # Relative path, use it relative to MODEL_DIR
            return os.path.join(model_dir, env_path)
    return os.path.join(model_dir, default_filename)


# ----------------------------------------------------------------------
# Initialize Configuration Constants
# ----------------------------------------------------------------------

# Get model directory (creates it if needed)
MODEL_DIR = get_model_dir()

# Get forecast plots directory (creates it if needed)
FORECAST_PLOTS_DIR = get_forecast_plots_dir()

# VM_URL must be set via environment variable - no hardcoded default
# Example: export VM_URL="http://vm.example.com/api/v1/query_range"
VM_BASE_URL = os.getenv("VM_URL")
if not VM_BASE_URL:
    print("ERROR: VM_URL environment variable is not set!")
    print("Please set it to your VictoriaMetrics/Prometheus URL, e.g.:")
    print('  export VM_URL="http://vm.example.com/api/v1/query_range"')
    print("Exiting...")
    sys.exit(1)

# Read configuration from environment variables with defaults
VM_BASE_URL, VM_URL_DEFAULT = get_env_value("VM_URL", "http://vm.london.local/api/v1/query_range", str)
HORIZON_MIN, HORIZON_DEFAULT = get_env_value("HORIZON_MIN", "15", int)
LOOKBACK_HOURS, LOOKBACK_DEFAULT = get_env_value("LOOKBACK_HOURS", "24", int)
CONTAMINATION, CONTAM_DEFAULT = get_env_value("CONTAMINATION", "0.12", float)
STEP, STEP_DEFAULT = get_env_value("STEP", "300s", str)
START_HOURS_AGO, START_DEFAULT = get_env_value("START_HOURS_AGO", "720", int)
LSTM_SEQ_LEN, LSTM_SEQ_DEFAULT = get_env_value("LSTM_SEQ_LEN", "60", int)
LSTM_EPOCHS, LSTM_EPOCHS_DEFAULT = get_env_value("LSTM_EPOCHS", "10", int)
TRAIN_FRACTION, TRAIN_DEFAULT = get_env_value("TRAIN_FRACTION", "0.8", float)

# LightGBM enabled flag (will be combined with availability check in metrics.py)
# We only read the env var here, actual availability check happens in metrics.py
LIGHTGBM_ENABLED_DEFAULT, _ = get_env_value("LIGHTGBM_ENABLED", "1", int)  # 1 = enabled, 0 = disabled
# Note: LIGHTGBM_ENABLED will be set in metrics.py after checking LIGHTGBM_AVAILABLE

# Model paths - use MODEL_DIR unless a full path is provided in env var
ANOMALY_MODEL_PATH = get_model_path("ANOMALY_MODEL_PATH", "isolation_forest_anomaly.pkl", MODEL_DIR)
ANOMALY_SCALER_PATH = get_model_path("ANOMALY_SCALER_PATH", "isolation_forest_anomaly_scaler.pkl", MODEL_DIR)
HOST_MODEL_PATH = get_model_path("HOST_MODEL_PATH", "host_forecast.pkl", MODEL_DIR)
POD_MODEL_PATH = get_model_path("POD_MODEL_PATH", "pod_forecast.pkl", MODEL_DIR)
K8S_COMBINED_MODEL_PATH = get_model_path("K8S_COMBINED_MODEL_PATH", "k8s_combined_forecast.pkl", MODEL_DIR)
STANDALONE_MODEL_PATH = get_model_path("STANDALONE_MODEL_PATH", "standalone_forecast.pkl", MODEL_DIR)
LSTM_MODEL_PATH = get_model_path("LSTM_MODEL_PATH", "lstm_model.pkl", MODEL_DIR)
DISK_MODEL_MANIFEST_PATH = get_model_path("DISK_MODEL_MANIFEST_PATH", "disk_full_models.pkl", MODEL_DIR)
IO_NET_MODEL_MANIFEST_PATH = get_model_path("IO_NET_MODEL_MANIFEST_PATH", "io_net_models.pkl", MODEL_DIR)

# Additional configuration flags
AUTO_ALIAS_ENABLED = os.getenv("AUTO_ALIAS_ENABLED", "1").lower() not in ("0", "false", "no")
ALIAS_LOOKBACK_MINUTES = int(os.getenv("ALIAS_LOOKBACK_MINUTES", "15"))
VERBOSE_LEVEL = int(os.getenv("VERBOSE_LEVEL", "0"))
# DNS domain suffixes to try when resolving hostnames (comma-separated)
DNS_DOMAIN_SUFFIXES = [d.strip() for d in os.getenv("DNS_DOMAIN_SUFFIXES", ".london.local,.local").split(",") if d.strip()]
FORCE_TRAINING_RUN = False

# Model configuration (training, updates, hyperparameters)
MODEL_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "model_config.yaml")

# Anomaly detection bypass flag (set via CLI or config)
SHOW_ALL_ANOMALIES = False  # Set to True to bypass all anomaly thresholds

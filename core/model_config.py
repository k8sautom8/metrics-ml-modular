"""
Model Configuration Module

Handles loading and accessing comprehensive model configuration including:
- Model selection (enable/disable algorithms)
- Hyperparameters per algorithm
- Training configuration
- Update frequencies for delta training

Extracted to follow single source of truth principle.
"""

import os
import yaml
from typing import Dict, Optional, Any, List
from pathlib import Path

# Lazy import for logging
def _get_log_verbose():
    """Lazy import of log_verbose from metrics.py"""
    try:
        import metrics
        return getattr(metrics, 'log_verbose', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

def log_verbose(msg, level=1):
    """Log verbose message using lazy import"""
    _get_log_verbose()(msg, level)


# Default update frequencies (used if config file not found)
DEFAULT_UPDATE_FREQUENCIES = {
    'cpu': 7.0,      # Weekly - CPU patterns are stable
    'memory': 7.0,   # Weekly - Memory patterns are stable
    'io': 7.0,       # Weekly - I/O patterns are relatively stable
    'disk': 2.0,     # Every 2 days - Disk trends can change faster
    'ensemble': 7.0  # Weekly - Ensemble follows CPU/Memory patterns
}

# Default model selection (all enabled)
DEFAULT_MODEL_SELECTION = {
    'prophet': {'enabled': True},
    'arima': {'enabled': True},
    'lstm': {'enabled': True},
    'lightgbm': {'enabled': True}
}

# Global config cache
_config_cache: Optional[Dict[str, Any]] = None


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply environment variable overrides to config.
    
    ENV variables follow pattern: MODEL_CONFIG_<SECTION>_<KEY>=value
    Examples:
      MODEL_CONFIG_TRAINING_TRAIN_FRACTION=0.9
      MODEL_CONFIG_HYPERPARAMETERS_PROPHET_DEFAULT_CHANGEPOINT_PRIOR_SCALE=0.1
      MODEL_CONFIG_MODEL_SELECTION_CPU_PROPHET=false
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Modified config with ENV overrides applied
    """
    import json
    
    # Helper to set nested dict value
    def set_nested_value(d: dict, path: list, value: Any):
        """Set value in nested dict using path list."""
        for key in path[:-1]:
            if key not in d:
                d[key] = {}
            d = d[key]
        d[path[-1]] = value
    
    # Helper to parse value (bool, int, float, or string)
    def parse_env_value(value: str) -> Any:
        """Parse environment variable value to appropriate type."""
        value = value.strip()
        # Boolean
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        # Integer
        try:
            return int(value)
        except ValueError:
            pass
        # Float
        try:
            return float(value)
        except ValueError:
            pass
        # List (JSON format)
        if value.startswith('[') and value.endswith(']'):
            try:
                return json.loads(value)
            except:
                pass
        # String
        return value
    
    # Scan all MODEL_CONFIG_* environment variables
    for key, value in os.environ.items():
        if key.startswith('MODEL_CONFIG_'):
            # Remove MODEL_CONFIG_ prefix
            path_str = key[13:]  # len('MODEL_CONFIG_') = 13
            
            # Convert to path list (uppercase to lowercase, split by underscore)
            path_parts = path_str.lower().split('_')
            
            # Map to config structure
            if len(path_parts) >= 2:
                section = path_parts[0]
                remaining = path_parts[1:]
                
                # Ensure section exists
                if section not in config:
                    config[section] = {}
                
                # Parse value
                parsed_value = parse_env_value(value)
                
                # Set nested value
                try:
                    set_nested_value(config[section], remaining, parsed_value)
                    log_verbose(f"ENV override: {key} = {parsed_value}", level=2)
                except Exception as e:
                    log_verbose(f"Failed to apply ENV override {key}: {e}", level=2)
    
    return config


def load_model_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load model configuration from YAML file with ENV variable overrides.
    
    Args:
        config_path: Path to config file (default: MODEL_CONFIG_PATH from core.config)
    
    Returns:
        Dictionary with configuration:
        {
            'model_selection': {...},
            'hyperparameters': {...},
            'training': {...},
            'update_frequencies': {...},
            'global': {...}
        }
    """
    global _config_cache
    
    # Use cached config if available
    if _config_cache is not None:
        return _config_cache
    
    if config_path is None:
        from core.config import MODEL_CONFIG_PATH
        config_path = MODEL_CONFIG_PATH
    
    # Try to load config file
    config_file = Path(config_path)
    
    if not config_file.exists():
        log_verbose(f"Model config file not found: {config_path}, using defaults", level=2)
        config = _create_default_config()
    else:
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            
            # Validate and merge with defaults
            if not isinstance(config, dict):
                raise ValueError("Config file must contain a dictionary")
            
            # Ensure all sections exist
            if 'model_selection' not in config:
                config['model_selection'] = {}
            
            if 'hyperparameters' not in config:
                config['hyperparameters'] = {}
            
            if 'training' not in config:
                config['training'] = {
                    'train_fraction': 0.8,
                    'min_data_points': 100,
                    'min_train_points': 50
                }
            
            # Handle both 'update_frequencies' and 'model_update_frequencies' (backward compatibility)
            update_freq_key = None
            if 'update_frequencies' in config:
                update_freq_key = 'update_frequencies'
            elif 'model_update_frequencies' in config:
                update_freq_key = 'model_update_frequencies'
            
            if update_freq_key is None:
                config['update_frequencies'] = {}
                update_freq_key = 'update_frequencies'
            
            # Merge update frequencies with defaults
            for model_type, default_freq in DEFAULT_UPDATE_FREQUENCIES.items():
                if model_type not in config[update_freq_key]:
                    config[update_freq_key][model_type] = {
                        'update_frequency_days': default_freq,
                        'description': f'Default frequency for {model_type} models'
                    }
                elif isinstance(config[update_freq_key][model_type], (int, float)):
                    # Handle simple numeric format
                    config[update_freq_key][model_type] = {
                        'update_frequency_days': float(config[update_freq_key][model_type]),
                        'description': f'Update frequency for {model_type} models'
                    }
            
            # Normalize to 'update_frequencies' for internal use
            if update_freq_key == 'model_update_frequencies':
                config['update_frequencies'] = config.pop('model_update_frequencies')
            
            # Ensure global settings exist
            if 'global' not in config:
                config['global'] = {}
            
            global_settings = config['global']
            
            # Handle both flat global structure (user's simplified version) and nested delta_training structure
            if 'delta_training' in global_settings:
                # Nested structure: global.delta_training.*
                delta_training = global_settings['delta_training']
            else:
                # Flat structure: global.* (user's simplified version)
                # Create delta_training wrapper and move settings
                delta_training = {}
                for key in ['force_update', 'min_age_for_update_days', 'update_models_without_timestamp']:
                    if key in global_settings:
                        delta_training[key] = global_settings.pop(key)
                config['global']['delta_training'] = delta_training
            
            # Set defaults for any missing settings
            global_defaults = {
                'force_update': False,
                'min_age_for_update_days': 0.0,
                'update_models_without_timestamp': True
            }
            
            for key, default_value in global_defaults.items():
                if key not in delta_training:
                    delta_training[key] = default_value
        
        except yaml.YAMLError as e:
            print(f"Warning: Failed to parse model config file {config_path}: {e}")
            print("Using default configuration")
            config = _create_default_config()
        except Exception as e:
            print(f"Warning: Failed to load model config file {config_path}: {e}")
            print("Using default configuration")
            config = _create_default_config()
    
    # Apply ENV variable overrides (ENV takes precedence)
    config = _apply_env_overrides(config)
    
    _config_cache = config
    log_verbose(f"Loaded model config from {config_path}", level=2)
    return config


def _create_default_config() -> Dict[str, Any]:
    """Create default configuration dictionary."""
    return {
        'model_selection': DEFAULT_MODEL_SELECTION.copy(),
        'hyperparameters': {},
        'training': {
            'train_fraction': 0.8,
            'min_data_points': 100,
            'min_train_points': 50
        },
        'update_frequencies': {
            model_type: {
                'update_frequency_days': freq,
                'description': f'Default frequency for {model_type} models'
            }
            for model_type, freq in DEFAULT_UPDATE_FREQUENCIES.items()
        },
        'global': {
            'delta_training': {
                'force_update': False,
                'min_age_for_update_days': 0.0,
                'update_models_without_timestamp': True
            }
        },
        # Also include model_update_frequencies for backward compatibility
        'model_update_frequencies': {
            model_type: {
                'update_frequency_days': freq,
                'description': f'Default frequency for {model_type} models'
            }
            for model_type, freq in DEFAULT_UPDATE_FREQUENCIES.items()
        }
    }


def get_update_frequency_days(model_type: str, config: Optional[Dict[str, Any]] = None) -> float:
    """
    Get update frequency in days for a specific model type.
    
    Args:
        model_type: Model type ('cpu', 'memory', 'io', 'disk', 'ensemble')
        config: Optional pre-loaded config (if None, loads from file)
    
    Returns:
        Update frequency in days (float)
    """
    if config is None:
        config = load_model_config()
    
    model_type = model_type.lower()
    
    if model_type not in config.get('update_frequencies', {}):
        # Fallback to default
        return DEFAULT_UPDATE_FREQUENCIES.get(model_type, 7.0)
    
    model_config = config['update_frequencies'][model_type]
    
    if isinstance(model_config, dict):
        return float(model_config.get('update_frequency_days', DEFAULT_UPDATE_FREQUENCIES.get(model_type, 7.0)))
    elif isinstance(model_config, (int, float)):
        return float(model_config)
    else:
        return DEFAULT_UPDATE_FREQUENCIES.get(model_type, 7.0)


def get_global_setting(setting_path: str, config: Optional[Dict[str, Any]] = None) -> Any:
    """
    Get a global setting from the config using dot notation.
    
    Args:
        setting_path: Setting path using dot notation (e.g., 'delta_training.force_update')
        config: Optional pre-loaded config (if None, loads from file)
    
    Returns:
        Setting value or None if not found
    """
    if config is None:
        config = load_model_config()
    
    parts = setting_path.split('.')
    value = config.get('global', {})
    
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part)
        else:
            return None
    
    return value


def is_model_enabled(algorithm: str, model_type: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> bool:
    """
    Check if an algorithm is enabled for a specific model type.
    
    Args:
        algorithm: Algorithm name ('prophet', 'arima', 'lstm', 'lightgbm')
        model_type: Model type ('cpu', 'memory', 'io', 'disk', 'ensemble')
                   If None, checks global enablement
        config: Optional pre-loaded config (if None, loads from file)
    
    Returns:
        True if algorithm is enabled, False otherwise
    """
    if config is None:
        config = load_model_config()
    
    algorithm = algorithm.lower()
    model_selection = config.get('model_selection', {})
    
    # If model_selection is empty, default to enabled (backward compatibility)
    if not model_selection:
        return True
    
    # If model_type specified, check model-specific setting
    if model_type:
        model_type = model_type.lower()
        if model_type in model_selection:
            model_config = model_selection[model_type]
            if isinstance(model_config, dict):
                # Check if algorithm is enabled for this model type
                return model_config.get(algorithm, True)  # Default to True if not specified
            else:
                return True
    
    # Fallback: check global algorithm setting (if model_selection has algorithm keys directly)
    if algorithm in model_selection:
        algo_config = model_selection[algorithm]
        if isinstance(algo_config, dict):
            return algo_config.get('enabled', True)
        elif isinstance(algo_config, bool):
            return algo_config
    
    # Default to enabled if not specified
    return True


def get_hyperparameter(algorithm: str, parameter: str, model_type: Optional[str] = None, 
                      config: Optional[Dict[str, Any]] = None) -> Any:
    """
    Get a hyperparameter value for an algorithm.
    
    Args:
        algorithm: Algorithm name ('prophet', 'arima', 'lstm', 'lightgbm')
        parameter: Parameter name (e.g., 'changepoint_prior_scale')
        model_type: Optional model type ('cpu', 'memory', 'disk', 'io') for model-specific override
        config: Optional pre-loaded config (if None, loads from file)
    
    Returns:
        Parameter value or None if not found
    """
    if config is None:
        config = load_model_config()
    
    algorithm = algorithm.lower()
    hyperparams = config.get('hyperparameters', {})
    
    if algorithm not in hyperparams:
        return None
    
    algo_params = hyperparams[algorithm]
    
    # Try model-specific override first
    if model_type and isinstance(algo_params, dict) and model_type in algo_params:
        model_params = algo_params[model_type]
        if isinstance(model_params, dict) and parameter in model_params:
            return model_params[parameter]
    
    # Fall back to default
    if isinstance(algo_params, dict) and 'default' in algo_params:
        default_params = algo_params['default']
        if isinstance(default_params, dict) and parameter in default_params:
            return default_params[parameter]
    
    return None


def get_training_setting(setting: str, config: Optional[Dict[str, Any]] = None) -> Any:
    """
    Get a training configuration setting.
    
    Args:
        setting: Setting name (e.g., 'train_fraction', 'min_data_points')
        config: Optional pre-loaded config (if None, loads from file)
    
    Returns:
        Setting value or None if not found
    """
    if config is None:
        config = load_model_config()
    
    training = config.get('training', {})
    return training.get(setting)


def get_anomaly_setting(setting_path: str, default: Any = None, config: Optional[Dict[str, Any]] = None) -> Any:
    """
    Get an anomaly detection configuration setting using dot notation.
    
    Args:
        setting_path: Setting path using dot notation (e.g., 'unified.min_abs_threshold', 'severity.critical_threshold')
        default: Default value if setting not found
        config: Optional pre-loaded config (if None, loads from file)
    
    Returns:
        Setting value or default if not found
    
    Examples:
        get_anomaly_setting('unified.min_abs_threshold', 0.05)
        get_anomaly_setting('per_signal.ratio.min_abs_value_threshold', 0.01)
        get_anomaly_setting('severity.critical_threshold', 0.8)
    """
    if config is None:
        config = load_model_config()
    
    anomaly_config = config.get('anomaly_detection', {})
    if not anomaly_config:
        return default
    
    parts = setting_path.split('.')
    value = anomaly_config
    
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part)
            if value is None:
                return default
        else:
            return default
    
    return value if value is not None else default


def clear_config_cache():
    """Clear the config cache (useful for testing or reloading config)."""
    global _config_cache
    _config_cache = None


# Backward compatibility aliases
def load_model_update_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Backward compatibility alias for load_model_config()."""
    return load_model_config(config_path)

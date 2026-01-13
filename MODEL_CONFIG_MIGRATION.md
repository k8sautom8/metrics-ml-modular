# Model Configuration Migration Summary

**Date**: 2025-01-05  
**Status**: ✅ Complete

---

## 🔄 What Changed

### Renamed for Future-Proofing

**Old**: `model_update_config.yaml` → **New**: `model_config.yaml`  
**Old**: `core/model_update_config.py` → **New**: `core/model_config.py`

### Why?

1. **Too Specific**: "model_update_config" only described update frequencies
2. **Future Expansion**: Need to support:
   - Model selection (enable/disable algorithms)
   - Hyperparameter tuning
   - Training configurations
   - Update frequencies (current feature)

---

## 📁 File Location

**Location**: Root directory (`model_config.yaml`)

**Rationale**:
- Consistent with other config files (`prometheus_scrape_config_fixed.yml`, `sli_slo_config.yaml`)
- Easy to find and edit
- Can be overridden via `MODEL_CONFIG_PATH` environment variable

---

## 🎯 New Configuration Structure

### Sections

1. **`model_selection`** - Enable/disable algorithms
   - `prophet.enabled`
   - `arima.enabled`
   - `lstm.enabled`
   - `lightgbm.enabled`

2. **`hyperparameters`** - Algorithm-specific tuning
   - Per algorithm (prophet, arima, lstm, lightgbm)
   - Per model type (cpu, memory, disk, io)
   - Default values with overrides

3. **`training`** - Training configuration
   - Train/test split
   - Minimum data requirements
   - Lookback periods
   - Feature engineering flags
   - Backtesting settings

4. **`update_frequencies`** - Delta training (current feature)
   - Per model type (cpu, memory, io, disk, ensemble)
   - Update frequency in days

5. **`global`** - Global settings
   - Delta training settings
   - Model storage settings
   - Performance optimization mode

---

## 🔧 API Changes

### Module Name

**Old**: `core.model_update_config`  
**New**: `core.model_config`

### Function Names

**Old**: `load_model_update_config()`  
**New**: `load_model_config()` (with backward compatibility alias)

**New Functions**:
- `is_model_enabled(algorithm)` - Check if algorithm is enabled
- `get_hyperparameter(algorithm, parameter, model_type)` - Get hyperparameter value
- `get_training_setting(setting)` - Get training configuration

### Environment Variable

**Old**: `MODEL_UPDATE_CONFIG_PATH`  
**New**: `MODEL_CONFIG_PATH`

### CLI Argument

**Old**: `--model-update-config`  
**New**: `--model-config`

---

## 📝 Usage Examples

### Basic Usage

```bash
# Use default config (model_config.yaml in current directory)
python metrics.py --delta-training

# Use custom config file
python metrics.py --delta-training --model-config /path/to/model_config.yaml
```

### Future Usage (When Implemented)

```python
from core.model_config import (
    load_model_config,
    is_model_enabled,
    get_hyperparameter,
    get_training_setting
)

config = load_model_config()

# Check if Prophet is enabled
if is_model_enabled('prophet', config):
    # Use Prophet

# Get Prophet hyperparameter for disk models
changepoint_scale = get_hyperparameter('prophet', 'changepoint_prior_scale', 'disk', config)

# Get training fraction
train_fraction = get_training_setting('train_fraction', config)
```

---

## 🔄 Backward Compatibility

The module includes backward compatibility:

```python
# Old code still works
from core.model_config import load_model_update_config
config = load_model_update_config()  # Alias to load_model_config()
```

However, **new code should use the new names**:
- `load_model_config()` instead of `load_model_update_config()`
- `get_global_setting('delta_training.setting')` instead of `get_global_setting('setting')`

---

## 🚀 Future Enhancements

The new structure supports:

1. **Algorithm Selection**: Disable LSTM if TensorFlow not available
2. **Hyperparameter Tuning**: Different Prophet settings for disk vs CPU
3. **Training Modes**: Fast vs accurate training
4. **Feature Engineering**: Enable/disable specific features
5. **Model Ensembles**: Configure ensemble weights

---

## ✅ Migration Checklist

- [x] Renamed config file to `model_config.yaml`
- [x] Renamed module to `core/model_config.py`
- [x] Expanded config structure with future sections
- [x] Updated all imports and references
- [x] Added backward compatibility aliases
- [x] Updated CLI arguments
- [x] Updated environment variable names
- [x] Added new API functions for future use
- [x] Removed old files

---

## 📚 Files Changed

### Created:
- `model_config.yaml` - Comprehensive model configuration
- `core/model_config.py` - Expanded config module

### Modified:
- `core/config.py` - Updated to `MODEL_CONFIG_PATH`
- `cli/arg_parser.py` - Updated to `--model-config`
- `cli/delta_training_runner.py` - Updated imports
- `models/base_processor.py` - Updated imports
- `metrics.py` - Updated CLI argument reference

### Removed:
- `model_update_config.yaml` (replaced)
- `core/model_update_config.py` (replaced)

---

**End of Migration Summary**



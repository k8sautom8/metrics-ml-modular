# Config File Control Summary

**Date**: 2025-01-05  
**Status**: ✅ Complete - `--training` mode is fully controlled by `model_config.yaml`

---

## ✅ What's Controlled by Config File

### 1. Model Selection (Algorithm Enable/Disable)
**Config Section**: `model_selection`

Controls which algorithms are used per model type:
- `cpu.prophet`, `cpu.arima`, `cpu.lstm`, `cpu.lightgbm`
- `memory.prophet`, `memory.arima`, `memory.lstm`, `memory.lightgbm`
- `io.prophet`, `io.arima`, `io.lstm`, `io.lightgbm`
- `disk.prophet` (only Prophet for disk)
- `ensemble.prophet`, `ensemble.arima`, `ensemble.lstm`, `ensemble.lightgbm`

**Used in**: `training/trainer.py`, `training/ensemble_wrapper.py`, `training/backtest.py`, `training/predictor.py`, `training/forecast_updater.py`

---

### 2. Hyperparameters (Algorithm Tuning)
**Config Section**: `hyperparameters`

#### Prophet
- `prophet.default.daily_seasonality`
- `prophet.default.weekly_seasonality`
- `prophet.default.changepoint_prior_scale`
- `prophet.default.n_changepoints`
- `prophet.default.mcmc_samples`
- Per-model-type overrides: `prophet.cpu.*`, `prophet.disk.*`, etc.

#### ARIMA
- `arima.default.order` (e.g., [2, 1, 0])
- `arima.default.seasonal`
- `arima.default.trend`

#### LSTM
- `lstm.default.sequence_length` (default: 60)
- `lstm.default.epochs` (default: 10)
- `lstm.default.batch_size` (default: 32)
- `lstm.default.units` (default: 50)
- `lstm.default.dropout` (default: 0.2)
- `lstm.default.learning_rate` (default: 0.001)

#### LightGBM
- `lightgbm.default.num_leaves` (default: 31)
- `lightgbm.default.learning_rate` (default: 0.05)
- `lightgbm.default.feature_fraction` (default: 0.9)
- `lightgbm.default.bagging_fraction` (default: 0.8)
- `lightgbm.default.bagging_freq` (default: 5)
- `lightgbm.default.min_data_in_leaf` (default: 20)
- `lightgbm.default.n_estimators` (default: 100)

**Used in**: `training/trainer.py`, `training/backtest.py`

---

### 3. Training Settings
**Config Section**: `training`

- `training.train_fraction` (default: 0.8) - Train/test split
- `training.min_data_points` (default: 100) - Minimum data for training
- `training.min_train_points` (default: 50) - Minimum training set size

**Used in**: `core/preprocessor.py`, `training/ensemble_wrapper.py`, `core/data_validator.py`

---

## 🔧 ENV Variable Overrides

All config values can be overridden via environment variables:

**Pattern**: `MODEL_CONFIG_<SECTION>_<KEY>=value`

**Examples**:
```bash
# Override train_fraction
export MODEL_CONFIG_TRAINING_TRAIN_FRACTION=0.9

# Disable LSTM for CPU models
export MODEL_CONFIG_MODEL_SELECTION_CPU_LSTM=false

# Change Prophet changepoint for disk models
export MODEL_CONFIG_HYPERPARAMETERS_PROPHET_DISK_CHANGEPOINT_PRIOR_SCALE=0.15

# Override LSTM epochs
export MODEL_CONFIG_HYPERPARAMETERS_LSTM_DEFAULT_EPOCHS=20
```

**Priority**: ENV variable > Config file > Default fallback

---

## 📋 Configuration Priority Order

1. **Function parameter** (if explicitly passed)
2. **ENV variable** (if set)
3. **Config file** (`model_config.yaml`)
4. **Default fallback** (hardcoded in code, only as last resort)

---

## ✅ Verification

### All Main Training Parameters Come from Config:
- ✅ Algorithm selection (enable/disable)
- ✅ All hyperparameters (Prophet, ARIMA, LSTM, LightGBM)
- ✅ Training settings (train_fraction, min_data_points)
- ✅ Model type-specific overrides

### Remaining Hardcoded Values (Implementation Details):
- Algorithm-specific thresholds (e.g., `len(data) >= 50` for Prophet backtest)
- Confidence thresholds (e.g., `smape_conf = 5`)
- Minimum data requirements for specific algorithms (e.g., LightGBM needs 100+ points)

**These are NOT training parameters** - they're algorithm implementation requirements.

---

## 🎯 Answer

**YES** - `--training` mode is **completely controlled by the config file** (with ENV overrides).

All training parameters (algorithm selection, hyperparameters, training settings) come from:
1. Config file (`model_config.yaml`) - primary source
2. ENV variables - override config
3. Function parameters - override ENV/config (backward compatibility)
4. Defaults - only if all above are missing

**No duplicate initializations** - single source of truth principle followed.

---

**End of Summary**



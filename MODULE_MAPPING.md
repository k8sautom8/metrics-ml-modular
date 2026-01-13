# Module Mapping - Where Code Goes

## Current Status

### ✅ Created Modules

**`core/`** - Data Pipeline:
- `feature_engineering.py` ✅ - Temporal & lag features
- `data_validator.py` ✅ - Data quality checks

**`algorithms/`** - Core Algorithm Logic:
- `prophet.py` ✅ - Prophet functions only
- `arima.py` ✅ - ARIMA functions only  
- `lstm.py` ✅ - LSTM functions only
- `lightgbm.py` ✅ - LightGBM functions only

**`training/`** - Training Orchestration:
- `trainer.py` ✅ - Training orchestration (needs data prep)
- `predictor.py` ⚠️ - Prediction orchestration (skeleton)
- `backtest.py` ⚠️ - Backtest orchestration (skeleton)
- `forecast_updater.py` ⚠️ - Forecast update orchestration (skeleton)

### ❌ Missing Modules (Need to Create)

**`core/`** - Data Pipeline:
- `preprocessor.py` ❌ - **Data preparation logic** (lines 4727-5175 from metrics.py)
  - Aggregating df_cpu, df_mem
  - Merging features (df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, df_disk_io_wait, df_net_tx_bw)
  - Determining target column
  - Creating pdf dataframe with 'ds' and 'y'
  - Train/test split
  - This is the ~400 lines of data prep BEFORE training

**`core/`** - Configuration:
- `config.py` ❌ - Configuration constants (HORIZON_MIN, TRAIN_FRACTION, etc.)

**`training/`** - Complete Implementations:
- `trainer.py` ⚠️ - Needs to call `core/preprocessor.py` first
- `predictor.py` ❌ - Needs full implementation
- `backtest.py` ❌ - Needs full implementation  
- `forecast_updater.py` ❌ - Needs full implementation

**`models/`** - Model-Specific Processors:
- `base_processor.py` ❌ - Base class for all processors
- `disk_processor.py` ❌ - Disk model logic
- `io_network_processor.py` ❌ - I/O Network logic
- `host_pod_processor.py` ❌ - Host/Pod logic
- `unified_processor.py` ❌ - Unified correlated logic

**`execution/`** - Execution Orchestration:
- `orchestrator.py` ❌ - Parallel/sequential dispatch
- `cli.py` ❌ - CLI argument parsing

**`storage/`** - Model Storage:
- `manifest_manager.py` ❌ - Manifest CRUD
- `model_store.py` ❌ - Model save/load

**`visualization/`** - Plotting:
- `plotter.py` ❌ - Plot generation
- `reporter.py` ❌ - Report formatting

## Integration Flow

### To Make `--training` Work:

1. **Create `core/preprocessor.py`** 
   - Extract data preparation logic (lines 4727-5175)
   - Function: `prepare_training_data(df_cpu, df_mem, df_host_cpu, ...) -> (pdf, train, test_ts, available_features)`

2. **Update `training/trainer.py`**
   - Call `core/preprocessor.py` to prepare data
   - Then call algorithm modules
   - Return same format as original `build_ensemble_forecast_model()`

3. **Create wrapper in `training/`**
   - Function: `build_ensemble_forecast_model()` - replaces original
   - Calls `preprocessor.py` → `trainer.py` → returns same format

4. **Update `metrics.py`**
   - Import from `training/` instead of local function
   - Or create `main.py` that uses new modules

## Code Flow for `--training`:

```
metrics.py (or main.py)
  ↓
training/build_ensemble_forecast_model() [wrapper]
  ↓
core/preprocessor.py [prepare_training_data()]
  ↓
training/trainer.py [train_ensemble()]
  ↓
algorithms/prophet.py, arima.py, lstm.py, lightgbm.py
  ↓
training/backtest.py [backtest_ensemble()]
  ↓
Return (prophet_model, forecast_df, metrics_dict)
```



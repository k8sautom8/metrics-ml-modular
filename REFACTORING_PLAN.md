# Modular Refactoring Plan for Metrics AI

## Executive Summary

This plan addresses code duplication across:
- **Parallel vs Sequential** execution paths
- **Training vs Forecast vs Backtest** modes  
- **Different model types** (Disk, I/O Network, Host/Pod, Unified)
- **Model implementations** (ARIMA, Prophet, LightGBM, LSTM, Ensemble)

**Goal**: Single source of truth for each logical component, called based on runtime flags.

---

## 1. Code Duplication Analysis

### 1.1 Identified Duplication Patterns

#### A. Parallel vs Sequential Paths
**Location**: `predict_disk_full_days()` (lines ~3660-4460)
- **Parallel path**: Lines 3660-3736
- **Sequential path**: Lines 3737-4460
- **Duplicated logic**:
  - Retrain target matching logic (~50 lines)
  - Train/test split calculation
  - Cached record handling
  - Forecast mode update logic (~150 lines)
  - Backtest metrics calculation (~100 lines)
  - Plot generation (~80 lines)

#### B. Training vs Forecast Modes
**Location**: `_process_single_disk()` (lines ~2987-3200)
- **Training path**: Full model training
- **Forecast path**: Minimal update logic
- **Duplicated logic**:
  - Prophet model fitting (different data windows)
  - Linear trend calculation
  - Hybrid ETA calculation
  - Alert severity calculation
  - Current percentage update

#### C. Model Type Duplication
**Patterns repeated across**:
- Disk models (`_process_single_disk`)
- I/O Network Crisis (`_process_single_node_io_crisis`)
- I/O Network Ensemble (`_process_single_node_io_ensemble`)
- Unified Correlated (`_process_single_cluster_training`)

**Common patterns**:
- Manifest key building
- Retrain target matching
- Cached model loading
- Forecast mode updates
- Backtest calculations
- Plot generation

#### D. Model Implementation Duplication ⚠️ **CRITICAL**
**Same model algorithms duplicated across different model types:**

**Prophet Implementation** (duplicated ~4-5 times):
- Host/Pod Ensemble: `build_ensemble_forecast_model()` (lines ~4633-5179)
- I/O Network Crisis: `_process_single_node_io_crisis()` (lines ~4970-5200)
- I/O Network Ensemble: `_process_single_node_io_ensemble()` (lines ~9564-10160)
- Unified Correlated: `_process_single_node_unified_correlated_model()` (lines ~10162-11000)
- Disk Models: `_process_single_disk()` (lines ~3200-3400)

**Each Prophet implementation duplicates**:
- Model initialization (daily_seasonality, weekly_seasonality, monthly_seasonality)
- Regressor handling (hour, is_weekend, day_of_week, month, day_of_month)
- Feature engineering (temporal features, lag features)
- Training logic (fit on train_ts vs recent_pdf)
- Forecast generation (make_future_dataframe, predict)
- Minimal update logic (forecast mode: last 7 days)

**ARIMA Implementation** (duplicated ~3 times):
- Host/Pod Ensemble: `build_ensemble_forecast_model()` (lines ~5200-5400)
- I/O Network Ensemble: `_process_single_node_io_ensemble()` (lines ~9800-9900)
- Unified Correlated: (ARIMA skipped, but structure exists)

**Each ARIMA implementation duplicates**:
- Order selection (auto_arima or manual)
- Stationarity checks
- Training logic
- Forecast generation
- Error handling (get_forecast vs forecast vs predict)

**LSTM Implementation** (duplicated ~3 times):
- Host/Pod Ensemble: `build_ensemble_forecast_model()` (lines ~5400-5600)
- I/O Network Ensemble: `_process_single_node_io_ensemble()` (lines ~9900-10000)
- Unified Correlated: `_process_single_node_unified_correlated_model()` (lines ~10500-10600)

**Each LSTM implementation duplicates**:
- Sequence preparation (LSTM_SEQ_LEN)
- Model architecture (layers, units, dropout)
- Training loop (LSTM_EPOCHS, batch size)
- Forecast generation (recursive prediction)
- Minimal update logic (fine-tuning on recent data)

**LightGBM Implementation** (duplicated ~3 times):
- Host/Pod Ensemble: `build_ensemble_forecast_model()` (lines ~4964-5179)
- I/O Network Ensemble: `_process_single_node_io_ensemble()` (lines ~10000-10100)
- Unified Correlated: `_process_single_node_unified_correlated_model()` (lines ~10600-10700)

**Each LightGBM implementation duplicates**:
- Feature engineering (temporal features, lag features)
- Dataset preparation (train/test split)
- Model parameters (num_leaves, learning_rate, etc.)
- Training with early stopping
- Forecast generation (recursive prediction for lags)
- Feature validation (predict_disable_shape_check workaround)

**Ensemble Combination** (duplicated ~3 times):
- Host/Pod Ensemble: Combines Prophet + ARIMA + LSTM + LightGBM
- I/O Network Ensemble: Combines Prophet + ARIMA + LSTM + LightGBM
- Unified Correlated: Combines Prophet + LSTM + LightGBM (ARIMA skipped)

**Each ensemble implementation duplicates**:
- Model weight calculation (MAE-based or equal weights)
- Prediction combination (min, mean, weighted average)
- Confidence score calculation
- Handling missing models (if one fails, use others)

---

## 2. Proposed Modular Architecture

### 2.1 Core Module Structure

```
modular-metrics-ai/
├── core/
│   ├── __init__.py
│   ├── config.py              # Configuration constants
│   ├── data_fetcher.py        # Prometheus/VictoriaMetrics queries
│   ├── preprocessor.py        # Data cleaning/normalization
│   ├── feature_engineering.py # Feature engineering (temporal, lag features, regressors)
│   └── data_validator.py     # Data quality checks after feature engineering (validity for training)
│
├── models/
│   ├── __init__.py
│   ├── base_processor.py      # Base class for all processors
│   ├── disk_processor.py      # Disk-specific logic
│   ├── io_network_processor.py # I/O Network logic
│   ├── host_pod_processor.py  # Host/Pod logic
│   └── unified_processor.py   # Unified correlated logic
│
├── algorithms/
│   ├── __init__.py
│   ├── base_model.py          # Base class for all ML algorithm implementations
│   ├── prophet_wrapper.py     # Prophet algorithm (training, backtesting, forecasting)
│   ├── arima_wrapper.py       # ARIMA algorithm (training, backtesting, forecasting)
│   ├── lstm_wrapper.py        # LSTM algorithm (training, backtesting, forecasting)
│   ├── lightgbm_wrapper.py    # LightGBM algorithm (training, backtesting, forecasting)
│   ├── linear_trend.py        # Linear trend calculator (training, backtesting, forecasting)
│   └── ensemble.py            # Ensemble combination logic (training, backtesting, forecasting)
│
├── training/
│   ├── __init__.py
│   ├── trainer.py             # Full training logic
│   ├── updater.py             # Forecast mode minimal updates
│   └── backtester.py          # Backtest calculations
│
├── execution/
│   ├── __init__.py
│   ├── orchestrator.py        # Unified parallel/sequential orchestrator
│   └── task_runner.py          # Single item processing wrapper
│
├── storage/
│   ├── __init__.py
│   ├── manifest_manager.py    # Manifest CRUD operations
│   └── model_loader.py        # Model save/load
│
├── visualization/
│   ├── __init__.py
│   ├── plot_generator.py      # Unified plot generation (matplotlib/plotly charts)
│   └── metrics_formatter.py   # Backtest metrics formatting (visual output for user)
│
└── main.py                    # Entry point (replaces current metrics.py)
```

---

## 3. Key Design Principles

### 3.1 Single Responsibility
Each module handles ONE concern:
- **`trainer.py`**: Only full training
- **`updater.py`**: Only forecast mode updates
- **`backtester.py`**: Only backtest calculations
- **`orchestrator.py`**: Only execution coordination (parallel/sequential)

### 3.2 Strategy Pattern for Modes
```python
# execution/orchestrator.py
class ExecutionOrchestrator:
    def process_items(self, items, processor_class, mode='auto'):
        """
        mode: 'auto' (decide based on count), 'parallel', 'sequential'
        """
        if mode == 'auto':
            mode = 'parallel' if len(items) > 10 else 'sequential'
        
        if mode == 'parallel':
            return self._process_parallel(items, processor_class)
        else:
            return self._process_sequential(items, processor_class)
```

### 3.3 Template Method Pattern for Processors
```python
# models/base_processor.py
class BaseProcessor:
    def process(self, item, mode='training'):
        """
        Template method - defines the flow, delegates specifics
        """
        # 1. Prepare and validate data
        data = self._prepare_data(item)
        validation = self._validate_data(data, mode)
        if not validation['is_valid']:
            return self._handle_invalid_data(item, validation)
        
        # 2. Check if retraining needed
        if self._needs_retrain(item, mode):
            return self._train(item, data, validation)
        
        # 3. Load cached model
        cached = self._load_cached(item)
        
        # 4. Update if forecast mode
        if mode == 'forecast':
            cached = self._update_forecast(item, cached, data, validation)
        
        # 5. Generate predictions
        predictions = self._predict(item, cached, data, mode)
        
        # 6. Calculate backtest if requested
        if mode == 'training' or show_backtest:
            metrics = self._backtest(item, cached, data)
        
        # 7. Generate plots if enabled
        if enable_plots:
            self._plot(item, predictions, metrics)
        
        return self._format_result(item, predictions, metrics)
    
    # Abstract methods - implemented by subclasses
    def _prepare_data(self, item): raise NotImplementedError
    def _validate_data(self, data, mode): 
        """Default validation using core.data_validator"""
        from core.data_validator import validate_training_data
        return validate_training_data(data, mode=mode)
    def _handle_invalid_data(self, item, validation): raise NotImplementedError
    def _train(self, item, data, validation): raise NotImplementedError
    def _update_forecast(self, item, cached, data, validation): raise NotImplementedError
    def _predict(self, item, cached, data, mode): raise NotImplementedError
    def _backtest(self, item, cached, data): raise NotImplementedError
    def _plot(self, item, predictions, metrics): raise NotImplementedError
```

---

## 4. Implementation Plan

### Phase 1: Extract Model Implementations (Week 1) ⚠️ **HIGHEST PRIORITY**
**Goal**: Create unified model implementations that eliminate ~1500 lines of duplication

1. **Create `algorithms/base_model.py`**
   - Base class for all forecasting models
   - Common interface: `train()`, `predict()`, `update_forecast()`, `backtest()`
   - Handles model persistence (save/load)

2. **Create `core/feature_engineering.py`**
   - Extract temporal feature creation (hour, is_weekend, day_of_week, month, day_of_month)
   - Extract lag feature creation (lag_1, lag_3, lag_day, rolling_mean_3)
   - Extract regressor preparation (for Prophet)
   - Used by all models: Prophet (regressors), LightGBM (features), LSTM (preprocessing)

3. **Create `core/data_validator.py`** ⚠️ **CRITICAL**
   - **Data quality checks after feature engineering** to ensure data is valid for training
   - Validations:
     - **Minimum data points**: Check if enough data for training (e.g., `len(data) >= 100`)
     - **Empty data check**: Ensure data is not empty after feature engineering
     - **Target variable validation**:
       - Check for constant values (all same value → no variance)
       - Check for sufficient unique values (e.g., `nunique() > 1`)
       - Check for NaN/None in target after dropna
     - **Feature validation**:
       - Check for NaN/None in features (after lag features may introduce NaNs)
       - Check for infinite values
       - Check for constant features (no variance)
     - **Time series validation**:
       - Check for sufficient time span (e.g., minimum days for seasonality)
       - Check for gaps in time series (missing periods)
       - Check for frequency consistency
     - **Statistics validation**:
       - Check mean, std, min, max are reasonable
       - Flag outliers or anomalies
   - **Returns validation result**:
     - `is_valid: bool` - Whether data is valid for training
     - `warnings: List[str]` - Non-critical issues (e.g., low variance)
     - `errors: List[str]` - Critical issues (e.g., insufficient data)
     - `stats: dict` - Data statistics for logging
   - **Used by**: All processors before training to validate data quality

3. **Create `algorithms/prophet_wrapper.py`** ⚠️ **CRITICAL**
   - **Unified Prophet implementation** replacing 4-5 duplicated versions
   - Support for:
     - Full training mode (all data)
     - Forecast mode minimal update (last 7 days)
     - Regressor handling (temporal + metric features)
     - Seasonality configuration (daily, weekly, monthly)
     - Frequency inference
   - Used by: Host/Pod, I/O Network, Unified Correlated, Disk models

4. **Create `algorithms/arima_wrapper.py`** ⚠️ **CRITICAL**
   - **Unified ARIMA implementation** replacing 3 duplicated versions
   - Support for:
     - Auto order selection
     - Manual order specification
     - Stationarity handling
     - Forecast generation (get_forecast, forecast, predict fallbacks)
   - Used by: Host/Pod, I/O Network (Unified Correlated skips ARIMA)

5. **Create `algorithms/lstm_wrapper.py`** ⚠️ **CRITICAL**
   - **Unified LSTM implementation** replacing 3 duplicated versions
   - Support for:
     - Sequence preparation (LSTM_SEQ_LEN)
     - Model architecture configuration
     - Full training (LSTM_EPOCHS)
     - Forecast mode fine-tuning (2 days, 2 epochs)
     - Recursive prediction
   - Used by: Host/Pod, I/O Network, Unified Correlated

6. **Create `algorithms/lightgbm_wrapper.py`** ⚠️ **CRITICAL**
   - **Unified LightGBM implementation** replacing 3 duplicated versions
   - Support for:
     - Feature engineering integration (temporal + lag features)
     - Dataset preparation
     - Training with early stopping
     - Recursive prediction for lag features
     - Feature validation handling
   - Used by: Host/Pod, I/O Network, Unified Correlated

7. **Create `algorithms/ensemble.py`** ⚠️ **CRITICAL**
   - **Unified ensemble combination** replacing 3 duplicated versions
   - Support for:
     - Weight calculation (MAE-based, equal weights)
     - Prediction combination (min, mean, weighted average)
     - Confidence score calculation
     - Handling missing models gracefully
   - Used by: Host/Pod, I/O Network, Unified Correlated

8. **Create `algorithms/linear_trend.py`**
   - Extract linear trend calculation (used by Disk models)
   - Make it reusable for any time series

### Phase 2: Extract Core Utilities (Week 1-2)
**Goal**: Extract reusable utilities without changing behavior

1. **Create `storage/manifest_manager.py`**
   - Extract manifest key building logic
   - Extract retrain target matching logic
   - Extract cached record sanitization

### Phase 3: Extract Training/Update Logic (Week 2)
**Goal**: Separate training from forecast updates (now using unified model wrappers)

1. **Create `training/trainer.py`**
   - Uses unified model wrappers from Phase 1
   - Orchestrates full training for all model types
   - Handles train/test split
   - Calls: `prophet_wrapper.train()`, `arima_wrapper.train()`, etc.

2. **Create `training/updater.py`**
   - Uses unified model wrappers from Phase 1
   - Orchestrates forecast mode minimal updates
   - Calls: `prophet_wrapper.update_forecast()`, `arima_wrapper.update_forecast()`, etc.
   - Handles hybrid calculations (linear + prophet for Disk models)

3. **Create `training/backtester.py`**
   - Uses unified model wrappers from Phase 1
   - Calls: `prophet_wrapper.backtest()`, `arima_wrapper.backtest()`, etc.
   - Calculate MAE, MAPE, confidence levels
   - Format metrics for display

### Phase 4: Unified Orchestrator (Week 2-3)
**Goal**: Single execution path for parallel/sequential

1. **Create `execution/orchestrator.py`**
   - Unified `process_items()` function
   - Auto-detects parallel vs sequential
   - Handles result aggregation
   - Manages manifest snapshots for parallel workers

2. **Create `execution/task_runner.py`**
   - Wrapper for single item processing
   - Handles exceptions gracefully
   - Returns standardized result format

### Phase 5: Model-Specific Processors (Week 3)
**Goal**: Create processors for each model type

1. **Create `models/base_processor.py`**
   - Base class with template method
   - Common utilities (key building, retrain checking)

2. **Create `models/disk_processor.py`**
   - Inherits from `BaseProcessor`
   - Implements disk-specific logic:
     - Linear + Prophet hybrid
     - Threshold-based ETA calculation
     - Mountpoint handling

3. **Create `models/io_network_processor.py`**
   - I/O Network crisis and ensemble logic
   - Correlation-based root cause analysis

4. **Create `models/host_pod_processor.py`**
   - Host/Pod ensemble models
   - Cluster aggregation

5. **Create `models/unified_processor.py`**
   - Unified correlated models
   - Multi-metric feature engineering

### Phase 6: Visualization Module (Week 3-4)
**Goal**: Unified visualization (both plotting and text formatting for user display)

1. **Create `visualization/plot_generator.py`**
   - Unified plot generation for all model types
   - Support forecast and backtest plots
   - Handle plot flags (enable_forecast_plots, enable_backtest_plots)
   - Matplotlib/Plotly charts

2. **Create `visualization/metrics_formatter.py`**
   - Format backtest metrics for display on screen
   - Visual output for user (text formatting)
   - Used by training modules to display metrics

### Phase 7: Integration & Testing (Week 4)
**Goal**: Replace current code with modular version

1. **Create `main.py`**
   - Entry point that uses all modules
   - Maintains same CLI interface
   - Preserves all existing flags

2. **Testing Strategy**:
   - Start with `--training --parallel` (known working)
   - Verify each mode independently:
     - `--training --parallel` ✓
     - `--training` (sequential) ✓
     - `--forecast --parallel` ✓
     - `--forecast` (sequential) ✓
     - `--show-backtest` ✓
   - Compare outputs with current working version

---

## 5. Migration Strategy

### 5.1 Incremental Approach
1. **Copy working `--training --parallel` code** as base
2. **Extract modules one at a time** (test after each)
3. **Replace duplicated code** with module calls
4. **Verify behavior matches** after each replacement

### 5.2 Backward Compatibility
- Maintain same CLI interface
- Maintain same output format
- Maintain same file structure (model files, manifests)
- Preserve all existing flags

### 5.3 Testing Checklist
For each model type (Disk, I/O Network, Host/Pod, Unified):
- [ ] `--training --parallel` produces identical results
- [ ] `--training` (sequential) produces identical results
- [ ] `--forecast --parallel` produces identical results
- [ ] `--forecast` (sequential) produces identical results
- [ ] `--show-backtest` works correctly
- [ ] Plot generation works (if enabled)
- [ ] Manifest updates correctly
- [ ] Model files saved/loaded correctly

---

## 6. Code Examples

### 6.1 Before (Duplicated)
```python
# In predict_disk_full_days() - Parallel path
if use_parallel:
    processed_results = Parallel(n_jobs=n_workers)(
        delayed(_process_single_disk)(...) for item in disk_groups
    )
    # Aggregate results...
    
# In predict_disk_full_days() - Sequential path  
else:
    for item in disk_groups:
        result = _process_single_disk(...)
        # Aggregate results... (SAME LOGIC)
```

### 6.2 After (Unified)
```python
# In main.py
from execution.orchestrator import ExecutionOrchestrator
from models.disk_processor import DiskProcessor

orchestrator = ExecutionOrchestrator()
processor = DiskProcessor(manifest, retrain_targets, forecast_mode, ...)

results = orchestrator.process_items(
    items=disk_groups,
    processor_class=DiskProcessor,
    mode='auto'  # or 'parallel'/'sequential'
)
```

### 6.3 Training vs Forecast (Before)
```python
# In _process_single_disk()
if forecast_mode:
    # 150 lines of forecast update logic
    cached_record = update_forecast(...)
else:
    # 200 lines of training logic
    result = train_model(...)
```

### 6.4 Training vs Forecast (After)
```python
# In models/disk_processor.py
from training.trainer import Trainer
from training.updater import ForecastUpdater

class DiskProcessor(BaseProcessor):
    def process(self, item, mode='training'):
        if mode == 'forecast':
            return ForecastUpdater.update_disk(item, cached)
        else:
            return Trainer.train_disk(item)
```

---

## 7. Benefits

1. **Eliminate Duplication**: ~3500+ lines of duplicated code removed
   - ~1500 lines: Model implementations (Prophet, ARIMA, LSTM, LightGBM, Ensemble)
   - ~2000 lines: Parallel/Sequential, Training/Forecast/Backtest, Model types
2. **Single Source of Truth**: Each logical component exists once
   - **One Prophet implementation** used by all model types
   - **One ARIMA implementation** used by all model types
   - **One LSTM implementation** used by all model types
   - **One LightGBM implementation** used by all model types
   - **One Ensemble implementation** used by all model types
3. **Easier Testing**: Test model implementations once, reuse everywhere
4. **Easier Maintenance**: Fix bugs in one place (e.g., Prophet regressor bug → fixed everywhere)
5. **Easier Extension**: 
   - Add new model types by inheriting `BaseProcessor`
   - Add new algorithms by creating new wrapper (e.g., `xgboost_wrapper.py`)
6. **Better Readability**: Clear separation of concerns
7. **Consistency**: All model types use same algorithm implementations → consistent behavior

---

## 8. Risk Mitigation

1. **Start with working code**: Use `--training --parallel` as base
2. **Incremental changes**: Extract one module at a time
3. **Comprehensive testing**: Verify each mode after changes
4. **Keep old code**: Don't delete until new code is verified
5. **Version control**: Commit after each successful extraction

---

## 9. Success Criteria

✅ All modes (`--training`, `--forecast`, `--show-backtest`) work  
✅ Both execution paths (`--parallel`, sequential) work  
✅ Output matches current working version exactly  
✅ Code duplication reduced by >80%  
✅ All existing tests pass  
✅ No regression in functionality  

---

## Next Steps

1. **Review this plan** with team
2. **Create directory structure** in `modular-metrics-ai/`
3. **Start with Phase 1** (Core Utilities)
4. **Test incrementally** after each phase
5. **Document as we go** (docstrings, README)

---

**Ready to proceed?** I'll start with Phase 1, extracting the manifest manager and linear trend calculator as the first reusable modules.


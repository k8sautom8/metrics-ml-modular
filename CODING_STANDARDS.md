# Coding Standards & Project Structure
## Metrics AI - Modular Architecture

**Last Updated**: 2025-01-05  
**Purpose**: Coding standards, best practices, and project structure reference

---

## 📋 Table of Contents

1. [Core Principles](#core-principles)
2. [Do's and Don'ts](#dos-and-donts)
3. [Project Structure](#project-structure)
4. [Module Descriptions](#module-descriptions)
5. [Code Patterns](#code-patterns)
6. [Testing Standards](#testing-standards)

---

## 🎯 Core Principles

### 1. **Single Source of Truth**
- Each logical component exists **ONCE** in the codebase
- No code duplication across parallel/sequential, training/forecast, or model types
- Shared functionality lives in `core/` or appropriate shared modules

### 2. **Modular Architecture**
- Clear separation of concerns: algorithms, models, training, execution, visualization
- Template Method Pattern for model processors (`BaseProcessor`)
- Strategy Pattern for execution modes (parallel/sequential)
- Dependency injection for testability

### 3. **Incremental Refactoring**
- Start from working code (`--training --parallel` baseline)
- Extract and test one module at a time
- Never break existing functionality
- Verify all modes work after each change

### 4. **Centralized State Management**
- Global state managed through `IdentityCache` singleton
- No scattered global dictionaries
- Controlled access via methods, not direct dictionary access

---

## ✅ Do's and Don'ts

### ✅ **DO:**

#### Code Organization
- ✅ **DO** extract shared logic to `core/` modules
- ✅ **DO** use the Template Method Pattern (`BaseProcessor`) for model processors
- ✅ **DO** use the Strategy Pattern for execution modes (parallel/sequential)
- ✅ **DO** keep algorithms in `algorithms/` - pure ML logic only
- ✅ **DO** keep domain logic in `models/` - uses algorithms, doesn't implement them
- ✅ **DO** use lazy imports to avoid circular dependencies
- ✅ **DO** use type hints for function signatures
- ✅ **DO** add docstrings to all public functions and classes

#### State Management
- ✅ **DO** use `IdentityCache` singleton for all identity-related state
- ✅ **DO** use `get_identity_cache()` to access the cache instance
- ✅ **DO** use cache methods (`get_dns()`, `set_dns()`, etc.) instead of direct dict access
- ✅ **DO** preserve `raw_label` and `entity` in model results for correct hostname display

#### Error Handling
- ✅ **DO** ensure functions never return `None` for critical values (use "unknown" as fallback)
- ✅ **DO** add fallback logic: `if not node: node = str(entity) if entity else "unknown"`
- ✅ **DO** validate data before processing (use `data_validator.py`)
- ✅ **DO** handle exceptions gracefully and provide meaningful error messages
- ✅ **DO** use `Optional[Type]` in type hints when values can be None

#### Performance
- ✅ **DO** use `time_block` context manager for performance measurement
- ✅ **DO** add performance timing to loops and major functions
- ✅ **DO** use `--v` or `-vv` flags to enable performance logging
- ✅ **DO** check `VERBOSE_LEVEL` at runtime, not import time

#### Testing
- ✅ **DO** test all execution modes after changes:
  - `--training --parallel`
  - `--training` (sequential)
  - `--forecast --parallel`
  - `--forecast` (sequential)
  - `--show-backtest`
- ✅ **DO** compare outputs with previous working version
- ✅ **DO** verify no regressions before committing

#### Code Quality
- ✅ **DO** follow PEP 8 style guidelines
- ✅ **DO** use descriptive variable names
- ✅ **DO** keep functions focused (single responsibility)
- ✅ **DO** add comments for complex logic
- ✅ **DO** update docstrings when changing function behavior

---

### ❌ **DON'T:**

#### Code Duplication
- ❌ **DON'T** duplicate code between parallel and sequential paths
- ❌ **DON'T** duplicate algorithm implementations (Prophet, ARIMA, LSTM, LightGBM)
- ❌ **DON'T** duplicate model logic across Disk, I/O Network, Host/Pod processors
- ❌ **DON'T** copy-paste code - extract to shared module instead
- ❌ **DON'T** create separate functions for cached vs non-cached - use flags instead

#### State Management
- ❌ **DON'T** use global dictionaries directly (`DNS_CACHE`, `CANON_SOURCE_MAP`, etc.)
- ❌ **DON'T** modify global state without using `IdentityCache` methods
- ❌ **DON'T** create new global variables - use `IdentityCache` or pass as parameters
- ❌ **DON'T** forget to preserve `raw_label` when storing/loading models

#### Architecture Violations
- ❌ **DON'T** put ML algorithm logic in `models/` - use `algorithms/` instead
- ❌ **DON'T** put domain logic in `algorithms/` - keep it pure ML
- ❌ **DON'T** create special functions for cached models - use unified function with `cached=True/False` flag
- ❌ **DON'T** hardcode execution paths - use `execution/orchestrator.py`

#### Error Handling
- ❌ **DON'T** return `None` for critical values (node names, entity labels)
- ❌ **DON'T** ignore validation errors - always handle invalid data
- ❌ **DON'T** use bare `except:` clauses - catch specific exceptions
- ❌ **DON'T** fail silently - log errors and provide user feedback

#### Performance
- ❌ **DON'T** check `VERBOSE_LEVEL` at import time - check at runtime
- ❌ **DON'T** add performance overhead in production code paths
- ❌ **DON'T** measure performance without `--v` flag protection

#### Code Quality
- ❌ **DON'T** use magic numbers - use named constants
- ❌ **DON'T** use abbreviations in variable names (`df` is OK, `tmp` is not)
- ❌ **DON'T** write functions longer than 100 lines - break them down
- ❌ **DON'T** use mutable default arguments (`def func(arg=[])` - use `None` instead)
- ❌ **DON'T** forget to update docstrings when changing behavior

---

## 📁 Project Structure

```
modular-metrics-ai/
├── metrics.py                    # Main entry point - orchestrates all processing
├── algorithms/                   # Pure ML algorithm implementations
│   ├── __init__.py
│   ├── prophet.py                # Prophet forecasting algorithm
│   ├── arima.py                  # ARIMA forecasting algorithm
│   ├── lstm.py                   # LSTM neural network algorithm
│   └── lightgbm.py               # LightGBM gradient boosting algorithm
│
├── models/                       # Domain-specific model processors
│   ├── __init__.py
│   ├── base_processor.py         # Base class (Template Method Pattern)
│   ├── disk_processor.py         # Disk capacity forecasting processor
│   └── io_network_processor.py  # I/O Network crisis forecasting processor
│
├── training/                     # Training, backtesting, and prediction logic
│   ├── __init__.py
│   ├── trainer.py                # Full model training orchestration
│   ├── backtest.py                # Backtest calculations and metrics
│   ├── predictor.py               # Prediction logic
│   ├── forecast_updater.py        # Forecast mode minimal updates
│   └── ensemble_wrapper.py        # Ensemble model wrapper
│
├── core/                         # Core utilities and data pipeline
│   ├── __init__.py
│   ├── preprocessor.py            # Data preparation and train/test splits
│   ├── feature_engineering.py     # Feature creation (temporal, lag, cyclical)
│   ├── data_validator.py          # Data quality validation
│   ├── identity_cache.py          # Centralized identity state management
│   ├── cluster_identifier.py      # Kubernetes cluster detection
│   ├── linear_trend.py            # Linear trend calculations
│   ├── performance.py             # Performance measurement utilities
│   └── utils.py                   # Shared utility functions
│
├── execution/                    # Execution orchestration
│   ├── __init__.py
│   ├── orchestrator.py            # Unified parallel/sequential execution
│   └── task_runner.py              # Single item processing wrapper
│
├── visualization/                # Visual output for users
│   ├── plot_generator.py          # Unified plot generation (matplotlib/plotly)
│   └── metrics_formatter.py       # Backtest metrics formatting (screen output)
│
├── anomaly/                      # Anomaly detection
│   └── classifier.py              # Isolation Forest anomaly classifier
│
├── cli/                          # Command-line interface
│   └── forecast_runner.py         # Forecast mode runner
│
├── storage/                      # Model storage (future)
│
├── crisis/                       # Crisis detection (future)
│
├── model_files/                  # Saved model files (generated)
├── forecast_plots/               # Generated plots (generated)
│
└── test_*.py                     # Integration and unit tests
```

---

## 📚 Module Descriptions

### **Root Level**

#### `metrics.py`
- **Purpose**: Main entry point and orchestration
- **Responsibilities**:
  - CLI argument parsing
  - Data fetching from Prometheus/VictoriaMetrics
  - Cluster identification
  - Calling processors for different model types
  - Coordinating training, forecasting, and backtesting
- **Key Functions**: `run_training_mode()`, `run_forecast_mode()`, `predict_disk_full_days()`

---

### **`algorithms/` - Pure ML Algorithms**

#### `algorithms/prophet.py`
- **Purpose**: Prophet forecasting algorithm implementation
- **Responsibilities**: Prophet model creation, fitting, prediction
- **Used by**: All model types (Disk, I/O Network, Unified Ensemble)
- **Key Functions**: `create_prophet_model()`, `fit_prophet()`, `predict_prophet()`

#### `algorithms/arima.py`
- **Purpose**: ARIMA forecasting algorithm implementation
- **Responsibilities**: ARIMA model creation, fitting, prediction
- **Used by**: Ensemble models
- **Key Functions**: `create_arima_model()`, `fit_arima()`, `predict_arima()`

#### `algorithms/lstm.py`
- **Purpose**: LSTM neural network algorithm implementation
- **Responsibilities**: LSTM model creation, training, prediction
- **Used by**: Ensemble models (optional, requires TensorFlow)
- **Key Functions**: `create_lstm_model()`, `train_lstm()`, `predict_lstm()`

#### `algorithms/lightgbm.py`
- **Purpose**: LightGBM gradient boosting algorithm implementation
- **Responsibilities**: LightGBM model creation, training, prediction
- **Used by**: Ensemble models with feature engineering
- **Key Functions**: `create_lightgbm_model()`, `train_lightgbm()`, `predict_lightgbm()`

---

### **`models/` - Domain-Specific Processors**

#### `models/base_processor.py`
- **Purpose**: Base class for all model processors (Template Method Pattern)
- **Responsibilities**:
  - Defines processing flow: prepare → validate → train/load → update → predict → backtest → plot → format
  - Delegates specifics to subclasses
- **Key Methods**: `process()`, `_prepare_data()`, `_validate_data()`, `_train()`, `_predict()`, `_backtest()`, `_plot()`, `_format_result()`

#### `models/disk_processor.py`
- **Purpose**: Disk capacity forecasting processor
- **Responsibilities**:
  - Disk usage data preparation
  - Hybrid ETA calculation (linear + Prophet)
  - Alert severity calculation (CRITICAL, WARNING, SOON, OK)
  - Disk-specific validation and formatting
- **Inherits from**: `BaseProcessor`
- **Key Methods**: `_prepare_data()`, `_train()`, `_predict()`, `_format_result()`

#### `models/io_network_processor.py`
- **Purpose**: I/O Network crisis forecasting processor
- **Responsibilities**:
  - I/O wait and network bandwidth data preparation
  - Crisis threshold detection
  - Hybrid ETA calculation for crisis prediction
  - I/O Network-specific validation and formatting
- **Inherits from**: `BaseProcessor`
- **Key Methods**: `_prepare_data()`, `_train()`, `_predict()`, `_format_result()`

---

### **`training/` - Training & Prediction Logic**

#### `training/trainer.py`
- **Purpose**: Full model training orchestration
- **Responsibilities**:
  - Coordinates training of all algorithms (Prophet, ARIMA, LSTM, LightGBM)
  - Feature engineering for LightGBM
  - Model selection and ensemble creation
- **Key Functions**: `train_ensemble()`, `train_prophet()`, `train_arima()`, `train_lstm()`, `train_lightgbm()`

#### `training/backtest.py`
- **Purpose**: Backtest calculations and metrics
- **Responsibilities**:
  - Train/test split management
  - Backtest predictions for all models
  - Metric calculations (MAE, RMSE, SMAPE, Confidence)
- **Key Functions**: `calculate_backtest_metrics()`, `calculate_smape()`, `calculate_model_confidence()`

#### `training/predictor.py`
- **Purpose**: Prediction logic
- **Responsibilities**:
  - Generating forecasts from trained models
  - Handling cached vs fresh predictions
- **Key Functions**: `predict_ensemble()`, `predict_from_cached()`

#### `training/forecast_updater.py`
- **Purpose**: Forecast mode minimal updates
- **Responsibilities**:
  - Updating cached models with recent data (last 7 days)
  - Fast incremental updates for frequent forecast runs
- **Key Functions**: `update_forecast()`, `minimal_prophet_update()`

#### `training/ensemble_wrapper.py`
- **Purpose**: Ensemble model wrapper and integration
- **Responsibilities**:
  - Wrapping ensemble training/prediction for unified interface
  - Integration with data preparation and backtesting
- **Key Functions**: `build_ensemble_forecast_model()`, `train_or_load_ensemble()`

---

### **`core/` - Core Utilities**

#### `core/preprocessor.py`
- **Purpose**: Data preparation and train/test splits
- **Responsibilities**:
  - Aggregating metrics by entity
  - Merging features (host CPU, memory, pod metrics, etc.)
  - Determining target variable
  - Train/test split (80/20 default)
- **Key Functions**: `prepare_training_data()`, `aggregate_metrics()`, `merge_features()`

#### `core/feature_engineering.py`
- **Purpose**: Feature creation for ML models
- **Responsibilities**:
  - Temporal features (hour, day_of_week, month, is_weekend)
  - Cyclical encoding (sine/cosine for hour, day_of_week, month, day_of_month)
  - Lag features (lag_1, lag_3, lag_6, lag_12, lag_day)
  - Rolling means (rolling_mean_3, rolling_mean_6, rolling_mean_12)
- **Key Functions**: `add_temporal_features()`, `add_cyclical_features()`, `add_lag_features()`, `add_rolling_features()`

#### `core/data_validator.py`
- **Purpose**: Data quality validation
- **Responsibilities**:
  - Checking data sufficiency (minimum points, train/test split)
  - Detecting constant values (no variance)
  - Checking for NaN/infinite values
  - Validating feature counts
- **Key Functions**: `validate_training_data()`, `check_data_quality()`

#### `core/identity_cache.py`
- **Purpose**: Centralized identity state management (Singleton)
- **Responsibilities**:
  - Managing DNS cache
  - Managing canonical source mappings
  - Managing instance alias maps
  - Thread-safe access to identity state
- **Key Classes**: `IdentityCache`
- **Key Functions**: `get_identity_cache()`

#### `core/cluster_identifier.py`
- **Purpose**: Kubernetes cluster detection
- **Responsibilities**:
  - Identifying Kubernetes clusters from pod metrics
  - Classifying nodes as cluster members or standalone
  - Building cluster topology
- **Key Functions**: `identify_clusters()`, `summarize_instance_roles()`

#### `core/linear_trend.py`
- **Purpose**: Linear trend calculations
- **Responsibilities**:
  - Calculating linear ETA from growth rate
  - Hybrid ETA calculation (combining linear + Prophet)
  - Severity calculation (CRITICAL, WARNING, SOON, OK)
- **Key Functions**: `calculate_linear_eta()`, `calculate_hybrid_eta()`, `calculate_severity()`

#### `core/performance.py`
- **Purpose**: Performance measurement utilities
- **Responsibilities**:
  - Timing functions and loops
  - Calculating rolling averages (5-iteration average)
  - Performance summary reporting
- **Key Functions**: `time_block()`, `start_timer()`, `stop_timer()`, `print_perf_summary()`

#### `core/utils.py`
- **Purpose**: Shared utility functions
- **Responsibilities**:
  - Canonical identity resolution
  - Canonical node label formatting (with IP addresses)
  - Key building for manifests
  - Node name sanitization
- **Key Functions**: `canonical_identity()`, `canonical_node_label()`, `build_disk_key()`, `build_io_net_key()`

---

### **`execution/` - Execution Orchestration**

#### `execution/orchestrator.py`
- **Purpose**: Unified parallel/sequential execution
- **Responsibilities**:
  - Determining execution mode (parallel vs sequential)
  - Managing worker threads
  - Coordinating item processing
- **Key Functions**: `process_items()`

#### `execution/task_runner.py`
- **Purpose**: Single item processing wrapper
- **Responsibilities**:
  - Wrapping processor calls with error handling
  - Standardizing result format
  - Exception handling and logging
- **Key Functions**: `run_task()`, `process_single_item()`

---

### **`visualization/` - Visual Output**

#### `visualization/plot_generator.py`
- **Purpose**: Unified plot generation
- **Responsibilities**:
  - Generating forecast plots (matplotlib/plotly)
  - Generating backtest plots
  - Crisis plots (I/O Network, Disk)
  - Unified `plot_time_series()` function for all plot types
- **Key Functions**: `plot_time_series()`, `generate_ensemble_forecast_plot()`, `generate_crisis_forecast_plot()`

#### `visualization/metrics_formatter.py`
- **Purpose**: Backtest metrics formatting (screen output)
- **Responsibilities**:
  - Formatting backtest metrics for display
  - Calculating error rates
  - Formatting SMAPE with inflation detection
  - Consistent formatting across all model types
- **Key Functions**: `format_backtest_metrics()`, `format_smape()`, `calculate_error_rate()`

---

### **`anomaly/` - Anomaly Detection**

#### `anomaly/classifier.py`
- **Purpose**: Isolation Forest anomaly classifier
- **Responsibilities**:
  - Detecting anomalous nodes compared to cluster baseline
  - Classification report generation
  - Anomaly attribution and root cause analysis
- **Key Functions**: `build_classification_model()`, `classify_anomalies()`

---

### **`cli/` - Command-Line Interface**

#### `cli/forecast_runner.py`
- **Purpose**: Forecast mode runner
- **Responsibilities**:
  - Continuous forecast runs with intervals
  - Forecast mode orchestration
- **Key Functions**: `run_forecast_continuous()`

---

## 🔧 Code Patterns

### Template Method Pattern
```python
# models/base_processor.py
class BaseProcessor(ABC):
    def process(self, item, mode='training'):
        data = self._prepare_data(item)
        validation = self._validate_data(data, mode)
        if not validation['is_valid']:
            return self._handle_invalid_data(item, validation)
        # ... continues with train/load, predict, backtest, plot, format
```

### Strategy Pattern for Execution
```python
# execution/orchestrator.py
def process_items(items, processor_func, max_workers=1):
    if max_workers == 1:
        # Sequential execution
    else:
        # Parallel execution
```

### Singleton Pattern for State
```python
# core/identity_cache.py
class IdentityCache:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance
```

### Lazy Import Pattern
```python
def _get_log_verbose():
    """Lazy import to avoid circular dependencies"""
    try:
        import metrics
        return getattr(metrics, 'log_verbose', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None
```

---

## 🧪 Testing Standards

### Test Coverage Requirements
- ✅ All execution modes must be tested
- ✅ Parallel and sequential paths must produce identical results
- ✅ Training and forecast modes must work correctly
- ✅ Backtest metrics must be calculated correctly

### Test Execution
```bash
# Test all modes
python3 metrics.py --training --parallel 4
python3 metrics.py --training
python3 metrics.py --forecast --parallel 4
python3 metrics.py --forecast
python3 metrics.py --show-backtest

# Integration tests
python3 test_modular_integration.py
python3 test_modular_components.py
```

### Test Checklist
- [ ] All modes execute without errors
- [ ] Outputs match previous working version
- [ ] No regressions introduced
- [ ] Performance metrics work with `-vv` flag
- [ ] Instance names display correctly (no "None")
- [ ] Plots generate when `--plot` flag is used
- [ ] Backtest metrics display correctly

---

## 📝 Additional Notes

### Performance Measurement
- Use `time_block` context manager for timing code blocks
- Performance metrics only print when `VERBOSE_LEVEL > 0` (use `-v` or `-vv`)
- Check `VERBOSE_LEVEL` at runtime, not import time

### Plot Generation
- Controlled **only** via `--plot` flag (`forecast`, `backtest`, `both`)
- No automatic plot generation
- All plots use unified `plot_time_series()` function

### Model Caching
- Use manifest-based storage for efficient model management
- Preserve `raw_label` and `entity` in manifest entries
- Use unified functions with `cached=True/False` flags, not separate functions

### Error Handling
- Never return `None` for critical values - use "unknown" as fallback
- Always validate data before processing
- Provide meaningful error messages to users

---

**End of Coding Standards Document**



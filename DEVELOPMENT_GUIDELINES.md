# Development Guidelines & System Prompt
## Metrics AI Modular Refactoring Project

**Last Updated**: 2025-01-03  
**Purpose**: Reference document for all code changes to ensure consistency and prevent regressions

---

## 🎯 Core Principles

### 1. **Single Source of Truth**
- **NEVER duplicate code** - Each logical component exists ONCE
- If you find yourself copying code, STOP and extract it to a shared module
- All model implementations (Prophet, ARIMA, LSTM, LightGBM, Ensemble) must be unified
- All execution paths (parallel/sequential) must use the same logic
- All modes (training/forecast/backtest) must use the same core functions

### 2. **Start with Working Code**
- **Base**: Always start from `--training --parallel` code (known working)
- **Verify**: Before extracting, verify the code works correctly
- **Test**: After extraction, verify it still works identically
- **Never**: Don't rewrite working code - extract and refactor incrementally

### 3. **Incremental Changes**
- **One module at a time** - Extract one component, test, then proceed
- **Don't change multiple things** - If something breaks, you won't know what caused it
- **Commit after each successful extraction** - Version control is your safety net
- **Keep old code** - Don't delete until new code is verified working

### 4. **Never Break Existing Functionality**
- **Before ANY change**: Verify current behavior works
- **After EVERY change**: Test all modes:
  - ✅ `--training --parallel` (baseline)
  - ✅ `--training` (sequential)
  - ✅ `--forecast --parallel`
  - ✅ `--forecast` (sequential)
  - ✅ `--show-backtest`
- **Compare outputs**: New code must produce identical results to old code
- **Regression testing**: If it worked before, it must work after

---

## 📁 Module Structure & Responsibilities

### `core/` - Data Pipeline
- **`data_fetcher.py`**: Prometheus/VictoriaMetrics queries
- **`preprocessor.py`**: Data cleaning/normalization
- **`feature_engineering.py`**: Feature creation (temporal, lag, regressors)
- **`data_validator.py`**: Quality checks after feature engineering
  - Validates data is suitable for training
  - Flags concerns (insufficient data, constant values, etc.)
  - Returns: `is_valid`, `warnings`, `errors`, `stats`

### `algorithms/` - ML Algorithm Implementations
- **Purpose**: Unified ML algorithm implementations (NOT just forecasting)
- **Used for**: Training, Backtesting, AND Forecasting
- **Modules**:
  - `base_model.py`: Base class for all algorithms
  - `prophet_wrapper.py`: Single unified Prophet (replaces 4-5 duplicates)
  - `arima_wrapper.py`: Single unified ARIMA (replaces 3 duplicates)
  - `lstm_wrapper.py`: Single unified LSTM (replaces 3 duplicates)
  - `lightgbm_wrapper.py`: Single unified LightGBM (replaces 3 duplicates)
  - `linear_trend.py`: Linear trend calculator
  - `ensemble.py`: Single unified ensemble (replaces 3 duplicates)

### `models/` - Domain-Specific Processors
- **Purpose**: Domain logic (Disk, I/O Network, Host/Pod, Unified)
- **Inherits from**: `base_processor.py` (template method pattern)
- **Uses**: Algorithms from `algorithms/`, utilities from `core/`

### `training/` - Training & Update Logic
- **`trainer.py`**: Full training orchestration (uses algorithms from `algorithms/`)
- **`updater.py`**: Forecast mode minimal updates (uses algorithms from `algorithms/`)
- **`backtester.py`**: Backtest calculations (uses algorithms from `algorithms/`)

### `execution/` - Execution Orchestration
- **`orchestrator.py`**: Unified parallel/sequential execution
- **`task_runner.py`**: Single item processing wrapper

### `storage/` - Model & Manifest Management
- **`manifest_manager.py`**: Manifest CRUD operations
- **`model_loader.py`**: Model save/load

### `visualization/` - Visual Output for User
- **`plot_generator.py`**: Unified plot generation (matplotlib/plotly charts)
- **`metrics_formatter.py`**: Backtest metrics formatting (visual text output for user on screen)

---

## 🔍 Code Duplication Patterns to Eliminate

### Pattern 1: Parallel vs Sequential
**Problem**: Same logic duplicated in parallel and sequential paths  
**Solution**: Use `execution/orchestrator.py` - single execution path

### Pattern 2: Training vs Forecast vs Backtest
**Problem**: Same logic with different data windows  
**Solution**: Use `training/trainer.py`, `training/updater.py`, `training/backtester.py`

### Pattern 3: Model Type Duplication
**Problem**: Same patterns across Disk, I/O Network, Host/Pod, Unified  
**Solution**: Use `models/base_processor.py` with template method pattern

### Pattern 4: Algorithm Implementation Duplication ⚠️ **CRITICAL**
**Problem**: Prophet/ARIMA/LSTM/LightGBM/Ensemble duplicated 3-5 times  
**Solution**: Single implementation in `algorithms/` used by all model types

---

## ✅ Pre-Change Checklist

Before making ANY code change, verify:

- [ ] **Current behavior works**: Test `--training --parallel` (baseline)
- [ ] **Understand the code**: Read and understand what you're changing
- [ ] **Check dependencies**: What else uses this code?
- [ ] **Plan the change**: How will you extract/refactor?
- [ ] **Test after change**: Verify all modes still work
- [ ] **Compare outputs**: Results must be identical

---

## ✅ Post-Change Checklist

After making ANY code change, verify:

- [ ] **All modes work**:
  - [ ] `--training --parallel` ✅
  - [ ] `--training` (sequential) ✅
  - [ ] `--forecast --parallel` ✅
  - [ ] `--forecast` (sequential) ✅
  - [ ] `--show-backtest` ✅
- [ ] **Outputs match**: Compare with previous working version
- [ ] **No regressions**: If it worked before, it works now
- [ ] **Code is modular**: No duplication introduced
- [ ] **Documentation updated**: Docstrings, comments reflect changes

---

## 🚫 Common Mistakes to Avoid

### ❌ DON'T:
1. **Copy-paste code** - Extract to shared module instead
2. **Change multiple things at once** - One change at a time
3. **Delete working code** - Keep until new code is verified
4. **Skip testing** - Always test all modes after changes
5. **Break existing functionality** - If it worked, it must still work
6. **Create new duplication** - Check if similar code exists first
7. **Rename without updating all references** - Use find/replace carefully
8. **Assume it works** - Verify with actual test runs

### ✅ DO:
1. **Extract common code** - Create shared modules
2. **Test incrementally** - After each small change
3. **Keep old code** - Until new code is verified
4. **Test all modes** - Every time, no exceptions
5. **Compare outputs** - Ensure identical results
6. **Check for duplication** - Before adding new code
7. **Update all references** - When renaming/moving
8. **Verify with test runs** - Don't assume, test

---

## 📋 Feature Engineering Rules

### Location: `core/feature_engineering.py`
- **NOT** in `algorithms/` (it's data preparation, not model logic)
- **Used by**: All models (Prophet regressors, LightGBM features, LSTM preprocessing)

### Features to Create:
- **Temporal**: `hour`, `is_weekend`, `day_of_week`, `month`, `day_of_month`
- **Lag features**: `lag_1`, `lag_3`, `lag_day`, `rolling_mean_3`
- **Regressors**: For Prophet (temporal + metric features)

### Data Validation: `core/data_validator.py`
- **MUST validate** after feature engineering
- **Check**: Minimum data points, empty data, constant values, NaN/None, time series gaps
- **Return**: `is_valid`, `warnings`, `errors`, `stats`
- **Used by**: All processors before training

---

## 🔧 Algorithm Implementation Rules

### Location: `algorithms/` (NOT `forecasting/`)
- **Why**: These are ML algorithms used for training, backtesting, AND forecasting
- **Naming**: `*_wrapper.py` (e.g., `prophet_wrapper.py`)

### Each Algorithm Must Support:
1. **Training**: Full model training on all data
2. **Forecast Mode Update**: Minimal update (different per algorithm)
   - Prophet: Last 7 days
   - ARIMA: Full data (needs stationarity)
   - LSTM: Last 2 days, 2 epochs
   - LightGBM: Last 7 days
3. **Backtesting**: Evaluate on test data
4. **Prediction**: Generate forecasts

### Single Implementation Rule:
- **ONE** Prophet implementation used by ALL model types
- **ONE** ARIMA implementation used by ALL model types
- **ONE** LSTM implementation used by ALL model types
- **ONE** LightGBM implementation used by ALL model types
- **ONE** Ensemble implementation used by ALL model types

---

## 🧪 Testing Requirements

### Mandatory Tests After Every Change:
```bash
# 1. Baseline (must always work)
python metrics.py --training --parallel

# 2. Sequential training
python metrics.py --training

# 3. Forecast parallel
python metrics.py --forecast --parallel

# 4. Forecast sequential
python metrics.py --forecast

# 5. Backtest
python metrics.py --show-backtest
```

### Output Comparison:
- **Disk predictions**: Must match exactly
- **Model metrics**: MAE, MAPE, confidence must match
- **Alert levels**: CRITICAL/WARNING/SOON/OK must match
- **Plot generation**: Must work if enabled

### Regression Detection:
- If any mode fails → **STOP** and fix before proceeding
- If outputs differ → **STOP** and investigate
- If performance degrades → **STOP** and optimize

---

## 📝 Code Change Workflow

### Step 1: Preparation
1. Read the code you're changing
2. Understand dependencies
3. Test current behavior (`--training --parallel`)
4. Document what you're changing

### Step 2: Extraction/Refactoring
1. Create new module (if extracting)
2. Move code incrementally
3. Update imports
4. Test after each small change

### Step 3: Verification
1. Run all test modes
2. Compare outputs
3. Check for regressions
4. Verify no duplication introduced

### Step 4: Integration
1. Update all references
2. Remove old code (only after verification)
3. Update documentation
4. Commit with clear message

---

## 🎯 Success Criteria

A change is successful when:
- ✅ All modes work (`--training`, `--forecast`, `--show-backtest`, parallel & sequential)
- ✅ Outputs match previous working version exactly
- ✅ No code duplication introduced
- ✅ Code is more modular and maintainable
- ✅ Documentation is updated
- ✅ No regressions detected

---

## 🔄 When Introducing New Features

### Before Adding:
1. **Check existing code**: Does similar functionality exist?
2. **Check duplication**: Will this create duplication?
3. **Check breaking changes**: Will this break existing functionality?

### During Development:
1. **Test incrementally**: After each small change
2. **Test all modes**: Don't assume it works
3. **Compare outputs**: Ensure no regressions

### After Adding:
1. **Test all modes**: Verify nothing broke
2. **Update documentation**: Document new feature
3. **Check for duplication**: Ensure no new duplication created

---

## 📚 Reference Documents

- **Refactoring Plan**: `REFACTORING_PLAN.md` - Detailed implementation plan
- **Working Code**: `--training --parallel` mode in `metrics.py` - Baseline reference
- **Architecture**: This document - Module structure and responsibilities

---

## 🚨 Emergency Procedures

### If Something Breaks:
1. **STOP** - Don't make more changes
2. **Revert** - Go back to last working version
3. **Analyze** - Understand what went wrong
4. **Fix incrementally** - Small changes, test after each
5. **Verify** - Test all modes before proceeding

### If Outputs Don't Match:
1. **STOP** - Don't proceed with more changes
2. **Compare** - Detailed comparison of outputs
3. **Debug** - Find the root cause
4. **Fix** - Correct the issue
5. **Verify** - Test all modes again

---

## 💡 Key Reminders

1. **Single Source of Truth**: Never duplicate code
2. **Start with Working Code**: Base on `--training --parallel`
3. **Test Everything**: All modes, every time
4. **Incremental Changes**: One thing at a time
5. **Never Break**: If it worked, it must still work
6. **Feature Engineering**: In `core/`, not `algorithms/`
7. **Algorithms**: In `algorithms/`, used for training/backtesting/forecasting
8. **Data Validation**: Always validate after feature engineering
9. **Compare Outputs**: Results must match exactly
10. **Document Changes**: Update docstrings and comments

---

**Remember**: The goal is to eliminate duplication while maintaining 100% backward compatibility. If in doubt, test. If it breaks, revert. If it works, verify it still works after changes.


# Assistant Code Change Checklist
## Personal Reminder System

**Before EVERY code change, I MUST:**

### 1. ✅ Check Module Structure
- [ ] **`core/`** - Data pipeline only:
  - `data_fetcher.py` - Prometheus queries
  - `preprocessor.py` - Data cleaning/normalization
  - `feature_engineering.py` - Feature creation (temporal, lag, regressors)
  - `data_validator.py` - Quality checks after feature engineering
  - **NOT algorithms, NOT training logic, NOT utilities**

- [ ] **`algorithms/`** - Core ML algorithm logic ONLY:
  - `prophet.py` - Prophet algorithm (create, fit, predict)
  - `arima.py` - ARIMA algorithm (create, fit, predict)
  - `lstm.py` - LSTM algorithm (create, fit, predict)
  - `lightgbm.py` - LightGBM algorithm (create, fit, predict)
  - **NOT feature engineering, NOT orchestration, NOT training logic**

- [ ] **`training/`** - Training orchestration:
  - `trainer.py` - Calls algorithms with flags
  - `predictor.py` - Prediction orchestration
  - `backtest.py` - Backtest orchestration
  - `forecast_updater.py` - Forecast update orchestration
  - **NOT algorithm implementations, NOT feature engineering**

### 2. ✅ Function Placement Rules
- [ ] **Feature engineering functions** → `core/feature_engineering.py`
  - Temporal features (hour, is_weekend, day_of_week, month, day_of_month)
  - Lag features (lag_1, lag_3, lag_day, rolling_mean_3)
  - Regressor preparation
  - **NOT algorithm-specific utilities** (those go in `algorithms/`)
  
- [ ] **Data preparation functions** → `core/preprocessor.py`
  - Aggregation
  - Merging dataframes
  - Target determination
  - Train/test split
  
- [ ] **Algorithm core logic** → `algorithms/*.py`
  - Model creation
  - Model fitting
  - Model prediction
  - **NOT orchestration, NOT feature engineering**
  
- [ ] **Training orchestration** → `training/trainer.py`
  - Calls preprocessor
  - Calls algorithms with flags
  - Combines results
  - **NOT algorithm implementations**

### 3. ✅ Before Adding Any Function
- [ ] **Ask**: "Where does this function belong?"
- [ ] **Check**: Does similar function exist?
- [ ] **Verify**: Is it in the right module per structure?
- [ ] **Confirm**: Does it follow single source of truth?

### 4. ✅ Common Mistakes to Avoid
- [ ] ❌ **NEVER** put feature engineering in `training/`
- [ ] ❌ **NEVER** put feature engineering in `algorithms/`
- [ ] ❌ **NEVER** put algorithm implementations in `training/`
- [ ] ❌ **NEVER** put utility functions in wrong modules
- [ ] ❌ **NEVER** duplicate code - check if it exists first

### 5. ✅ Before Every Change
- [ ] Read `DEVELOPMENT_GUIDELINES.md`
- [ ] Check module structure
- [ ] Verify function purpose
- [ ] Ask user permission (as requested)
- [ ] Specify which module file will be updated

### 6. ✅ After Every Change
- [ ] Verify no linter errors
- [ ] Check imports are correct
- [ ] Verify function is in correct module
- [ ] Update documentation if needed

---

## Quick Reference: Where Functions Belong

| Function Type | Module | Example |
|--------------|--------|---------|
| Temporal features | `core/feature_engineering.py` | `add_temporal_features()` |
| Lag features | `core/feature_engineering.py` | `add_lag_features()` |
| Data aggregation | `core/preprocessor.py` | `prepare_training_data()` |
| Data validation | `core/data_validator.py` | `validate_training_data()` |
| Prophet algorithm | `algorithms/prophet.py` | `create_prophet_model()`, `fit_prophet()`, `predict_prophet()` |
| Prophet utilities | `algorithms/prophet.py` | `has_sufficient_data_for_monthly_seasonality()` |
| ARIMA algorithm | `algorithms/arima.py` | `create_arima_model()`, `fit_arima()`, `forecast_arima()` |
| Training orchestration | `training/trainer.py` | `train_ensemble()` |
| Prediction orchestration | `training/predictor.py` | (to be created) |

---

**Remember**: When in doubt, check the structure first. Feature engineering = `core/`. Algorithm logic = `algorithms/`. Orchestration = `training/`.


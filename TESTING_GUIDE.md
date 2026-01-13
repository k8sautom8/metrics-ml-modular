# Testing Guide for Modular Components

## Quick Test

Run the test script from the `modular-metrics-ai` directory (base directory):

```bash
cd /Users/sybadm/ai/bpp/metrics-ai/modular-metrics-ai
python3 test_modular_components.py
```

**Note**: The code is designed to run from `modular-metrics-ai` as the base directory. Once complete, this directory will be renamed to `metrics-ai`.

## What the Test Does

The test script verifies:

1. **Preprocessor Module** - Data preparation (aggregation, merging, train/test split)
2. **Data Validator Module** - Data quality checks after feature engineering
3. **Trainer Module** - Training orchestration (Prophet, ARIMA, LSTM, LightGBM)
4. **Backtest Module** - Backtest orchestration and metrics calculation
5. **Predictor Module** - Prediction orchestration
6. **Ensemble Wrapper** - Full integration (drop-in replacement for `build_ensemble_forecast_model()`)

## Expected Output

If all tests pass, you should see:
```
================================================================================
MODULAR COMPONENTS TEST SUITE
================================================================================
Testing new modular implementation...

[Test 1: Preprocessor Module]
✓ Preprocessor test passed
  - pdf shape: (500, X)
  - train points: 400
  - test points: 100
  ...

[Test 2-6: Similar output for each module]

================================================================================
TEST SUMMARY
================================================================================
  Preprocessor          ✓ PASSED
  Data Validator        ✓ PASSED
  Trainer               ✓ PASSED
  Backtest              ✓ PASSED
  Predictor             ✓ PASSED
  Ensemble Wrapper      ✓ PASSED

Total: 6/6 tests passed

🎉 All tests passed! Modular components are working correctly.
```

## Integration Testing

After the unit tests pass, you can test integration with the actual `metrics.py`:

### Option 1: Replace function in metrics.py (temporary)

Add at the top of `metrics.py`:
```python
# Temporary: Use modular implementation
from modular_metrics_ai.training.ensemble_wrapper import build_ensemble_forecast_model
```

Then test with:
```bash
python3 metrics.py --training --parallel
```

### Option 2: Side-by-side comparison

Create a test script that calls both implementations and compares outputs.

## Troubleshooting

### Import Errors

If you get import errors:
1. Make sure you're in the `modular-metrics-ai` directory (base directory)
2. Make sure you're using the same Python environment as `metrics.py`
3. Check that all `__init__.py` files exist in the modular structure
4. Verify imports use absolute paths from base directory (e.g., `from core.preprocessor import ...`)

### Missing Dependencies

If you get `ModuleNotFoundError`:
- Ensure pandas, numpy, prophet, statsmodels, etc. are installed
- Use the same environment as `metrics.py`

### Test Failures

If a test fails:
1. Check the error message and traceback
2. Verify the module being tested
3. Compare with the working code in `metrics.py`
4. Check that all required functions are implemented

## Next Steps After Testing

Once all tests pass:

1. **Integrate into metrics.py**: Replace `build_ensemble_forecast_model()` with the modular version
2. **Test all modes**: Verify `--training`, `--forecast`, `--show-backtest` work
3. **Test parallel/sequential**: Verify both execution modes work
4. **Compare outputs**: Ensure results match the original implementation


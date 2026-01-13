#!/usr/bin/env python3
"""
Test Script for Modular Components

Tests the new modular implementation against the working code.
Run this to verify all components work correctly before integration.

Usage:
    # From the modular-metrics-ai directory (base directory):
    cd /Users/sybadm/ai/bpp/metrics-ai/modular-metrics-ai
    python3 test_modular_components.py
    
    # Make sure you're in the same Python environment as metrics.py
    # (e.g., if metrics.py uses a virtual environment, activate it first)
"""

import sys
import os

# Set base directory to modular-metrics-ai (where this script is located)
_base_dir = os.path.dirname(os.path.abspath(__file__))
if _base_dir not in sys.path:
    sys.path.insert(0, _base_dir)

try:
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
except ImportError as e:
    print(f"Error: Missing required dependencies: {e}")
    print("Please ensure you're running in the same environment as metrics.py")
    print("Install dependencies with: pip install pandas numpy")
    sys.exit(1)

# Import modular components (absolute imports from base directory)
try:
    from core.preprocessor import prepare_training_data
    from core.data_validator import validate_training_data
    from training.trainer import train_ensemble
    from training.backtest import backtest_ensemble
    from training.predictor import predict_ensemble
    from training.ensemble_wrapper import build_ensemble_forecast_model
except ImportError as e:
    print(f"Error importing modular components: {e}")
    print(f"Base directory: {_base_dir}")
    print(f"Python path: {sys.path[:3]}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Import original function for comparison (if available)
try:
    from metrics import build_ensemble_forecast_model as original_build_ensemble
    ORIGINAL_AVAILABLE = True
except ImportError:
    ORIGINAL_AVAILABLE = False
    print("Note: Original build_ensemble_forecast_model not available for comparison")


def create_test_data(n_points=1000, step_minutes=5):
    """
    Create synthetic test data similar to real metrics data.
    
    Args:
        n_points: Number of data points
        step_minutes: Time step in minutes
    
    Returns:
        df_cpu: DataFrame with CPU metrics
        df_mem: DataFrame with Memory metrics
    """
    # Create timestamps
    end_time = datetime.now()
    timestamps = [end_time - timedelta(minutes=i*step_minutes) for i in range(n_points-1, -1, -1)]
    
    # Create synthetic CPU data (with daily/weekly patterns)
    base_cpu = 50.0
    daily_pattern = 20 * np.sin(2 * np.pi * np.arange(n_points) / (24 * 60 / step_minutes))
    weekly_pattern = 10 * np.sin(2 * np.pi * np.arange(n_points) / (7 * 24 * 60 / step_minutes))
    noise = np.random.normal(0, 5, n_points)
    cpu_values = base_cpu + daily_pattern + weekly_pattern + noise
    cpu_values = np.clip(cpu_values, 0, 100)
    
    # Create synthetic Memory data (correlated with CPU)
    mem_values = cpu_values * 0.8 + np.random.normal(0, 3, n_points)
    mem_values = np.clip(mem_values, 0, 100)
    
    # Create dataframes
    df_cpu = pd.DataFrame({
        'timestamp': timestamps,
        'value': cpu_values,
        'instance': ['test_host'] * n_points
    })
    
    df_mem = pd.DataFrame({
        'timestamp': timestamps,
        'value': mem_values,
        'instance': ['test_host'] * n_points
    })
    
    return df_cpu, df_mem


def test_preprocessor():
    """Test core/preprocessor.py"""
    print("\n" + "="*80)
    print("TEST 1: Preprocessor Module")
    print("="*80)
    
    try:
        df_cpu, df_mem = create_test_data(n_points=500)
        
        pdf, train, test_ts, available_features, target, instances_included, split_info = prepare_training_data(
            df_cpu=df_cpu,
            df_mem=df_mem,
            train_fraction=0.8
        )
        
        # Verify outputs
        assert 'ds' in pdf.columns, "pdf should have 'ds' column"
        assert 'y' in pdf.columns, "pdf should have 'y' column"
        assert len(train) > 0, "train should not be empty"
        assert len(test_ts) > 0, "test_ts should not be empty"
        assert target in ['mem', 'target'], f"target should be 'mem' or 'target', got {target}"
        
        print(f"✓ Preprocessor test passed")
        print(f"  - pdf shape: {pdf.shape}")
        print(f"  - train points: {len(train)}")
        print(f"  - test points: {len(test_ts)}")
        print(f"  - target: {target}")
        print(f"  - available_features: {available_features}")
        return True
        
    except Exception as e:
        print(f"✗ Preprocessor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_validator():
    """Test core/data_validator.py"""
    print("\n" + "="*80)
    print("TEST 2: Data Validator Module")
    print("="*80)
    
    try:
        df_cpu, df_mem = create_test_data(n_points=500)
        
        pdf, train, test_ts, available_features, target, instances_included, split_info = prepare_training_data(
            df_cpu=df_cpu,
            df_mem=df_mem,
            train_fraction=0.8
        )
        
        validation = validate_training_data(
            pdf,
            target_col='y',
            timestamp_col='ds',
            min_data_points=100
        )
        
        # Verify validation results
        assert 'is_valid' in validation, "validation should have 'is_valid'"
        assert 'warnings' in validation, "validation should have 'warnings'"
        assert 'errors' in validation, "validation should have 'errors'"
        assert 'stats' in validation, "validation should have 'stats'"
        
        print(f"✓ Data validator test passed")
        print(f"  - is_valid: {validation['is_valid']}")
        print(f"  - warnings: {len(validation['warnings'])}")
        print(f"  - errors: {len(validation['errors'])}")
        return True
        
    except Exception as e:
        print(f"✗ Data validator test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_trainer():
    """Test training/trainer.py"""
    print("\n" + "="*80)
    print("TEST 3: Trainer Module")
    print("="*80)
    
    try:
        df_cpu, df_mem = create_test_data(n_points=500)
        
        results = train_ensemble(
            df_cpu=df_cpu,
            df_mem=df_mem,
            horizon_min=1440,
            train_fraction=0.8,
            enable_prophet=True,
            enable_arima=True,
            enable_lstm=False,  # Skip LSTM for faster testing
            enable_lightgbm=True
        )
        
        # Verify results structure
        assert 'prophet' in results or 'prophet_active' in results, "results should have prophet info"
        assert 'arima' in results or 'arima_active' in results, "results should have arima info"
        assert 'predictions' in results, "results should have predictions"
        assert 'pdf' in results, "results should have pdf"
        assert 'train' in results, "results should have train"
        
        print(f"✓ Trainer test passed")
        print(f"  - Prophet active: {results.get('prophet_active', False)}")
        print(f"  - ARIMA active: {results.get('arima_active', False)}")
        print(f"  - LightGBM active: {results.get('lightgbm_active', False)}")
        print(f"  - Predictions: {list(results.get('predictions', {}).keys())}")
        return True
        
    except Exception as e:
        print(f"✗ Trainer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backtest():
    """Test training/backtest.py"""
    print("\n" + "="*80)
    print("TEST 4: Backtest Module")
    print("="*80)
    
    try:
        df_cpu, df_mem = create_test_data(n_points=500)
        
        # First prepare data
        pdf, train, test_ts, available_features, target, instances_included, split_info = prepare_training_data(
            df_cpu=df_cpu,
            df_mem=df_mem,
            train_fraction=0.8
        )
        
        # Train models first
        training_results = train_ensemble(
            df_cpu=df_cpu,
            df_mem=df_mem,
            horizon_min=1440,
            train_fraction=0.8,
            enable_prophet=True,
            enable_arima=True,
            enable_lstm=False,
            enable_lightgbm=True
        )
        
        # Then backtest
        backtest_results = backtest_ensemble(
            train=train,
            test_ts=test_ts,
            pdf=pdf,
            available_features=available_features,
            lstm_seq_len=60,
            enable_prophet=True,
            enable_arima=True,
            enable_lstm=False,
            enable_lightgbm=True
        )
        
        # Verify backtest results
        assert 'mae_ensemble' in backtest_results, "backtest should have mae_ensemble"
        assert 'mape_ensemble' in backtest_results, "backtest should have mape_ensemble"
        assert 'confidence_ensemble' in backtest_results, "backtest should have confidence_ensemble"
        
        print(f"✓ Backtest test passed")
        print(f"  - Ensemble MAE: {backtest_results.get('mae_ensemble', 'N/A')}")
        print(f"  - Ensemble MAPE: {backtest_results.get('mape_ensemble', 'N/A')}")
        print(f"  - Ensemble Confidence: {backtest_results.get('confidence_ensemble', 'N/A')}")
        return True
        
    except Exception as e:
        print(f"✗ Backtest test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_predictor():
    """Test training/predictor.py"""
    print("\n" + "="*80)
    print("TEST 5: Predictor Module")
    print("="*80)
    
    try:
        df_cpu, df_mem = create_test_data(n_points=500)
        
        # Train models first
        training_results = train_ensemble(
            df_cpu=df_cpu,
            df_mem=df_mem,
            horizon_min=1440,
            train_fraction=0.8,
            enable_prophet=True,
            enable_arima=True,
            enable_lstm=False,
            enable_lightgbm=True
        )
        
        # Prepare data for prediction
        pdf = training_results['pdf']
        
        models_dict = {
            'prophet': training_results.get('prophet'),
            'arima': training_results.get('arima'),
            'lstm': training_results.get('lstm'),
            'lightgbm': training_results.get('lightgbm')
        }
        
        # Generate predictions
        predictions = predict_ensemble(
            models=models_dict,
            pdf=pdf,
            horizon_min=1440,
            available_features=training_results.get('available_features', []),
            prophet_params=training_results.get('prophet_params'),
            lstm_seq_len=60,
            enable_prophet=True,
            enable_arima=True,
            enable_lstm=False,
            enable_lightgbm=True
        )
        
        # Verify predictions
        assert 'ensemble' in predictions, "predictions should have ensemble"
        assert len(predictions['ensemble']) > 0, "ensemble predictions should not be empty"
        
        print(f"✓ Predictor test passed")
        print(f"  - Ensemble predictions: {len(predictions['ensemble'])} points")
        print(f"  - Prophet predictions: {'Yes' if predictions.get('prophet') is not None else 'No'}")
        print(f"  - ARIMA predictions: {'Yes' if predictions.get('arima') is not None else 'No'}")
        return True
        
    except Exception as e:
        print(f"✗ Predictor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ensemble_wrapper():
    """Test training/ensemble_wrapper.py (full integration)"""
    print("\n" + "="*80)
    print("TEST 6: Ensemble Wrapper (Full Integration)")
    print("="*80)
    
    try:
        df_cpu, df_mem = create_test_data(n_points=500)
        
        # Test the wrapper function
        result = build_ensemble_forecast_model(
            df_cpu=df_cpu,
            df_mem=df_mem,
            horizon_min=1440,
            model_path='test_model.pkl',
            context={'node': 'test_host', 'signal': 'CPU'},
            save_forecast_plot=False,
            save_backtest_plot=False,
            print_backtest_metrics=True,
            save_model=False,
            enable_plots=False
        )
        
        # Verify return format (should match original)
        assert result is not None, "result should not be None"
        assert isinstance(result, tuple), "result should be a tuple"
        assert len(result) == 3, "result should have 3 elements"
        
        prophet_model, forecast_df, metrics = result
        
        # Verify forecast dataframe
        assert isinstance(forecast_df, pd.DataFrame), "forecast_df should be DataFrame"
        assert 'ds' in forecast_df.columns, "forecast_df should have 'ds' column"
        assert 'yhat' in forecast_df.columns, "forecast_df should have 'yhat' column"
        
        # Verify metrics
        assert isinstance(metrics, dict), "metrics should be dict"
        assert 'mae_ensemble' in metrics, "metrics should have mae_ensemble"
        
        print(f"✓ Ensemble wrapper test passed")
        print(f"  - Forecast points: {len(forecast_df)}")
        print(f"  - Ensemble MAE: {metrics.get('mae_ensemble', 'N/A')}")
        print(f"  - Ensemble MAPE: {metrics.get('mape_ensemble', 'N/A')}")
        
        # Cleanup
        if os.path.exists('test_model.pkl'):
            os.remove('test_model.pkl')
        
        return True
        
    except Exception as e:
        print(f"✗ Ensemble wrapper test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*80)
    print("MODULAR COMPONENTS TEST SUITE")
    print("="*80)
    print("Testing new modular implementation...")
    
    results = []
    
    # Run individual tests
    results.append(("Preprocessor", test_preprocessor()))
    results.append(("Data Validator", test_data_validator()))
    results.append(("Trainer", test_trainer()))
    results.append(("Backtest", test_backtest()))
    results.append(("Predictor", test_predictor()))
    results.append(("Ensemble Wrapper", test_ensemble_wrapper()))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"  {name:20s} {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Modular components are working correctly.")
        return True
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review the errors above.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)


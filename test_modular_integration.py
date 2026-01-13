#!/usr/bin/env python3
"""
Integration Test Script for Modular Components

Tests that modular processors work correctly in all execution modes:
- --training --parallel
- --training (sequential)
- --forecast --parallel
- --forecast (sequential)
- --show-backtest

This script verifies that the modular refactoring maintains functionality.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

# Add base directory to path
_base_dir = Path(__file__).parent
if str(_base_dir) not in sys.path:
    sys.path.insert(0, str(_base_dir))

# Test configuration
TEST_MODES = [
    ("training", "parallel", ["--training", "--parallel", "2"]),
    ("training", "sequential", ["--training"]),
    ("forecast", "parallel", ["--forecast", "--parallel", "2"]),
    ("forecast", "sequential", ["--forecast"]),
    ("backtest", "sequential", ["--training", "--show-backtest"]),
]

def run_test(mode_name, execution_type, flags, timeout=300):
    """
    Run metrics.py with specified flags and check for errors.
    
    Args:
        mode_name: Name of the mode (training, forecast, backtest)
        execution_type: Execution type (parallel, sequential)
        flags: List of command-line flags
        timeout: Timeout in seconds
    
    Returns:
        tuple: (success: bool, output: str, error: str)
    """
    print(f"\n{'='*80}")
    print(f"Testing: {mode_name.upper()} mode ({execution_type})")
    print(f"Flags: {' '.join(flags)}")
    print(f"{'='*80}")
    
    # Build command
    metrics_script = _base_dir / "metrics.py"
    if not metrics_script.exists():
        return False, "", f"metrics.py not found at {metrics_script}"
    
    cmd = [sys.executable, str(metrics_script)] + flags
    
    # Set environment variables for the test
    env = os.environ.copy()
    # Use VM_URL from environment if available, otherwise use a default test URL
    if 'VM_URL' not in env:
        # Default to a common VictoriaMetrics URL if not set
        # Users should set VM_URL environment variable for their specific setup
        env['VM_URL'] = 'http://vm.london.local/api/v1/query_range'
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(_base_dir),
            env=env
        )
        
        success = result.returncode == 0
        
        if success:
            print(f"✅ PASSED: {mode_name} ({execution_type})")
        else:
            print(f"❌ FAILED: {mode_name} ({execution_type})")
            print(f"Return code: {result.returncode}")
            if result.stderr:
                print(f"Error output:\n{result.stderr[:500]}")
        
        return success, result.stdout, result.stderr
    
    except subprocess.TimeoutExpired:
        print(f"⏱️  TIMEOUT: {mode_name} ({execution_type}) - exceeded {timeout}s")
        return False, "", f"Timeout after {timeout} seconds"
    
    except Exception as e:
        print(f"❌ ERROR: {mode_name} ({execution_type}) - {e}")
        return False, "", str(e)

def check_modular_components():
    """Check that modular components can be imported."""
    print("\n" + "="*80)
    print("Checking Modular Component Imports")
    print("="*80)
    
    components = [
        ("models.disk_processor", "DiskProcessor"),
        ("models.io_network_processor", "IONetworkCrisisProcessor"),
        ("execution.orchestrator", "ExecutionOrchestrator"),
        ("execution.task_runner", "TaskRunner"),
        ("models.base_processor", "BaseProcessor"),
    ]
    
    all_ok = True
    for module_name, class_name in components:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"✅ {module_name}.{class_name}")
        except ImportError as e:
            print(f"❌ {module_name}.{class_name} - {e}")
            all_ok = False
        except AttributeError as e:
            print(f"❌ {module_name}.{class_name} - {e}")
            all_ok = False
    
    return all_ok

def main():
    parser = argparse.ArgumentParser(description="Test modular components integration")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick test (only training sequential mode)"
    )
    parser.add_argument(
        "--skip-imports",
        action="store_true",
        help="Skip import checks"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout per test in seconds (default: 300)"
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("MODULAR COMPONENTS INTEGRATION TEST")
    print("="*80)
    print(f"Base directory: {_base_dir}")
    print(f"Python: {sys.executable}")
    print(f"Python version: {sys.version}")
    
    # Check imports
    if not args.skip_imports:
        if not check_modular_components():
            print("\n❌ Import check failed. Please fix import errors before running tests.")
            return 1
    
    # Check for required environment variables
    if 'VM_URL' not in os.environ:
        print("\n⚠️  NOTE: VM_URL environment variable is not set in your environment.")
        print("   The tests will use default URL: http://vm.london.local/api/v1/query_range")
        print("   To override, set VM_URL before running tests:")
        print("   export VM_URL='http://your-vm-url:8428/api/v1/query_range'")
        print()
    
    # Determine which tests to run
    if args.quick:
        test_modes = [TEST_MODES[1]]  # Only training sequential
        print("\n⚠️  Running QUICK test (training sequential only)")
    else:
        test_modes = TEST_MODES
        print(f"\n📋 Running FULL test suite ({len(test_modes)} tests)")
        print("⚠️  Note: Tests require a running Prometheus/VictoriaMetrics instance.")
        print("    Set VM_URL environment variable if your instance is not at the default URL.")
    
    # Run tests
    results = []
    for mode_name, execution_type, flags in test_modes:
        success, output, error = run_test(mode_name, execution_type, flags, args.timeout)
        results.append({
            'mode': mode_name,
            'execution': execution_type,
            'success': success,
            'output': output,
            'error': error
        })
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for r in results if r['success'])
    total = len(results)
    
    for result in results:
        status = "✅ PASS" if result['success'] else "❌ FAIL"
        print(f"{status}: {result['mode']} ({result['execution']})")
        if not result['success'] and result['error']:
            print(f"   Error: {result['error'][:200]}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Modular components are working correctly.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())


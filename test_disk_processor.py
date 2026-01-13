#!/usr/bin/env python3
"""
Quick test for DiskProcessor - mocks data to test result collection
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set dummy VM_URL to avoid metrics.py import error
os.environ['VM_URL'] = 'http://localhost:8428/api/v1/query_range'

# Mock the disk processor
try:
    from models.disk_processor import DiskProcessor
    from execution.orchestrator import ExecutionOrchestrator
    print("✓ Imports successful")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

def create_mock_disk_data(entity="host01", mountpoint="/", days=30, start_pct=50.0, growth_rate=0.5):
    """Create mock disk usage data with linear growth"""
    now = datetime.now()
    timestamps = [now - timedelta(days=d) for d in range(days, 0, -1)]
    
    # Linear growth from start_pct to start_pct + (growth_rate * days)
    values = [min(99.0, start_pct + (growth_rate * (days - d))) / 100.0 for d in range(days)]
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'value': values,
        'instance': entity,
        'filesystem': mountpoint
    })
    return df

def test_disk_processor():
    """Test disk processor with mock data"""
    print("\n" + "="*60)
    print("TESTING DISK PROCESSOR")
    print("="*60)
    
    # Create mock manifest
    manifest = {}
    
    # Create processor
    processor = DiskProcessor(
        threshold_pct=90.0,
        horizon_days=7,
        manifest=manifest,
        forecast_mode=False,
        force_retrain=True,
        enable_plots=False,
        show_backtest=False
    )
    
    # Create mock dataframe with all data first
    all_data = []
    test_items = [
        ("host01", "/"),
        ("host02", "/var"),
        ("host03", "/"),
    ]
    
    for entity, mountpoint in test_items:
        df = create_mock_disk_data(entity, mountpoint, days=30, start_pct=60.0, growth_rate=0.3)
        all_data.append(df)
    
    df_disk = pd.concat(all_data, ignore_index=True)
    
    # Group by entity and mountpoint (simulating what predict_disk_full_days does)
    disk_groups = {}
    for (entity, mountpoint), group in df_disk.groupby(['instance', 'filesystem']):
        disk_groups[(entity, mountpoint)] = group
    
    # Create items with actual group dataframes
    items = [
        (entity, mountpoint, disk_groups.get((entity, mountpoint)), "filesystem")
        for entity, mountpoint in test_items
    ]
    
    print(f"\nTesting {len(items)} mock disks...")
    
    # Test individual processing
    results = []
    for item in items:
        entity, mountpoint, group, mount_col = item
        try:
            result = processor.process(item, mode='training')
            if result:
                print(f"  ✓ {entity}:{mountpoint} - result keys: {list(result.keys())}")
                if 'result' in result:
                    print(f"    Alert: {result['result'].get('alert', 'N/A')}, ETA: {result['result'].get('days_to_90pct', 'N/A')} days")
                results.append(result)
            else:
                print(f"  ✗ {entity}:{mountpoint} - returned None")
        except Exception as e:
            print(f"  ✗ {entity}:{mountpoint} - Error: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n✓ Processed {len(results)}/{len(items)} disks")
    
    # Test with orchestrator
    print("\n" + "-"*60)
    print("TESTING WITH EXECUTION ORCHESTRATOR")
    print("-"*60)
    
    orchestrator = ExecutionOrchestrator(max_workers=1, min_items_for_parallel=10)
    
    processed_results = orchestrator.process_items(
        items=items,
        processor_func=lambda item: processor.process(item, mode='training'),
        mode='sequential',
        manifest=manifest
    )
    
    print(f"\nOrchestrator returned {len(processed_results)} results")
    
    # Check results structure
    alerts = []
    for idx, result_wrapper in enumerate(processed_results):
        print(f"\nResult {idx+1}:")
        print(f"  success: {result_wrapper.get('success')}")
        print(f"  error: {result_wrapper.get('error')}")
        
        if result_wrapper.get('success'):
            proc_result = result_wrapper.get('result')
            if proc_result:
                print(f"  proc_result keys: {list(proc_result.keys())}")
                if 'result' in proc_result:
                    alerts.append(proc_result['result'])
                    print(f"  ✓ Alert collected: {proc_result['result'].get('instance')}:{proc_result['result'].get('mountpoint')}")
                else:
                    print(f"  ✗ Missing 'result' key in proc_result")
            else:
                print(f"  ✗ proc_result is None")
        else:
            print(f"  ✗ Processing failed: {result_wrapper.get('error')}")
    
    print(f"\n✓ Collected {len(alerts)} alerts")
    
    if alerts:
        print("\nSample alerts:")
        for alert in alerts[:3]:
            print(f"  {alert.get('instance')}:{alert.get('mountpoint')} - {alert.get('days_to_90pct')} days, {alert.get('alert')}")
    else:
        print("\n⚠️  No alerts collected - this is the bug!")
    
    return len(alerts) > 0

if __name__ == "__main__":
    success = test_disk_processor()
    sys.exit(0 if success else 1)


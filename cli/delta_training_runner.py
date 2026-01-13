"""
Delta Training Runner - Model Update Orchestration

Updates models that are stale based on update frequency configuration.
Separate from --forecast mode for optimal performance.

Extracted following single source of truth principle and forecast_runner.py pattern.
"""

import os
import sys
import traceback
import glob
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Optional, Set, Dict, Any
from joblib import Parallel, delayed

# Lazy imports to avoid circular dependencies
def _get_log_verbose():
    """Get log_verbose function if available."""
    try:
        import metrics
        return getattr(metrics, 'log_verbose', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

def log_verbose(msg, level=1):
    """Log verbose message using lazy import"""
    _get_log_verbose()(msg, level)


def _format_model_status_table(models_data: List[Dict[str, Any]], status_type: str = 'skipped') -> None:
    """
    Format model status information in a nice table.
    
    Args:
        models_data: List of dicts with keys: 'name', 'last_update', 'next_update', 'reason', 'status'
        status_type: 'skipped', 'updated', or 'needs_update'
    """
    if not models_data:
        return
    
    # Determine column widths
    max_name_len = max(len(m.get('name', '')) for m in models_data)
    max_name_len = max(max_name_len, 25)  # Minimum width
    
    # Table header with proper spacing
    print(f"\n  {'Model':<{max_name_len}}  {'Last Updated':<19}  {'Next Update':<19}  {'Status':<12}")
    print(f"  {'─' * max_name_len}  {'─' * 19}  {'─' * 19}  {'─' * 12}")
    
    # Table rows
    for model in models_data:
        name = model.get('name', '')
        last_update = model.get('last_update', 'Never')
        next_update = model.get('next_update', 'N/A')
        reason = model.get('reason', '')
        status = model.get('status', '')
        
        # Truncate long names
        if len(name) > max_name_len:
            name = name[:max_name_len-3] + '...'
        
        # Format timestamps (keep consistent length)
        if len(last_update) > 19:
            last_update = last_update[:17] + '..'
        if len(next_update) > 19:
            next_update = next_update[:17] + '..'
        
        # Status symbols
        status_symbol = ''
        if status == 'Skipped':
            status_symbol = '⊘'
        elif status == 'Updated':
            status_symbol = '✓'
        elif status == 'Needs Update':
            status_symbol = '⚠'
        elif status == 'Error':
            status_symbol = '✗'
        
        row = f"  {name:<{max_name_len}}  {last_update:<19}  {next_update:<19}  {status_symbol} {status:<10}"
        print(row)
        
        # Print reason on next line if provided (indented)
        if reason and len(reason) > 0:
            # Wrap long reasons
            max_reason_len = max_name_len + 19 + 19 + 12 + 4
            if len(reason) > max_reason_len:
                words = reason.split()
                lines = []
                current_line = []
                current_len = 0
                for word in words:
                    if current_len + len(word) + 1 > max_reason_len:
                        lines.append(' '.join(current_line))
                        current_line = [word]
                        current_len = len(word)
                    else:
                        current_line.append(word)
                        current_len += len(word) + 1
                if current_line:
                    lines.append(' '.join(current_line))
                for line in lines:
                    print(f"    └─ {line}")
            else:
                print(f"    └─ {reason}")
    
    print()  # Empty line after table


def run_delta_training(
    model_types: Optional[List[str]] = None,
    force_update: bool = False,
    config_path: Optional[str] = None,
    enable_plots: bool = False,
    enable_forecast_plots: bool = False,
    enable_backtest_plots: bool = False
):
    """
    Delta training mode: update models that are stale based on update frequency.
    
    This is separate from --forecast mode. Models are updated based on:
    - last_update timestamp in manifest
    - update_frequency_days from config file
    - Only updates if (now - last_update) >= update_frequency_days
    
    Args:
        model_types: List of model types to update (['cpu', 'memory', 'io', 'disk', 'ensemble'])
                    If None, updates all model types
        force_update: If True, update all models regardless of timestamp
        config_path: Path to model config YAML file (default: model_config.yaml)
        enable_plots: If True, enables plot generation
        enable_forecast_plots: If True, generates forecast plots
        enable_backtest_plots: If True, generates backtest plots
    """
    # Import metrics at function level to avoid circular dependency
    import metrics as m
    
    # Load model configuration
    from core.model_config import (
        load_model_config,
        get_update_frequency_days,
        get_global_setting,
        clear_config_cache
    )
    
    if config_path:
        # Override config path if provided
        os.environ['MODEL_CONFIG_PATH'] = config_path
        clear_config_cache()  # Clear cache to reload
    
    config = load_model_config(config_path)
    
    # Get model types to update
    if model_types is None:
        model_types = ['cpu', 'memory', 'io', 'disk', 'ensemble']
    
    model_types = [mt.lower() for mt in model_types]
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting Delta Training Mode\n")
    print("Execution mode: DELTA TRAINING (updating stale models)")
    print(f"Model types: {', '.join(model_types)}")
    if force_update:
        print("Force update: ENABLED (updating all models regardless of timestamp)")
    else:
        print("Force update: DISABLED (only updating stale models)")
    print()
    
    # Get update frequencies
    update_frequencies = {}
    for model_type in model_types:
        freq_days = get_update_frequency_days(model_type, config)
        update_frequencies[model_type] = freq_days
        print(f"  {model_type}: update frequency = {freq_days} days")
    print()
    
    # Track statistics
    stats = {
        'total_checked': 0,
        'total_updated': 0,
        'total_skipped': 0,
        'total_errors': 0,
        'by_model_type': {}
    }
    
    for model_type in model_types:
        stats['by_model_type'][model_type] = {
            'checked': 0,
            'updated': 0,
            'skipped': 0,
            'errors': 0
        }
    
    # Update each model type
    for model_type in model_types:
        print("=" * 80)
        print(f"UPDATING {model_type.upper()} MODELS")
        print("=" * 80)
        
        update_freq_days = update_frequencies[model_type]
        
        try:
            if model_type == 'disk':
                updated_count, skipped_count, error_count = _update_disk_models(
                    m, force_update, update_freq_days, enable_plots,
                    enable_forecast_plots, enable_backtest_plots
                )
            elif model_type in ['cpu', 'memory']:
                updated_count, skipped_count, error_count = _update_cpu_memory_models(
                    m, model_type, force_update, update_freq_days, enable_plots,
                    enable_forecast_plots, enable_backtest_plots
                )
            elif model_type == 'io':
                updated_count, skipped_count, error_count = _update_io_models(
                    m, force_update, update_freq_days, enable_plots,
                    enable_forecast_plots, enable_backtest_plots
                )
            elif model_type == 'ensemble':
                updated_count, skipped_count, error_count = _update_ensemble_models(
                    m, force_update, update_freq_days, enable_plots,
                    enable_forecast_plots, enable_backtest_plots
                )
            else:
                print(f"  ⚠ Unknown model type: {model_type}, skipping")
                updated_count, skipped_count, error_count = 0, 0, 0
            
            stats['by_model_type'][model_type]['updated'] = updated_count
            stats['by_model_type'][model_type]['skipped'] = skipped_count
            stats['by_model_type'][model_type]['errors'] = error_count
            stats['by_model_type'][model_type]['checked'] = updated_count + skipped_count + error_count
            
            stats['total_updated'] += updated_count
            stats['total_skipped'] += skipped_count
            stats['total_errors'] += error_count
            stats['total_checked'] += updated_count + skipped_count + error_count
            
            print(f"\n  ✓ {model_type}: {updated_count} updated, {skipped_count} skipped, {error_count} errors")
            
        except Exception as e:
            print(f"  ✗ Error updating {model_type} models: {e}")
            import traceback
            log_verbose(f"  Traceback: {traceback.format_exc()}", level=2)
            stats['by_model_type'][model_type]['errors'] += 1
            stats['total_errors'] += 1
    
    # Print summary in a nice table format
    print("\n" + "=" * 80)
    print("DELTA TRAINING SUMMARY")
    print("=" * 80)
    
    # Overall summary table
    print(f"\n  {'Metric':<30}  {'Count':<10}")
    print(f"  {'─' * 30}  {'─' * 10}")
    print(f"  {'Total models checked':<30}  {stats['total_checked']:<10}")
    print(f"  {'Total models updated':<30}  {stats['total_updated']:<10}")
    print(f"  {'Total models skipped (fresh)':<30}  {stats['total_skipped']:<10}")
    print(f"  {'Total errors':<30}  {stats['total_errors']:<10}")
    
    # Per-model-type breakdown table
    print(f"\n  {'Model Type':<15}  {'Updated':<10}  {'Skipped':<10}  {'Errors':<10}  {'Total':<10}")
    print(f"  {'─' * 15}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}")
    
    for model_type in model_types:
        mt_stats = stats['by_model_type'][model_type]
        if mt_stats['checked'] > 0:
            model_type_display = model_type.upper()
            print(f"  {model_type_display:<15}  {mt_stats['updated']:<10}  {mt_stats['skipped']:<10}  {mt_stats['errors']:<10}  {mt_stats['checked']:<10}")
    
    print("\n" + "=" * 80)
    print("Delta training mode complete")
    print("=" * 80)


def _update_disk_models(
    m, force_update: bool, update_freq_days: float,
    enable_plots: bool, enable_forecast_plots: bool, enable_backtest_plots: bool
) -> tuple:
    """
    Update disk models that are stale.
    
    Returns:
        (updated_count, skipped_count, error_count)
    """
    from core.model_config import get_global_setting, load_model_config
    from core.storage import load_disk_manifest, save_disk_manifest
    from models.disk_processor import DiskProcessor
    
    config = load_model_config()
    update_models_without_timestamp = get_global_setting('delta_training.update_models_without_timestamp', config)
    
    # Load manifest
    disk_manifest = load_disk_manifest(m.DISK_MODEL_MANIFEST_PATH)
    
    if not disk_manifest:
        print("  No disk models found in manifest")
        return 0, 0, 0
    
    # Fetch disk data
    print("  Fetching disk metrics...")
    q_disk = '''
    1 - (
      node_filesystem_avail_bytes{mountpoint=~"/$|/var$|/data$|/home$|/opt$"}
      /
      node_filesystem_size_bytes{mountpoint=~"/$|/var$|/data$|/home$|/opt$"}
    )
    '''
    
    from core.data_fetcher import fetch_victoriametrics_metrics
    from core.utils import canonical_identity
    
    FORECAST_LOOKBACK_HOURS = 14 * 24  # 14 days
    df_disk_raw = fetch_victoriametrics_metrics(
        query=q_disk,
        start=int((pd.Timestamp.now() - pd.Timedelta(hours=FORECAST_LOOKBACK_HOURS)).timestamp()),
        end=int(pd.Timestamp.now().timestamp()),
        step="1h"
    )
    
    if df_disk_raw.empty:
        print("  No disk metrics found")
        return 0, 0, 0
    
    df_disk = df_disk_raw.copy()
    df_disk['timestamp'] = pd.to_datetime(df_disk['ts'], unit='s')
    df_disk['value'] = pd.to_numeric(df_disk['value'], errors='coerce').fillna(0)
    if 'mountpoint' in df_disk.columns:
        df_disk = df_disk.rename(columns={'mountpoint': 'filesystem'})
    if 'instance' not in df_disk.columns:
        df_disk['instance'] = 'unknown'
    if 'entity' not in df_disk.columns:
        df_disk['entity'] = df_disk['instance'].map(lambda x: canonical_identity(str(x)))
    
    # Process each disk model
    updated_count = 0
    skipped_count = 0
    error_count = 0
    skipped_models = []
    updated_models = []
    
    # Group by entity and filesystem
    for (entity, filesystem), group_df in df_disk.groupby(['entity', 'filesystem']):
        key = f"{entity}|{filesystem}"
        
        if key not in disk_manifest:
            # New model, will be created on next forecast/training
            continue
        
        # Skip if group is empty
        if group_df.empty:
            log_verbose(f"  ⚠ Skipping {entity}|{filesystem}: empty data", level=2)
            continue
        
        model_entry = disk_manifest[key]
        
        # Get update info for display
        update_info = _get_model_update_info(model_entry, update_freq_days, update_models_without_timestamp)
        
        # Check if update needed
        if not force_update:
            if not update_info['should_update']:
                skipped_count += 1
                last_update_str = update_info['last_update'].strftime('%Y-%m-%d %H:%M:%S') if update_info['last_update'] is not None else 'Never'
                next_update_str = update_info['next_update'].strftime('%Y-%m-%d %H:%M:%S') if update_info['next_update'] is not None else 'N/A'
                skipped_models.append({
                    'name': f"{entity} | {filesystem}",
                    'last_update': last_update_str,
                    'next_update': next_update_str,
                    'reason': update_info['reason'],
                    'status': 'Skipped'
                })
                continue
        
        # Update model
        try:
            processor = DiskProcessor(
                manifest=disk_manifest,
                forecast_mode=True,  # Use minimal updates
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
            
            # Prepare item: (entity, mountpoint, group, mount_col)
            # group_df must be a DataFrame with timestamp, value, instance, filesystem columns
            item = (entity, filesystem, group_df, "filesystem")
            
            # Get update info before processing (for display)
            update_info = _get_model_update_info(model_entry, update_freq_days, update_models_without_timestamp)
            old_last_update = update_info['last_update']
            
            # Prepare data and validation for update
            data = processor._prepare_data(item)
            validation = processor._validate_data(data, mode='forecast')
            
            # Load cached model
            cached_model = processor._load_cached(item)
            
            if not cached_model:
                error_count += 1
                print(f"  ✗ No cached model found: {entity} | {filesystem}")
                continue
            
            # Update model directly (bypass process() which skips updates in forecast mode)
            # _update_forecast() returns updated model with timestamp already set via _update_timestamp()
            updated_model = processor._update_forecast(item, cached_model, data, validation)
            
            if updated_model:
                # Save updated model to manifest (includes updated timestamp from _update_timestamp())
                disk_manifest[key] = updated_model
                updated_count += 1
                
                # Extract timestamp for display
                new_last_update_str = updated_model.get('last_update')
                if new_last_update_str:
                    new_last_update = pd.to_datetime(new_last_update_str)
                else:
                    # Fallback if timestamp not set (shouldn't happen, but just in case)
                    new_last_update = pd.Timestamp.now()
                    updated_model['last_update'] = new_last_update.isoformat()
                    disk_manifest[key] = updated_model
                
                new_str = new_last_update.strftime('%Y-%m-%d %H:%M:%S')
                next_update_str = (new_last_update + pd.Timedelta(days=update_freq_days)).strftime('%Y-%m-%d %H:%M:%S')
                
                # Collect for table display
                updated_models.append({
                    'name': f"{entity} | {filesystem}",
                    'last_update': new_str,
                    'next_update': next_update_str,
                    'reason': 'Model updated successfully',
                    'status': 'Updated'
                })
            else:
                error_count += 1
                print(f"  ✗ Failed to update: {entity} | {filesystem}")
                
        except Exception as e:
            error_count += 1
            error_msg = str(e)
            # Print error (not just verbose) so user sees what's wrong
            print(f"  ✗ Error updating {entity} | {filesystem}: {error_msg}")
            log_verbose(f"    Traceback: {traceback.format_exc()}", level=3)
    
    # Save manifest if changed
    if updated_count > 0:
        save_disk_manifest(m.DISK_MODEL_MANIFEST_PATH, disk_manifest)
    
    # Print tables
    if skipped_models:
        _format_model_status_table(skipped_models, 'skipped')
    
    if updated_models:
        _format_model_status_table(updated_models, 'updated')
    
    return updated_count, skipped_count, error_count


def _update_cpu_memory_models(
    m, model_type: str, force_update: bool, update_freq_days: float,
    enable_plots: bool, enable_forecast_plots: bool, enable_backtest_plots: bool
) -> tuple:
    """
    Update CPU or Memory models that are stale.
    
    CPU/Memory models are handled via ensemble models (cluster/standalone).
    This function checks ensemble models and shows their status.
    
    Returns:
        (updated_count, skipped_count, error_count)
    """
    # CPU/Memory models use ensemble models, so check ensemble models
    print(f"  Note: {model_type} models are updated via ensemble models (cluster/standalone)")
    print(f"  Checking ensemble models for {model_type} status...")
    
    # Delegate to ensemble model checking
    return _update_ensemble_models(
        m, force_update, update_freq_days, enable_plots, enable_forecast_plots, enable_backtest_plots
    )


def _update_io_models(
    m, force_update: bool, update_freq_days: float,
    enable_plots: bool, enable_forecast_plots: bool, enable_backtest_plots: bool
) -> tuple:
    """
    Update I/O Network models that are stale.
    
    Returns:
        (updated_count, skipped_count, error_count)
    """
    from core.model_config import get_global_setting, load_model_config
    from core.storage import load_io_net_manifest, save_io_net_manifest
    
    config = load_model_config()
    update_models_without_timestamp = get_global_setting('delta_training.update_models_without_timestamp', config)
    
    # Load manifest
    io_net_manifest = load_io_net_manifest(m.IO_NET_MODEL_MANIFEST_PATH)
    
    if not io_net_manifest:
        print("  No I/O Network models found in manifest")
        return 0, 0, 0
    
    # Check each model in manifest and show status
    updated_count = 0
    skipped_count = 0
    error_count = 0
    models_data = []
    
    for key, model_entry in io_net_manifest.items():
        # Get update info
        update_info = _get_model_update_info(model_entry, update_freq_days, update_models_without_timestamp)
        
        last_update_str = update_info['last_update'].strftime('%Y-%m-%d %H:%M:%S') if update_info['last_update'] is not None else 'Never'
        # For models with no timestamp that need update, show "Pending" instead of future date
        if update_info['last_update'] is None and update_info['should_update']:
            next_update_str = 'Pending'
        else:
            next_update_str = update_info['next_update'].strftime('%Y-%m-%d %H:%M:%S') if update_info['next_update'] is not None else 'N/A'
        
        if not force_update and not update_info['should_update']:
            skipped_count += 1
            models_data.append({
                'name': key,
                'last_update': last_update_str,
                'next_update': next_update_str,
                'reason': update_info['reason'],
                'status': 'Skipped'
            })
        elif update_info['should_update']:
            # Model needs update, but full implementation pending
            skipped_count += 1
            models_data.append({
                'name': key,
                'last_update': last_update_str,
                'next_update': next_update_str,
                'reason': 'I/O Network model updates require full data fetching (implementation pending)',
                'status': 'Needs Update'
            })
    
    # Print table if we have models
    if models_data:
        _format_model_status_table(models_data, 'skipped')
    
    return updated_count, skipped_count, error_count


def _update_ensemble_models(
    m, force_update: bool, update_freq_days: float,
    enable_plots: bool, enable_forecast_plots: bool, enable_backtest_plots: bool
) -> tuple:
    """
    Update ensemble models (cluster/standalone) that are stale.
    
    Ensemble models are stored as individual .pkl files in model_files/.
    Checks file modification times to determine if update is needed.
    
    Returns:
        (updated_count, skipped_count, error_count)
    """
    import os
    from core.model_config import get_global_setting, load_model_config
    
    config = load_model_config()
    update_models_without_timestamp = get_global_setting('delta_training.update_models_without_timestamp', config)
    
    # Find all ensemble model files
    model_dir = m.MODEL_DIR
    ensemble_patterns = [
        '*_forecast.pkl',  # Unified correlated models
        'host_forecast.pkl',
        'standalone_forecast.pkl',
        'k8s_cluster_*_forecast.pkl'
    ]
    
    updated_count = 0
    skipped_count = 0
    error_count = 0
    
    # Get all .pkl files in model_files directory
    if not os.path.exists(model_dir):
        print(f"  Model directory not found: {model_dir}")
        return 0, 0, 0
    
    model_files = []
    for pattern in ensemble_patterns:
        model_files.extend(glob.glob(os.path.join(model_dir, pattern)))
    
    if not model_files:
        print("  No ensemble model files found")
        return 0, 0, 0
    
    # Check each model file
    models_data = []
    for model_file in model_files:
        model_name = os.path.basename(model_file)
        
        # Get file modification time
        try:
            file_mtime = os.path.getmtime(model_file)
            last_update_dt = pd.Timestamp.fromtimestamp(file_mtime)
            
            # Create a mock model_entry for _get_model_update_info
            model_entry = {
                'last_update': last_update_dt.isoformat(),
                'model_path': model_file
            }
            
            # Get update info
            update_info = _get_model_update_info(model_entry, update_freq_days, update_models_without_timestamp)
            
            last_update_str = update_info['last_update'].strftime('%Y-%m-%d %H:%M:%S') if update_info['last_update'] is not None else 'Never'
            next_update_str = update_info['next_update'].strftime('%Y-%m-%d %H:%M:%S') if update_info['next_update'] is not None else 'N/A'
            
            if not force_update and not update_info['should_update']:
                skipped_count += 1
                models_data.append({
                    'name': model_name,
                    'last_update': last_update_str,
                    'next_update': next_update_str,
                    'reason': update_info['reason'],
                    'status': 'Skipped'
                })
            elif update_info['should_update']:
                # Model needs update, but full implementation pending
                skipped_count += 1
                models_data.append({
                    'name': model_name,
                    'last_update': last_update_str,
                    'next_update': next_update_str,
                    'reason': 'Ensemble model updates require full data fetching (implementation pending)',
                    'status': 'Needs Update'
                })
                
        except Exception as e:
            error_count += 1
            models_data.append({
                'name': model_name,
                'last_update': 'Error',
                'next_update': 'N/A',
                'reason': f'Error checking file: {str(e)}',
                'status': 'Error'
            })
    
    # Print table if we have models
    if models_data:
        _format_model_status_table(models_data, 'skipped')
    
    return updated_count, skipped_count, error_count


def _should_update_model(
    model_entry: Dict[str, Any],
    update_freq_days: float,
    update_models_without_timestamp: bool = True
) -> bool:
    """
    Check if a model should be updated based on timestamp.
    
    Args:
        model_entry: Model entry from manifest
        update_freq_days: Update frequency in days
        update_models_without_timestamp: Whether to update models without timestamp
    
    Returns:
        True if model should be updated, False otherwise
    """
    if not model_entry:
        return True  # No model, need to create
    
    last_update = model_entry.get('last_update')
    
    if not last_update:
        # No timestamp - update if configured to do so
        return update_models_without_timestamp
    
    try:
        last_update_dt = pd.to_datetime(last_update)
        age_days = (pd.Timestamp.now() - last_update_dt).total_seconds() / 86400
        
        return age_days >= update_freq_days
    except Exception:
        # Invalid timestamp - treat as stale
        return True


def _get_model_update_info(
    model_entry: Dict[str, Any],
    update_freq_days: float,
    update_models_without_timestamp: bool = True
) -> Dict[str, Any]:
    """
    Get detailed information about model update status.
    
    Args:
        model_entry: Model entry from manifest
        update_freq_days: Update frequency in days
        update_models_without_timestamp: Whether to update models without timestamp
    
    Returns:
        Dict with keys:
            - should_update: bool
            - last_update: pd.Timestamp or None
            - next_update: pd.Timestamp or None
            - age_days: float or None
            - reason: str (why it should/shouldn't be updated)
    """
    now = pd.Timestamp.now()
    
    if not model_entry:
        return {
            'should_update': True,
            'last_update': None,
            'next_update': None,
            'age_days': None,
            'reason': 'No model entry found - will be created'
        }
    
    last_update = model_entry.get('last_update')
    
    if not last_update:
        if update_models_without_timestamp:
            return {
                'should_update': True,
                'last_update': None,
                'next_update': None,  # No next update date - should be updated now
                'age_days': None,
                'reason': 'No timestamp found - needs update (update_models_without_timestamp=True)'
            }
        else:
            return {
                'should_update': False,
                'last_update': None,
                'next_update': None,
                'age_days': None,
                'reason': 'No timestamp found - skipped (update_models_without_timestamp=False)'
            }
    
    try:
        last_update_dt = pd.to_datetime(last_update)
        age_days = (now - last_update_dt).total_seconds() / 86400
        next_update_dt = last_update_dt + pd.Timedelta(days=update_freq_days)
        
        should_update = age_days >= update_freq_days
        
        if should_update:
            reason = f'Model is stale (age: {age_days:.1f} days >= {update_freq_days:.1f} days)'
        else:
            days_until_update = (next_update_dt - now).total_seconds() / 86400
            reason = f'Model is fresh (age: {age_days:.1f} days < {update_freq_days:.1f} days, next update in {days_until_update:.1f} days)'
        
        return {
            'should_update': should_update,
            'last_update': last_update_dt,
            'next_update': next_update_dt,
            'age_days': age_days,
            'reason': reason
        }
    except Exception as e:
        # Invalid timestamp - treat as stale
        return {
            'should_update': True,
            'last_update': None,
            'next_update': now + pd.Timedelta(days=update_freq_days),
            'age_days': None,
            'reason': f'Invalid timestamp format - will be updated (error: {str(e)})'
        }


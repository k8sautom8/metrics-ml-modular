#!/usr/bin/env python3
"""
Dual-Layer + Classification AI for Kubernetes
- Host layer (full node)
- Pod layer (apps only)
- Classification model (per-node IsolationForest)
- Ensemble models: Prophet + ARIMA + LSTM + LightGBM
- CPU-only LSTM (no GPU needed)
- All config via environment variables
"""

import os
import sys
import argparse
import json
import time
import socket
import ipaddress
import logging
import re
import requests
import pandas as pd
import numpy as np

# Global suppression of plotly warnings from Prophet
# Prophet prints "Importing plotly failed" when plotly is not available
# We suppress this globally so it doesn't appear in worker processes
import io
_original_stdout = sys.stdout
_original_stderr = sys.stderr
# Check if we're in a worker process
_is_worker = os.getenv('JOBLIB_START_METHOD') is not None or (hasattr(os, 'getppid') and os.getppid() != 1 and os.getpid() != os.getppid())
_prophet_import_output = ""

# Suppress stdout/stderr during Prophet import to capture plotly warning
# Only print warning once in main process
try:
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    from prophet import Prophet
    # Capture any output (including plotly warnings)
    captured_stdout = sys.stdout.getvalue()
    captured_stderr = sys.stderr.getvalue()
    sys.stdout = _original_stdout
    sys.stderr = _original_stderr
    # Store captured output - will print in __main__ block if needed (main process only)
    _prophet_import_output = captured_stdout + captured_stderr
except ImportError:
    sys.stdout = _original_stdout
    sys.stderr = _original_stderr
    raise
except Exception:
    sys.stdout = _original_stdout
    sys.stderr = _original_stderr
    from prophet import Prophet

from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error

# --- Matplotlib (optional) ---
try:
    import matplotlib
    import os
    if 'DISPLAY' not in os.environ and os.name != 'nt':
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    try:
        plt.ion()
    except:
        pass
    import matplotlib.dates as mdates
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    print("Matplotlib not found. Plotting disabled. Install with: pip install matplotlib")
    MATPLOTLIB_AVAILABLE = False
    # Create dummy plt object to avoid NameError
    class DummyPlot:
        def __getattr__(self, name):
            def dummy(*args, **kwargs):
                pass
            return dummy
    plt = DummyPlot()
    mdates = None
except Exception as e:
    print(f"Warning: Matplotlib import failed: {e}. Plotting disabled.")
    MATPLOTLIB_AVAILABLE = False
    # Create dummy plt object to avoid NameError
    class DummyPlot:
        def __getattr__(self, name):
            def dummy(*args, **kwargs):
                pass
            return dummy
    plt = DummyPlot()
    mdates = None

from datetime import datetime, timedelta
import joblib
from joblib import Parallel, delayed
import warnings

# Suppress expected warnings from third-party libraries
warnings.simplefilter("ignore")

# Suppress plotly import warnings from Prophet (happens in parallel workers)
# Prophet tries to import plotly for interactive plots, but we don't need it
warnings.filterwarnings("ignore", message=".*plotly.*", category=ImportWarning)
warnings.filterwarnings("ignore", message="Importing plotly failed", category=UserWarning)

# Suppress cmdstanpy INFO messages (very verbose in parallel mode)
try:
    import logging
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
except:
    pass

# --- YAML support (optional) ---
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    print("PyYAML not found. SLI/SLO config disabled. Install with: pip install pyyaml")
    YAML_AVAILABLE = False

# --- LSTM (CPU-only) ---
# Check availability silently - warnings printed only in __main__ block
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False

# --- LightGBM (optional, enabled by default) ---
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except (ImportError, OSError) as e:
    # OSError can occur on macOS if libomp.dylib is missing
    # Install with: brew install libomp (then reinstall lightgbm: pip install --force-reinstall lightgbm)
    print("LightGBM not available. LightGBM disabled.")
    print("  Install with: pip install lightgbm")
    print("  On macOS, if you get libomp.dylib error, run: brew install libomp")
    LIGHTGBM_AVAILABLE = False

# Additional warning suppression
warnings.filterwarnings("ignore")

# --- Configuration Import ---
# Import all configuration from core/config.py (single source of truth)
from core.config import (
    get_env_value, get_model_dir, get_forecast_plots_dir, get_model_path,
    MODEL_DIR, FORECAST_PLOTS_DIR, VM_BASE_URL, VM_URL_DEFAULT,
    HORIZON_MIN, HORIZON_DEFAULT, LOOKBACK_HOURS, LOOKBACK_DEFAULT,
    CONTAMINATION, CONTAM_DEFAULT, STEP, STEP_DEFAULT,
    START_HOURS_AGO, START_DEFAULT, LSTM_SEQ_LEN, LSTM_SEQ_DEFAULT,
    LSTM_EPOCHS, LSTM_EPOCHS_DEFAULT, TRAIN_FRACTION, TRAIN_DEFAULT,
    LIGHTGBM_ENABLED_DEFAULT,
    ANOMALY_MODEL_PATH, ANOMALY_SCALER_PATH, HOST_MODEL_PATH, POD_MODEL_PATH,
    K8S_COMBINED_MODEL_PATH, STANDALONE_MODEL_PATH, LSTM_MODEL_PATH,
    DISK_MODEL_MANIFEST_PATH, IO_NET_MODEL_MANIFEST_PATH,
    AUTO_ALIAS_ENABLED, ALIAS_LOOKBACK_MINUTES, VERBOSE_LEVEL,
    DNS_DOMAIN_SUFFIXES, FORCE_TRAINING_RUN
)

# --- Modular Components Import ---
# Import modular build_ensemble_forecast_model (single source of truth)
from training.ensemble_wrapper import build_ensemble_forecast_model

# --- Visualization Import ---
try:
    from visualization.metrics_formatter import format_backtest_metrics
    VISUALIZATION_AVAILABLE = True
except ImportError as e:
    VISUALIZATION_AVAILABLE = False
    format_backtest_metrics = None

# --- Import unified backtest functions for I/O Network ---
try:
    from training.backtest import calculate_mape, calculate_model_confidence
    BACKTEST_FUNCTIONS_AVAILABLE = True
except ImportError:
    BACKTEST_FUNCTIONS_AVAILABLE = False
    calculate_mape = None
    calculate_model_confidence = None

# --- Import performance timing utilities ---
try:
    from core.performance import time_block, time_loop_iteration
    PERFORMANCE_TIMING_AVAILABLE = True
except ImportError:
    PERFORMANCE_TIMING_AVAILABLE = False
    # Create dummy context managers if not available
    class DummyTimeBlock:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    time_block = DummyTimeBlock
    time_loop_iteration = DummyTimeBlock

# --- Import data fetching functions ---
from core.data_fetcher import (
    fetch_victoriametrics_metrics,
    calculate_adaptive_step,
    fetch_and_preprocess_data,
    _extract_metric_name  # Helper function used by _fetch_io_network_data
)

# ----------------------------------------------------------------------
# 1. CONFIG – READ FROM ENV (with safe defaults)
# ----------------------------------------------------------------------
# All configuration is now imported from core/config.py
# LightGBM enabled flag (combine env var with availability check)
LIGHTGBM_ENABLED = bool(LIGHTGBM_ENABLED_DEFAULT) and LIGHTGBM_AVAILABLE  # Only enable if library is available

# ----------------------------------------------------------------------
# CPU Detection and Resource Limits (Kubernetes/Docker aware)
# ----------------------------------------------------------------------
def get_cpu_limit_from_cgroups():
    """
    Detect CPU limits from cgroups (Kubernetes/Docker).
    Returns the CPU limit in cores (float) or None if not found.
    
    Checks:
    - /sys/fs/cgroup/cpu.max (cgroups v2)
    - /sys/fs/cgroup/cpu/cpu.cfs_quota_us and cpu.cfs_period_us (v1)
    """
    cpu_limit = None
    
    # Try cgroups v2 first (newer systems)
    cpu_max_path = "/sys/fs/cgroup/cpu.max"
    if os.path.exists(cpu_max_path):
        try:
            with open(cpu_max_path, 'r') as f:
                content = f.read().strip()
                if content and content != "max":
                    # Format: "quota period" or "max"
                    parts = content.split()
                    if len(parts) == 2 and parts[0] != "max":
                        quota = int(parts[0])
                        period = int(parts[1])
                        if period > 0:
                            cpu_limit = quota / period
        except (ValueError, IOError, OSError):
            pass
    
    # Try cgroups v1 (older systems, Docker)
    if cpu_limit is None:
        quota_path = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
        period_path = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
        if os.path.exists(quota_path) and os.path.exists(period_path):
            try:
                with open(quota_path, 'r') as f:
                    quota = int(f.read().strip())
                with open(period_path, 'r') as f:
                    period = int(f.read().strip())
                # -1 means unlimited
                if quota > 0 and period > 0:
                    cpu_limit = quota / period
            except (ValueError, IOError, OSError):
                pass
    
    return cpu_limit

def get_effective_cpu_count():
    """
    Get effective CPU count for parallel processing.
    
    Strategy:
    1. Check explicit override via MAX_WORKER_THREADS env var
    2. Check container limits (cgroups) - use 80% of limit
    3. Use 80% of physical CPU count (thumb rule)
    4. Minimum of 1 core
    
    Returns:
        int: Number of CPU cores to use for parallel processing
    """
    # Explicit override (highest priority)
    explicit_limit = os.getenv("MAX_WORKER_THREADS")
    if explicit_limit:
        try:
            count = int(explicit_limit)
            if count > 0:
                return max(1, count)
        except ValueError:
            pass
    
    # Get physical CPU count
    physical_cpus = os.cpu_count() or 1
    
    # Check container limits (Kubernetes/Docker)
    container_limit = get_cpu_limit_from_cgroups()
    
    # Determine available CPUs
    if container_limit is not None:
        # In container: use 80% of container limit
        available_cpus = container_limit
        source = "container limit"
    else:
        # On host: use 80% of physical CPUs
        available_cpus = physical_cpus
        source = "physical CPUs"
    
    # Apply 80% thumb rule (leave 20% headroom for OS and other processes)
    effective_cpus = int(available_cpus * 0.8)
    
    # Ensure minimum of 1 core
    effective_cpus = max(1, effective_cpus)
    
    # Log the decision
    if VERBOSE_LEVEL >= 1:
        container_info = f" (container limit: {container_limit:.2f})" if container_limit else ""
        print(f"CPU Detection: {effective_cpus} workers from {source} ({physical_cpus} physical CPUs{container_info})")
    
    return effective_cpus

# Get effective CPU count for parallel processing
# This can be overridden by --parallel CLI flag or MAX_WORKER_THREADS env var
MAX_WORKER_THREADS = get_effective_cpu_count()
# Track CLI override for display purposes
CLI_PARALLEL_OVERRIDE = None

# Print CPU detection details at startup
def print_cpu_info(cli_override=None):
    """Print CPU detection and parallelization configuration."""
    physical_cpus = os.cpu_count() or 1
    container_limit = get_cpu_limit_from_cgroups()
    explicit_limit = os.getenv("MAX_WORKER_THREADS")
    auto_detected = max(1, int(physical_cpus * 0.8))
    
    print("="*80)
    print("PARALLEL PROCESSING CONFIGURATION")
    print("="*80)
    print(f"  Physical CPUs detected: {physical_cpus}")
    if container_limit:
        print(f"  Container CPU limit: {container_limit:.2f} cores (cgroups)")
    else:
        print(f"  Container CPU limit: None (running on host)")
    # Check if CLI override was used (check CLI_PARALLEL_OVERRIDE first, then parameter, then infer)
    if CLI_PARALLEL_OVERRIDE is not None:
        print(f"  CLI override (--parallel): {CLI_PARALLEL_OVERRIDE}")
        print(f"  Effective workers: {MAX_WORKER_THREADS} (from --parallel flag)")
    elif cli_override is not None:
        print(f"  CLI override (--parallel): {cli_override}")
        print(f"  Effective workers: {MAX_WORKER_THREADS} (from --parallel flag)")
    elif explicit_limit:
        print(f"  Environment override (MAX_WORKER_THREADS): {explicit_limit}")
        print(f"  Effective workers: {MAX_WORKER_THREADS} (from environment variable)")
    else:
        print(f"  Auto-detection: Using 80% rule")
        print(f"  Effective workers: {MAX_WORKER_THREADS} (80% of available CPUs)")
    print(f"  Parallelization thresholds:")
    print(f"    ├─ Disk Models: >10 disks")
    print(f"    ├─ I/O Network Crisis: >10 nodes")
    print(f"    └─ I/O Network Ensemble: >10 nodes")
    print("="*80)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("metrics")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)
# Import centralized identity cache - ALL identity state managed here
from core.identity_cache import get_identity_cache
from core.utils import canonical_identity, canonical_node_label, build_disk_key, build_io_net_key
from core.model_config import get_anomaly_setting
from core.config import SHOW_ALL_ANOMALIES

# Get the global cache instance (defined ONCE in core/identity_cache.py)
_identity_cache = get_identity_cache()

# Expose cache access for backward compatibility (but prefer using _identity_cache directly)
INSTANCE_ALIAS_MAP = _identity_cache.instance_alias_map
DNS_CACHE = _identity_cache.dns_cache
CANON_SOURCE_MAP = _identity_cache.canon_source_map
SOURCE_REGISTRY = _identity_cache.source_registry
FORWARD_DNS_CACHE = _identity_cache.forward_dns_cache

def should_verbose(level=1):
    return FORCE_TRAINING_RUN or VERBOSE_LEVEL >= level

def log_verbose(msg, level=1):
    if should_verbose(level):
        print(msg)

def log_debug(msg, level=1):
    """Log DEBUG messages - only shows when -v flag is used, not in training mode"""
    if VERBOSE_LEVEL >= level:
        print(msg)

# load_disk_manifest and save_disk_manifest moved to core/storage.py

def sanitize_label(label: str | None) -> str:
    if not label:
        return "dataset"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    return safe or "dataset"

def dump_dataframe_to_csv(df: pd.DataFrame | None, dump_dir: str | None, label: str | None):
    if not dump_dir or df is None or df.empty:
        return
    try:
        os.makedirs(dump_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{sanitize_label(label)}_{timestamp}.csv"
        path = os.path.join(dump_dir, filename)
        df.to_csv(path, index=False)
        log_verbose(f"Training data exported → {path}")
    except Exception as exc:
        print(f"Warning: unable to dump training CSV ({label}): {exc}")

# load_io_net_manifest and save_io_net_manifest moved to core/storage.py

def has_sufficient_data_for_monthly_seasonality(data, min_days=30):
    """
    Check if data spans at least min_days (default 30) to enable monthly seasonality.
    
    Args:
        data: DataFrame with 'ds' column (Prophet format) or Series/DataFrame with datetime index
        min_days: Minimum number of days required (default 30)
    
    Returns:
        bool: True if data spans >= min_days, False otherwise
    """
    try:
        if data is None or len(data) == 0:
            return False
        
        # Handle DataFrame with 'ds' column (Prophet format)
        if isinstance(data, pd.DataFrame) and 'ds' in data.columns:
            if len(data) < 2:
                return False
            first_ts = pd.to_datetime(data['ds'].iloc[0])
            last_ts = pd.to_datetime(data['ds'].iloc[-1])
        # Handle Series or DataFrame with datetime index
        elif hasattr(data, 'index') and isinstance(data.index, pd.DatetimeIndex):
            if len(data) < 2:
                return False
            first_ts = data.index[0]
            last_ts = data.index[-1]
        else:
            return False
        
        time_span_days = (last_ts - first_ts).total_seconds() / 86400.0
        return time_span_days >= min_days
    except Exception:
        # If any error occurs, conservatively return False
        return False

def looks_like_hostname(s):
    """Check if a string looks like it could be a hostname or IP address."""
    if not s or len(s) > 253:  # Max hostname length
        return False
    # Check if it's an IP address (basic check)
    if '.' in s:
        parts = s.split('.')
        if len(parts) == 4:
            try:
                # Quick check if all parts are numbers (IPv4)
                all_numeric = all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)
                if all_numeric:
                    return True
            except:
                pass
    # Check if it contains only valid hostname characters (letters, digits, dots, hyphens)
    if re.match(r'^[a-zA-Z0-9.-]+$', s):
        # Must start and end with alphanumeric
        if s[0].isalnum() and s[-1].isalnum():
            return True
    return False

# parse_disk_retrain_targets and parse_io_net_retrain_targets moved to cli/arg_parser.py

# ====================== OUTPUT FORMATTING HELPERS ======================
def _get_plot_filename(plot_path):
    """Extract just the filename from a full plot path for cleaner output."""
    return os.path.basename(plot_path)

def format_section_header(title, width=80):
    """Format a section header with consistent styling."""
    return f"\n{'='*width}\n{title}\n{'='*width}"

def format_subsection_header(title, width=80):
    """Format a subsection header."""
    return f"\n{'-'*width}\n{title}\n{'-'*width}"

def format_parallel_info(count, workers, mode="parallel"):
    """Format parallel execution information."""
    if mode == "parallel":
        return f"[PARALLEL] Processing {count} item(s) with {workers} worker(s)"
    else:
        return f"[SEQUENTIAL] Processing {count} item(s)"

# Removed format_backtest_metrics_table - use format_backtest_metrics from visualization.metrics_formatter instead
# All backtest metrics printing should use: format_backtest_metrics(metrics, context={'node': node, 'signal': signal})
    if metrics.get('features_used'):
        features = metrics['features_used']
        if features:
            features_str = ', '.join(features)
            lines.append(f"  Features Used: {features_str}")
    
    return "\n".join(lines)

def format_cluster_result(cluster_id, status, nodes=None, error=None):
    """Format cluster processing result."""
    if status == "success":
        node_info = f" ({nodes} nodes)" if nodes else ""
        return f"  ✓ {cluster_id}{node_info}"
    elif status == "error":
        return f"  ✗ {cluster_id}: {error}"
    elif status == "warning":
        return f"  ⚠ {cluster_id}: {error}"
    else:
        return f"  • {cluster_id}"

def format_model_metrics(metrics, indent="    "):
    """Format model metrics in a clean, standardized way."""
    if not metrics:
        return ""
    
    lines = []
    for k, v in metrics.items():
        if k == 'split_info' and isinstance(v, dict):
            lines.append(f"{indent}Train/Test Split:")
            train_pct = round(v.get('train_fraction', 0.8) * 100)
            test_pct = 100 - train_pct
            lines.append(f"{indent}  Train: {train_pct}% ({v.get('train_points', 0):,} points)")
            lines.append(f"{indent}  Test:  {test_pct}% ({v.get('test_points', 0):,} points)")
            if v.get('train_start'):
                lines.append(f"{indent}  Period: {v['train_start']} → {v['train_end']}")
        elif isinstance(v, (int, float)):
            # Format numeric values consistently
            if abs(v) < 0.0001:
                lines.append(f"{indent}{k}: {v:.6e}")
            elif abs(v) < 1:
                lines.append(f"{indent}{k}: {v:.6f}")
            else:
                lines.append(f"{indent}{k}: {v:.4f}")
        else:
            lines.append(f"{indent}{k}: {v}")
    
    return "\n".join(lines)

def print_config_summary():
    print("\n" + "="*80)
    print("GLOBAL CONFIGURATION")
    print("="*80)
    def flag(default_used):
        return " (default)" if default_used else ""
    train_pct = round(TRAIN_FRACTION * 100)
    test_pct = max(0, 100 - train_pct)
    horizon_hours = HORIZON_MIN // 60
    horizon_mins = HORIZON_MIN % 60
    horizon_display = f"{horizon_hours}h {horizon_mins}m" if horizon_hours > 0 else f"{horizon_mins}m"
    print(f"  • VM_URL        : {VM_BASE_URL}{flag(VM_URL_DEFAULT)}")
    print(f"  • STEP          : {STEP}{flag(STEP_DEFAULT)}")
    print(f"  • START_HOURS   : {START_HOURS_AGO}{flag(START_DEFAULT)}")
    if START_HOURS_AGO > 8760:  # > 1 year
        print(f"  ⚠️  WARNING: Very large time range ({START_HOURS_AGO/24:.1f} days)")
        print(f"     This may cause slow processing and high memory usage")
    if START_HOURS_AGO > 720:  # > 30 days
        # Calculate adaptive step for large ranges
        time_range_sec = START_HOURS_AGO * 3600
        target_points = 15000  # Conservative target accounting for multiple series per query
        calculated_step_sec = max(int(STEP.rstrip('s')), int(time_range_sec / target_points))
        if calculated_step_sec <= 60:
            adaptive_step = "60s"
        elif calculated_step_sec <= 300:
            adaptive_step = "300s"
        elif calculated_step_sec <= 600:
            adaptive_step = "600s"
        elif calculated_step_sec <= 1800:
            adaptive_step = "1800s"
        else:
            adaptive_step = "3600s"
        print(f"  • Adaptive Step : {adaptive_step} (for {START_HOURS_AGO}h range)")
        print(f"    Note: Large time ranges use adaptive step sizing to avoid query limits")
    print(f"  • HORIZON_MIN   : {HORIZON_MIN} minutes ({horizon_display}){flag(HORIZON_DEFAULT)}")
    print(f"  • LOOKBACK_HRS  : {LOOKBACK_HOURS}{flag(LOOKBACK_DEFAULT)}")
    print(f"  • CONTAMINATION : {CONTAMINATION}{flag(CONTAM_DEFAULT)}")
    print(f"  • LSTM_SEQ_LEN  : {LSTM_SEQ_LEN}{flag(LSTM_SEQ_DEFAULT)}")
    print(f"  • LSTM_EPOCHS   : {LSTM_EPOCHS}{flag(LSTM_EPOCHS_DEFAULT)}")
    print(f"  • TRAIN SPLIT   : {train_pct}% train / {test_pct}% test{flag(TRAIN_DEFAULT)}")
    print(f"  • LSTM Available: {LSTM_AVAILABLE}")
    print(f"  • LightGBM      : {'Enabled' if LIGHTGBM_ENABLED else 'Disabled'}{' (library not available)' if not LIGHTGBM_AVAILABLE else ''}")
    model_dir_env = os.getenv("MODEL_FILES_DIR")
    if model_dir_env:
        print(f"  • MODEL_DIR     : {MODEL_DIR} (from MODEL_FILES_DIR env var)")
    else:
        print(f"  • MODEL_DIR     : {MODEL_DIR} (default)")
    plots_dir_env = os.getenv("FORECAST_PLOTS_DIR")
    if plots_dir_env:
        print(f"  • FORECAST_DIR  : {FORECAST_PLOTS_DIR} (from FORECAST_PLOTS_DIR env var)")
    else:
        print(f"  • FORECAST_DIR  : {FORECAST_PLOTS_DIR} (default)")

# canonical_identity() and canonical_node_label() moved to core/utils.py
# Imported at top of file: from core.utils import canonical_identity, canonical_node_label

def register_source_identity(alias, raw_value):
    """Register source identity using centralized cache."""
    if not alias or not raw_value:
        return
    candidate = str(raw_value).split(':')[0]
    _identity_cache.set_source_registry(alias, candidate)

def _alias_candidates_from_query(query, label_candidates, ip_labels=None):
    now = pd.Timestamp.now()
    start = int((now - pd.Timedelta(minutes=ALIAS_LOOKBACK_MINUTES)).timestamp())
    end = int(now.timestamp())
    df = fetch_victoriametrics_metrics(query, start, end, step="60s")
    aliases = {}
    if df.empty:
        return aliases
    available = [lab for lab in label_candidates if lab in df.columns]
    if not available:
        return aliases

    latest = df.sort_values('timestamp').drop_duplicates(subset=['instance'], keep='last')
    ip_labels = ip_labels or []
    for _, row in latest.iterrows():
        inst_raw = row.get('instance')
        inst = canonical_identity(inst_raw)
        if not inst or inst == "unknown":
            continue
        node_label = None
        for label in available:
            val = row.get(label)
            if isinstance(val, str) and val.strip():
                node_label = canonical_identity(val)
                break
        if not node_label or node_label == inst:
            continue
        aliases.setdefault(inst, node_label)
        aliases.setdefault(node_label, node_label)
        if isinstance(inst_raw, str):
            inst_host = inst_raw.split(':')[0]
            try:
                ipaddress.ip_address(inst_host)
                register_source_identity(node_label, inst_host)
            except ValueError:
                pass

        for ip_label in ip_labels:
            ip_val = row.get(ip_label)
            if not isinstance(ip_val, str):
                continue
            ip_candidate = ip_val.split(':')[0]
            try:
                ipaddress.ip_address(ip_candidate)
            except ValueError:
                continue
            register_source_identity(node_label, ip_candidate)
            aliases.setdefault(ip_candidate, node_label)
    return aliases

def refresh_dynamic_aliases():
    if not AUTO_ALIAS_ENABLED:
        return
    dynamic_aliases = {}
    alias_sources = [
        ("node_uname_info", ['nodename', 'hostname'], []),
        ("kube_node_info", ['node', 'label_kubernetes_io_hostname', 'kubernetes_io_hostname', 'instance'], ['internal_ip', 'external_ip', 'host_ip'])
    ]
    for query, labels, ip_labels in alias_sources:
        try:
            dynamic_aliases.update(_alias_candidates_from_query(query, labels, ip_labels))
        except Exception as exc:
            log_verbose(f"Alias query failed for {query}: {exc}", level=2)
    if not dynamic_aliases:
        log_verbose("Dynamic alias inference: no matches found.", level=2)
        return
    new_entries = 0
    cache = _identity_cache
    for key, value in dynamic_aliases.items():
        if not cache.has_instance_alias(key):
            cache.set_instance_alias(key, value)
            new_entries += 1
    if new_entries:
        log_verbose(f"Dynamic alias inference added {new_entries} entries.", level=1)

def augment_aliases_from_dns(df_host, df_pod):
    if not AUTO_ALIAS_ENABLED or df_host.empty or df_pod.empty:
        return
    if 'instance' not in df_host.columns or 'entity' not in df_pod.columns:
        return

    pod_entities = set(df_pod['entity'].dropna().map(lambda x: str(x).lower()))
    new_entries = 0
    
    # Build a mapping of hostname -> FQDN short name for pod entities
    pod_hostname_to_fqdn = {}
    for pod_entity in pod_entities:
        # Try forward DNS lookup for hostnames
        try:
            # Check if it's already an IP
            ipaddress.ip_address(pod_entity)
            continue  # Skip IPs, handle them via reverse DNS below
        except ValueError:
            pass  # It's a hostname, do forward lookup
        
        try:
            fqdn = socket.gethostbyname_ex(pod_entity)[0]
            short = fqdn.split('.')[0].lower()
            pod_hostname_to_fqdn[pod_entity] = short
        except (OSError, socket.gaierror):
            pass  # DNS lookup failed, skip
    
    # Now match host IPs to pod entities via reverse DNS
    cache = _identity_cache
    for raw_instance in df_host['instance'].dropna().unique():
        ident = canonical_node_label(raw_instance)
        if cache.has_instance_alias(ident):
            continue
        host_ip = str(raw_instance).split(':')[0]
        try:
            ipaddress.ip_address(host_ip)
        except ValueError:
            continue
        try:
            fqdn = socket.gethostbyaddr(host_ip)[0]
            short = fqdn.split('.')[0].lower()
            # Check if this FQDN short name matches any pod entity (direct match or via hostname mapping)
            if short in pod_entities:
                cache.set_instance_alias(ident, short)
                new_entries += 1
            elif short in pod_hostname_to_fqdn.values():
                # Find the pod entity that maps to this FQDN short name
                for pod_entity, fqdn_short in pod_hostname_to_fqdn.items():
                    if fqdn_short == short:
                        cache.set_instance_alias(ident, pod_entity)
                        cache.set_instance_alias(pod_entity, short)  # Bidirectional mapping
                        new_entries += 1
                        break
        except OSError:
            continue
    if new_entries:
        log_verbose(f"\nDNS alias inference added {new_entries} entries.", level=1)

def recanonicalize_entities(*dfs):
    for df in dfs:
        if df is None or df.empty or 'entity' not in df.columns:
            continue
        df['entity'] = df['entity'].map(canonical_identity)
        if 'raw_entity' in df.columns:
            for entity, raw_val in df[['entity','raw_entity']].dropna().itertuples(index=False, name=None):
                register_source_identity(entity, raw_val)
        if 'raw_instance' in df.columns:
            for entity, raw_inst in df[['entity','raw_instance']].dropna().itertuples(index=False, name=None):
                register_source_identity(entity, raw_inst)

def infer_aliases_from_timeseries(df_host_cpu, df_pod_cpu, corr_threshold=0.9, min_points=50):
    """
    Infer aliases by correlating host and pod CPU time series.
    If two entities have highly correlated time series, they're likely the same node.
    """
    if not AUTO_ALIAS_ENABLED or df_host_cpu.empty or df_pod_cpu.empty:
        return
    
    # Add spacing before timeseries alias inference output
    if VERBOSE_LEVEL >= 2:
        print()  # Add blank line before timeseries alias inference messages

    host_groups = df_host_cpu.groupby('entity')
    pod_groups = df_pod_cpu.groupby('entity')

    pod_series_cache = {}
    for pod_entity, group in pod_groups:
        # Handle duplicate timestamps by taking the mean (aggregate multiple measurements at same time)
        series = group.groupby('timestamp')['value'].mean().sort_index()
        pod_series_cache[pod_entity] = series

    new_entries = 0
    cache = _identity_cache
    for host_entity, group in host_groups:
        canon_host = canonical_identity(host_entity)
        if cache.has_instance_alias(canon_host):
            continue
        # Handle duplicate timestamps by taking the mean (aggregate multiple measurements at same time)
        host_series = group.groupby('timestamp')['value'].mean().sort_index()
        best_match = None
        best_corr = corr_threshold
        for pod_entity, pod_series in pod_series_cache.items():
            # Use merge instead of concat to handle potential duplicate indices more safely
            # First align the series on their common index
            common_index = host_series.index.intersection(pod_series.index)
            if len(common_index) < min_points:
                continue
            host_aligned = host_series.loc[common_index]
            pod_aligned = pod_series.loc[common_index]
            joined = pd.DataFrame({'host': host_aligned, 'pod': pod_aligned}).dropna()
            if len(joined) < min_points:
                continue
            corr = joined['host'].corr(joined['pod'])
            if corr is not None and corr > best_corr:
                best_corr = corr
                best_match = pod_entity
        if best_match:
            canon_pod = canonical_identity(best_match)
            cache.set_instance_alias(canon_host, canon_pod)
            if not cache.has_instance_alias(canon_pod):
                cache.set_instance_alias(canon_pod, canon_pod)
            new_entries += 1
            log_verbose(f"Timeseries alias inferred: {canon_host} → {canon_pod} (corr={best_corr:.2f})", level=2)

    if new_entries == 0:
        log_verbose("Timeseries alias inference found no additional matches.", level=2)

# parse_cli_args and parse_plot_argument moved to cli/arg_parser.py

def persist_model_metadata(model_path, metadata):
    if not metadata or not model_path:
        return
    meta_path = f"{model_path}.meta.json"
    try:
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, default=str)
        log_debug(f"Metadata saved → {meta_path}", level=2)
    except Exception as exc:
        print(f"Warning: unable to write metadata {meta_path}: {exc}")

def summarize_instance_roles(df_host, df_pod):
    def extract_id_set(df):
        if df.empty:
            return set()
        column = 'entity' if 'entity' in df.columns else 'instance'
        return set(df[column].dropna().map(canonical_identity))

    host_instances = extract_id_set(df_host)
    pod_instances = extract_id_set(df_pod)
    hosts_with_pods = sorted(host_instances & pod_instances)
    host_only = sorted(host_instances - pod_instances)
    pod_only = sorted(pod_instances - host_instances)

    print("\nEstate Topology Snapshot:")
    print(f"  • Total hosts reporting metrics        : {len(host_instances)}")
    print(f"  • Hosts in Kubernetes clusters         : {len(hosts_with_pods)}")
    print(f"  • Standalone hosts (no pods detected)  : {len(host_only)}")
    print(f"  • Pod-only metrics (no host data)      : {len(pod_only)}")
    if host_only:
        print(f"    ↳ Host-only sample: {', '.join(host_only[:6])}{' …' if len(host_only) > 6 else ''}")
    if pod_only:
        print(f"    ↳ Pod-only sample : {', '.join(pod_only[:6])}{' …' if len(pod_only) > 6 else ''}")
    if not hosts_with_pods and not INSTANCE_ALIAS_MAP:
        print("  (No overlap detected — configure INSTANCE_ALIAS_MAP to map host aliases/IPs)")

    return {
        "host_only": host_only,
        "hosts_with_pods": hosts_with_pods,
        "pod_only": pod_only
    }

def report_host_only_pressure(feats, cpu_threshold=0.6, mem_threshold=0.7, pod_floor=0.05, return_df=False):
    if feats.empty:
        return pd.DataFrame() if return_df else None
    host_only_pressure = feats[
        ((feats['pod_cpu'] <= pod_floor) & (feats['pod_mem'] <= pod_floor))
        &
        ((feats['host_cpu'] >= cpu_threshold) | (feats['host_mem'] >= mem_threshold))
    ]
    if host_only_pressure.empty:
        return pd.DataFrame() if return_df else None

    display = host_only_pressure.copy()
    if 'raw_instance' in display.columns:
        display['instance'] = display.apply(lambda row: canonical_node_label(row['entity'], with_ip=True, raw_label=row.get('raw_instance')), axis=1)
    else:
        display['instance'] = display['entity'].apply(lambda ent: canonical_node_label(ent, with_ip=True))
    # Convert to percentages and format for readability
    display_output = display[['instance', 'host_cpu', 'host_mem']].copy()
    display_output['Host CPU %'] = (display_output['host_cpu'] * 100).round(1)
    display_output['Host Mem %'] = (display_output['host_mem'] * 100).round(1)
    
    # Only print if return_df=False (to avoid duplicate output when called twice)
    if not return_df:
        # Separate nodes with pods vs nodes without pods
        if 'has_pod_metrics' in host_only_pressure.columns:
            nodes_with_pods = host_only_pressure[host_only_pressure['has_pod_metrics'] == True].copy()
            nodes_without_pods = host_only_pressure[host_only_pressure['has_pod_metrics'] == False].copy()
            
            if not nodes_without_pods.empty and not nodes_with_pods.empty:
                # Mixed case: some nodes have pods, some don't
                print("\n⚠️  Host pressure detected:")
                print("   Nodes with low pod usage:")
                with_pods_instances = nodes_with_pods['instance'].values if 'instance' in nodes_with_pods.columns else nodes_with_pods['entity'].apply(lambda e: canonical_node_label(e, with_ip=True)).values
                with_pods_display = display_output[display_output['instance'].isin(with_pods_instances)]
                print(with_pods_display[['instance', 'Host CPU %', 'Host Mem %']].to_string(index=False))
                print("\n   Nodes with high host usage:")
                without_pods_instances = nodes_without_pods['instance'].values if 'instance' in nodes_without_pods.columns else nodes_without_pods['entity'].apply(lambda e: canonical_node_label(e, with_ip=True)).values
                without_pods_display = display_output[display_output['instance'].isin(without_pods_instances)]
                print(without_pods_display[['instance', 'Host CPU %', 'Host Mem %']].to_string(index=False))
                print("\nAction:")
                for _, row in with_pods_display.iterrows():
                    instance = row['instance']
                    cpu_pct = row['Host CPU %']
                    mem_pct = row['Host Mem %']
                    print(f"  • {instance}: High host usage (CPU: {cpu_pct}%, Mem: {mem_pct}%) with low pod usage - inspect OS-level processes (backups, cron jobs, daemons)")
                for _, row in without_pods_display.iterrows():
                    instance = row['instance']
                    cpu_pct = row['Host CPU %']
                    mem_pct = row['Host Mem %']
                    print(f"  • {instance}: High host usage (CPU: {cpu_pct}%, Mem: {mem_pct}%) - inspect OS-level processes (backups, cron jobs, daemons)")
            elif not nodes_without_pods.empty:
                # All nodes have no pods - don't mention Kubernetes
                print("\n⚠️  Host pressure detected:")
                print("   (High host resource usage detected)")
                print(display_output[['instance', 'Host CPU %', 'Host Mem %']].to_string(index=False))
                print("\nAction:")
                for _, row in display_output.iterrows():
                    instance = row['instance']
                    cpu_pct = row['Host CPU %']
                    mem_pct = row['Host Mem %']
                    print(f"  • {instance}: High host usage (CPU: {cpu_pct}%, Mem: {mem_pct}%) - inspect OS-level processes (backups, cron jobs, daemons)")
            else:
                # All nodes have pods (minimal usage)
                print("\n⚠️  Host pressure detected with minimal pod usage:")
                print("   (High host resource usage but low pod usage indicates OS-level processes)")
                print(display_output[['instance', 'Host CPU %', 'Host Mem %']].to_string(index=False))
                print("\nAction:")
                for _, row in display_output.iterrows():
                    instance = row['instance']
                    cpu_pct = row['Host CPU %']
                    mem_pct = row['Host Mem %']
                    print(f"  • {instance}: High host usage (CPU: {cpu_pct}%, Mem: {mem_pct}%) with low pod usage - inspect OS-level processes (backups, cron jobs, daemons)")
        else:
            # Fallback: can't determine if pods exist, use generic message
            print("\n⚠️  Host pressure detected:")
            print("   (High host resource usage with low pod usage)")
            print(display_output[['instance', 'Host CPU %', 'Host Mem %']].to_string(index=False))
            print("\nAction:")
            for _, row in display_output.iterrows():
                instance = row['instance']
                cpu_pct = row['Host CPU %']
                mem_pct = row['Host Mem %']
                print(f"  • {instance}: High host usage (CPU: {cpu_pct}%, Mem: {mem_pct}%) with low pod usage - inspect OS-level processes (backups, cron jobs, daemons)")
    
    if return_df:
        result_df = display[['instance', 'host_cpu', 'host_mem']].copy()
        result_df['severity'] = 'WARNING'
        result_df['signal'] = 'host_pressure'
        result_df['detected_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return result_df
    return None

def load_cached_ensemble(model_path):
    if not os.path.exists(model_path):
        return None
    try:
        artifact = joblib.load(model_path)
    except Exception as exc:
        print(f"Cached model load failed ({model_path}): {exc}")
        return None

    if isinstance(artifact, tuple) and len(artifact) == 3:
        return artifact

    if isinstance(artifact, dict):
        # Handle new consolidated model structure
        forecast_df = artifact.get('forecast')
        if forecast_df is None:
            forecast_df = artifact.get('forecast_df')
        
        metrics = artifact.get('metrics')
        model = artifact.get('prophet')
        if model is None:
            model = artifact.get('model')
        
        # Check if we have the required components
        if forecast_df is not None and metrics is not None and model is not None:
            return (model, forecast_df, metrics)

    return None

# DEPRECATED: Use build_ensemble_forecast_model with cached_model parameter instead
# These functions are kept for backward compatibility but should not be used in new code

def generate_forecast_from_cached_model(df_cpu, df_mem, cached_result, horizon_min, model_path, dump_csv_dir=None, context=None, enable_plots=True):
    """
    DEPRECATED: Use build_ensemble_forecast_model with cached_model parameter instead.
    
    This is a thin wrapper for backward compatibility.
    """
    if not isinstance(cached_result, tuple) or len(cached_result) < 3:
        return None
    
    # Use unified function
    from training.ensemble_wrapper import build_ensemble_forecast_model
    return build_ensemble_forecast_model(
        df_cpu=df_cpu,
        df_mem=df_mem,
        horizon_min=horizon_min,
        model_path=model_path,
        context=context,
        save_forecast_plot=enable_plots,
        save_backtest_plot=False,
        print_backtest_metrics=False,
        save_model=False,  # Don't save in wrapper - caller handles it
        dump_csv_dir=dump_csv_dir,
        enable_plots=enable_plots,
        cached_model=cached_result
    )

# OLD IMPLEMENTATION REMOVED - All logic now in build_ensemble_forecast_model with cached_model parameter

def generate_forecast_from_cached_model(df_cpu, df_mem, cached_result, horizon_min, model_path, dump_csv_dir=None, context=None, enable_plots=True):
    """
    Thin wrapper around build_ensemble_forecast_model for cached models.
    All logic is now unified in build_ensemble_forecast_model with cached_model parameter.
    """
    return build_ensemble_forecast_model(
        df_cpu=df_cpu,
        df_mem=df_mem,
        horizon_min=horizon_min,
        model_path=model_path,
        dump_csv_dir=dump_csv_dir,
        context=context,
        save_forecast_plot=enable_plots,
        save_backtest_plot=False,
        cached_model=cached_result
    )

def train_or_load_ensemble(df_cpu, df_mem, horizon_min, model_path, force_retrain=False,
                           generate_fresh_forecast=False, show_backtest=False,
                           dump_csv_dir=None, context=None, enable_plots=True,
                           enable_forecast_plots=None, enable_backtest_plots=None,
                           df_host_cpu=None, df_host_mem=None, df_pod_cpu=None, df_pod_mem=None,
                           df_disk_io_wait=None, df_net_tx_bw=None, save_model=None):
    """
    Train or load an ensemble forecasting model with intelligent caching and minimal updates.
    
    All logic is now unified in build_ensemble_forecast_model with cached_model parameter.
    This function is a wrapper that handles model loading and calls build_ensemble_forecast_model.
    """
    # Check if model exists and should be loaded
    cached_result = None
    was_saved = False
    if not force_retrain and model_path and os.path.exists(model_path):
        try:
            loaded = joblib.load(model_path)
            # Handle both tuple format (old) and dict format (new)
            if isinstance(loaded, tuple) and len(loaded) == 3:
                cached_result = loaded
            elif isinstance(loaded, dict):
                # New consolidated format: extract models and metrics
                # Convert dict format to tuple format for compatibility
                prophet_model = loaded.get('prophet')
                # Try to get forecast_df from various possible keys
                forecast_df = loaded.get('forecast') or loaded.get('forecast_df')
                metrics = loaded.get('metrics', {})
                if prophet_model is not None:
                    # Create tuple format: (prophet_model, forecast_df, metrics)
                    # If forecast_df is None, create empty one (will be regenerated)
                    if forecast_df is None:
                        import pandas as pd
                        forecast_df = pd.DataFrame(columns=['ds', 'yhat'])
                    cached_result = (prophet_model, forecast_df, metrics)
                else:
                    log_verbose(f"Invalid cached model format in {model_path} (no prophet model), retraining...", level=1)
                    cached_result = None
            else:
                log_verbose(f"Invalid cached model format in {model_path}, retraining...", level=1)
                cached_result = None
        except Exception as e:
            log_verbose(f"Failed to load cached model from {model_path}: {e}, retraining...", level=1)
            cached_result = None
    
    # Call unified function with cached_model parameter
    # In forecast mode, only print backtest metrics if show_backtest is True
    # In forecast mode, do NOT save models (only generate fresh predictions for anomaly detection)
    # Model persistence is handled by --delta-training command
    # If save_model is not specified, default to False in forecast mode (generate_fresh_forecast=True)
    if save_model is None:
        save_model = not generate_fresh_forecast  # Don't save in forecast mode, save in training mode
    
    result = build_ensemble_forecast_model(
        df_cpu=df_cpu,
        df_mem=df_mem,
        horizon_min=horizon_min,
        model_path=model_path,
        dump_csv_dir=dump_csv_dir,
        context=context,
        save_forecast_plot=enable_forecast_plots if enable_forecast_plots is not None else enable_plots,
        save_backtest_plot=enable_backtest_plots if enable_backtest_plots is not None else show_backtest,
        print_backtest_metrics=show_backtest,  # Only print metrics if show_backtest is True
        save_model=save_model,  # Only save in training/delta-training mode, not forecast mode
        cached_model=cached_result,
        df_host_cpu=df_host_cpu,
        df_host_mem=df_host_mem,
        df_pod_cpu=df_pod_cpu,
        df_pod_mem=df_pod_mem,
        df_disk_io_wait=df_disk_io_wait,
        df_net_tx_bw=df_net_tx_bw
    )
    
    # Determine if model was saved (if we trained new or updated, and save_model was True)
    if result is not None:
        # If we had a cached model and didn't force retrain, model wasn't saved (just loaded)
        if cached_result is not None and not force_retrain:
            was_saved = False
        else:
            # Model was trained/updated, check if it was saved
            was_saved = model_path and os.path.exists(model_path) if model_path else False
    
    # Return 4-tuple: (prophet_model, forecast_df, metrics, was_saved)
    if result is not None and isinstance(result, tuple) and len(result) >= 3:
        return (*result, was_saved)
    else:
        return (result, None, {}, was_saved) if result is not None else (None, None, {}, was_saved)

# ----------------------------------------------------------------------
# 1. FETCH & PREPROCESS
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# 1. FETCH & PREPROCESS
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# SLI/SLO Framework
# ----------------------------------------------------------------------

def load_sli_slo_config(config_path=None):
    """Load SLI/SLO configuration from YAML file."""
    if not YAML_AVAILABLE:
        return None
    
    if config_path is None:
        # Try default locations
        default_paths = [
            os.path.join(os.getcwd(), "sli_slo_config.yaml"),
            os.path.join(os.path.dirname(__file__), "sli_slo_config.yaml"),
            os.getenv("SLI_SLO_CONFIG_PATH", "")
        ]
        for path in default_paths:
            if path and os.path.exists(path):
                config_path = path
                break
    
    if not config_path or not os.path.exists(config_path):
        if should_verbose():
            print(f"SLI/SLO config not found at {config_path or 'default locations'}. SLI/SLO tracking disabled.")
        return None
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        log_verbose(f"Loaded SLI/SLO config from {config_path}")
        return config
    except Exception as exc:
        print(f"Warning: Failed to load SLI/SLO config from {config_path}: {exc}")
        return None

def calculate_sli_value(sli_config, disk_alerts=None, classification_anomalies_df=None, 
                        host_pressure_df=None, golden_anomalies_df=None,
                        df_hcpu=None, df_hmem=None, df_pcpu=None, df_pmem=None,
                        crisis_df=None, anomaly_df=None):
    """Calculate current SLI value based on configuration."""
    if sli_config['query_type'] == 'internal':
        # Internal SLIs calculated from anomaly detection results
        if sli_config['name'] == 'node_health':
            # Calculate percentage of nodes without critical anomalies
            all_nodes = set()
            unhealthy_nodes = set()
            
            # Collect all nodes from various sources
            if disk_alerts is not None and not disk_alerts.empty and 'instance' in disk_alerts.columns:
                all_nodes.update(disk_alerts['instance'].unique())
            
            # Collect unhealthy nodes from various sources
            if classification_anomalies_df is not None and not classification_anomalies_df.empty:
                if 'instance' in classification_anomalies_df.columns:
                    unhealthy_nodes.update(classification_anomalies_df['instance'].unique())
            
            if host_pressure_df is not None and not host_pressure_df.empty:
                if 'instance' in host_pressure_df.columns:
                    unhealthy_nodes.update(host_pressure_df['instance'].unique())
            
            if golden_anomalies_df is not None and not golden_anomalies_df.empty:
                if 'node' in golden_anomalies_df.columns:
                    unhealthy_nodes.update(golden_anomalies_df['node'].unique())
                # Also check 'instance' column if present
                if 'instance' in golden_anomalies_df.columns:
                    unhealthy_nodes.update(golden_anomalies_df['instance'].unique())
            
            # Healthy nodes = all nodes minus unhealthy nodes
            healthy_nodes = all_nodes - unhealthy_nodes
            total_nodes = len(all_nodes) if all_nodes else len(unhealthy_nodes)
            
            if total_nodes == 0:
                return 1.0  # No nodes = 100% healthy (edge case)
            
            return len(healthy_nodes) / total_nodes
        
        elif sli_config['name'] == 'disk_availability':
            # Calculate percentage of disks below 90% usage
            if disk_alerts is None or disk_alerts.empty:
                return 1.0  # No disk data = assume 100% available
            
            # Count disks (instance + mountpoint combinations)
            total_disks = len(disk_alerts)
            # Disks with current_% < 90% are "good"
            if 'current_%' in disk_alerts.columns:
                good_disks = (disk_alerts['current_%'] < 90).sum()
                return good_disks / total_disks if total_disks > 0 else 1.0
            
            return 1.0
        
        elif sli_config['name'] == 'host_cpu_performance':
            # Calculate percentage of nodes with host CPU < 80%
            if df_hcpu is None or df_hcpu.empty:
                return None
            
            # Get latest CPU values per instance
            if 'instance' in df_hcpu.columns and 'y' in df_hcpu.columns:
                latest_cpu = df_hcpu.groupby('instance')['y'].last()
                total_nodes = len(latest_cpu)
                good_nodes = (latest_cpu < 0.80).sum()
                return good_nodes / total_nodes if total_nodes > 0 else 1.0
            
            return None
        
        elif sli_config['name'] == 'host_memory_performance':
            # Calculate percentage of nodes with host memory < 85%
            if df_hmem is None or df_hmem.empty:
                return None
            
            # Get latest memory values per instance
            if 'instance' in df_hmem.columns and 'y' in df_hmem.columns:
                latest_mem = df_hmem.groupby('instance')['y'].last()
                total_nodes = len(latest_mem)
                good_nodes = (latest_mem < 0.85).sum()
                return good_nodes / total_nodes if total_nodes > 0 else 1.0
            
            return None
        
        elif sli_config['name'] == 'pod_cpu_performance':
            # Calculate percentage of nodes with pod CPU < 80%
            if df_pcpu is None or df_pcpu.empty:
                return None
            
            # Get latest pod CPU values per instance
            if 'instance' in df_pcpu.columns and 'y' in df_pcpu.columns:
                latest_cpu = df_pcpu.groupby('instance')['y'].last()
                total_nodes = len(latest_cpu)
                good_nodes = (latest_cpu < 0.80).sum()
                return good_nodes / total_nodes if total_nodes > 0 else 1.0
            
            return None
        
        elif sli_config['name'] == 'pod_memory_performance':
            # Calculate percentage of nodes with pod memory < 85%
            if df_pmem is None or df_pmem.empty:
                return None
            
            # Get latest pod memory values per instance
            if 'instance' in df_pmem.columns and 'y' in df_pmem.columns:
                latest_mem = df_pmem.groupby('instance')['y'].last()
                total_nodes = len(latest_mem)
                good_nodes = (latest_mem < 0.85).sum()
                return good_nodes / total_nodes if total_nodes > 0 else 1.0
            
            return None
        
        elif sli_config['name'] == 'io_performance':
            # Calculate percentage of nodes without I/O crisis or anomalies
            all_nodes = set()
            problematic_nodes = set()
            
            # Collect all nodes from disk alerts or other sources
            if disk_alerts is not None and not disk_alerts.empty and 'instance' in disk_alerts.columns:
                all_nodes.update(disk_alerts['instance'].unique())
            
            # Collect nodes with I/O issues
            if crisis_df is not None and not crisis_df.empty:
                if 'instance' in crisis_df.columns:
                    problematic_nodes.update(crisis_df['instance'].unique())
            
            if anomaly_df is not None and not anomaly_df.empty:
                if 'instance' in anomaly_df.columns:
                    problematic_nodes.update(anomaly_df['instance'].unique())
            
            # If no nodes found, try to infer from other sources
            if not all_nodes and df_hcpu is not None and not df_hcpu.empty:
                if 'instance' in df_hcpu.columns:
                    all_nodes.update(df_hcpu['instance'].unique())
            
            healthy_nodes = all_nodes - problematic_nodes
            total_nodes = len(all_nodes) if all_nodes else len(problematic_nodes)
            
            if total_nodes == 0:
                return 1.0  # No nodes = 100% healthy (edge case)
            
            return len(healthy_nodes) / total_nodes
        
        elif sli_config['name'] == 'network_performance':
            # Calculate percentage of nodes without network crisis or anomalies
            # Network issues are typically in the same crisis_df/anomaly_df but filtered by signal
            all_nodes = set()
            problematic_nodes = set()
            
            # Collect all nodes
            if disk_alerts is not None and not disk_alerts.empty and 'instance' in disk_alerts.columns:
                all_nodes.update(disk_alerts['instance'].unique())
            
            # Collect nodes with network issues (filter by signal type if available)
            if crisis_df is not None and not crisis_df.empty:
                if 'instance' in crisis_df.columns:
                    # Filter for network-related signals if signal column exists
                    if 'signal' in crisis_df.columns:
                        network_crisis = crisis_df[crisis_df['signal'].str.contains('NET', case=False, na=False)]
                        problematic_nodes.update(network_crisis['instance'].unique())
                    else:
                        problematic_nodes.update(crisis_df['instance'].unique())
            
            if anomaly_df is not None and not anomaly_df.empty:
                if 'instance' in anomaly_df.columns:
                    if 'signal' in anomaly_df.columns:
                        network_anomaly = anomaly_df[anomaly_df['signal'].str.contains('NET', case=False, na=False)]
                        problematic_nodes.update(network_anomaly['instance'].unique())
                    else:
                        problematic_nodes.update(anomaly_df['instance'].unique())
            
            # If no nodes found, try to infer from other sources
            if not all_nodes and df_hcpu is not None and not df_hcpu.empty:
                if 'instance' in df_hcpu.columns:
                    all_nodes.update(df_hcpu['instance'].unique())
            
            healthy_nodes = all_nodes - problematic_nodes
            total_nodes = len(all_nodes) if all_nodes else len(problematic_nodes)
            
            if total_nodes == 0:
                return 1.0  # No nodes = 100% healthy (edge case)
            
            return len(healthy_nodes) / total_nodes
        
        elif sli_config['name'] == 'disk_forecast_accuracy':
            # This requires historical forecast vs actual data
            # For now, return None (needs implementation with historical tracking)
            return None
        
        elif sli_config['name'] == 'alert_accuracy':
            # This requires feedback mechanism (which alerts were true positives)
            # For now, return None (needs implementation with alert feedback)
            return None
        
        # Default: return None if we can't calculate
        return None
    
    elif sli_config['query_type'] == 'prometheus':
        # Prometheus-based SLIs - would need to execute query
        # For now, return None to indicate it needs Prometheus query
        return None
    
    return None

def calculate_slo_compliance(sli_value, slo_target):
    """
    Calculate SLO compliance percentage.
    
    Args:
        sli_value: Current SLI value (0.0 to 1.0, e.g., 0.6667 for 66.67%)
        slo_target: SLO target percentage (e.g., 99.95)
    
    Returns:
        Compliance percentage (100.0 if SLI meets target, 0.0 otherwise)
    
    Note: This is a simplified implementation. In production, compliance
    would be calculated over a time window (e.g., 30 days) as the percentage
    of time the SLI met the target.
    
    Example:
        SLI = 66.67% (0.6667), Target = 99.95% (0.9995)
        Since 0.6667 < 0.9995, compliance = 0.0%
    """
    if sli_value is None:
        return None
    
    # Convert SLO target from percentage to ratio (99.95% -> 0.9995)
    target_ratio = slo_target / 100.0
    
    # Binary compliance: either 100% (meets target) or 0% (doesn't meet target)
    # In production, this would be: (time_meeting_target / total_time) * 100
    return 100.0 if sli_value >= target_ratio else 0.0

def calculate_error_budget(slo_target, compliance_percent):
    """
    Calculate error budget remaining.
    
    Error Budget Formula:
        1. Total Budget = 100% - SLO Target
        2. Budget Consumed = 100% - Compliance %
        3. Budget Remaining = Total Budget - Budget Consumed
    
    Args:
        slo_target: SLO target percentage (e.g., 99.95)
        compliance_percent: Current compliance percentage (0.0 to 100.0)
    
    Returns:
        Error budget remaining as percentage (clamped to 0.0 minimum)
    
    Example (NODE HEALTH):
        SLO Target = 99.95%
        Total Budget = 100% - 99.95% = 0.05%
        
        If Compliance = 0% (SLI below target):
            Budget Consumed = 100% - 0% = 100%
            Budget Remaining = 0.05% - 100% = -99.95% → Clamped to 0.00%
        
        If Compliance = 100% (SLI meets target):
            Budget Consumed = 100% - 100% = 0%
            Budget Remaining = 0.05% - 0% = 0.05% ✓
    
    Note: In production, budget would be calculated over a time window
    (e.g., 30 days) and would recover gradually as compliance improves.
    """
    if compliance_percent is None:
        return None
    
    # Step 1: Calculate total error budget
    # Maximum unreliability tolerance
    # Example: 99.95% SLO = 0.05% error budget
    total_budget = 100.0 - slo_target
    
    # Step 2: Calculate how much budget has been consumed
    # If compliance is 0%, you've consumed 100% of your budget
    # If compliance is 100%, you've consumed 0% of your budget
    budget_consumed = 100.0 - compliance_percent
    
    # Step 3: Calculate remaining budget
    # May be negative if budget exceeded
    budget_remaining = total_budget - budget_consumed
    
    # Clamp to 0.0 minimum (can't have negative budget remaining)
    # Negative values indicate budget exhaustion
    return max(0.0, budget_remaining)

def track_sli_slo(config, disk_alerts=None, classification_anomalies_df=None,
                  host_pressure_df=None, golden_anomalies_df=None,
                  df_hcpu=None, df_hmem=None, df_pcpu=None, df_pmem=None,
                  crisis_df=None, anomaly_df=None):
    """Track SLI/SLO metrics and return summary."""
    if config is None:
        return None
    
    slis = config.get('slis', [])
    settings = config.get('settings', {})
    
    results = []
    
    for sli_config in slis:
        sli_name = sli_config.get('name', 'unknown')
        slo_target = sli_config.get('slo_target', 99.9)
        error_budget_percent = sli_config.get('error_budget_percent', 0.1)
        alert_severity = sli_config.get('alert_severity', 'P2')
        
        # Calculate current SLI value
        sli_value = calculate_sli_value(
            sli_config,
            disk_alerts=disk_alerts,
            classification_anomalies_df=classification_anomalies_df,
            host_pressure_df=host_pressure_df,
            golden_anomalies_df=golden_anomalies_df,
            df_hcpu=df_hcpu,
            df_hmem=df_hmem,
            df_pcpu=df_pcpu,
            df_pmem=df_pmem,
            crisis_df=crisis_df,
            anomaly_df=anomaly_df
        )
        
        if sli_value is None:
            continue  # Skip if we can't calculate
        
        # Calculate compliance (simplified - in production would use historical data)
        compliance = calculate_slo_compliance(sli_value, slo_target)
        error_budget_remaining = calculate_error_budget(slo_target, compliance) if compliance is not None else None
        
        # Check if error budget is at risk
        error_budget_threshold = settings.get('error_budget_alert_threshold', 20)
        budget_at_risk = False
        if error_budget_remaining is not None:
            budget_percent_remaining = (error_budget_remaining / (100.0 - slo_target)) * 100 if (100.0 - slo_target) > 0 else 0
            budget_at_risk = budget_percent_remaining < error_budget_threshold
        
        results.append({
            'sli_name': sli_name,
            'description': sli_config.get('description', ''),
            'sli_value': sli_value,
            'slo_target': slo_target,
            'compliance_percent': compliance,
            'error_budget_remaining': error_budget_remaining,
            'budget_at_risk': budget_at_risk,
            'alert_severity': alert_severity
        })
    
    return results

def format_sli_slo_report(sli_slo_results):
    """Format SLI/SLO results for console output."""
    if not sli_slo_results:
        return ""
    
    lines = ["=" * 80]
    lines.append("SLI/SLO STATUS")
    lines.append("=" * 80)
    
    for result in sli_slo_results:
        sli_name = result['sli_name']
        description = result['description']
        sli_value = result['sli_value']
        slo_target = result['slo_target']
        compliance = result['compliance_percent']
        budget_remaining = result['error_budget_remaining']
        budget_at_risk = result['budget_at_risk']
        severity = result['alert_severity']
        
        lines.append(f"\n{sli_name.upper().replace('_', ' ')}")
        lines.append(f"  Description: {description}")
        lines.append(f"  Current SLI: {sli_value:.2%}")
        lines.append(f"  SLO Target: {slo_target}%")
        
        if compliance is not None:
            status = "✓ COMPLIANT" if compliance >= slo_target else "✗ NON-COMPLIANT"
            lines.append(f"  Compliance: {compliance:.2f}% {status}")
        
        if budget_remaining is not None:
            budget_status = "⚠️  AT RISK" if budget_at_risk else "✓ OK"
            lines.append(f"  Error Budget Remaining: {budget_remaining:.2f}% {budget_status}")
        
        if budget_at_risk:
            lines.append(f"  ⚠️  ALERT: Error budget below threshold ({severity})")
    
    lines.append("=" * 80)
    return "\n".join(lines)

# ----------------------------------------------------------------------
# Data fetching functions are now imported from core/data_fetcher.py
# ----------------------------------------------------------------------
# Removed functions (now in core/data_fetcher.py):
# - fetch_victoriametrics_metrics()
# - calculate_adaptive_step()
# - _extract_metric_name()
# - fetch_and_preprocess_data()

# ----------------------------------------------------------------------
# DISK FULL PREDICTION — HYBRID LINEAR + PROPHET (7-day accurate ETA)
# ----------------------------------------------------------------------
# NOTE: Old _process_single_disk() function has been removed.
# All disk processing now uses models/disk_processor.py via DiskProcessor class.

def predict_disk_full_days(df_disk, horizon_days=7, threshold_pct=90.0,
                           manifest=None, retrain_targets=None, show_backtest=False,
                           forecast_mode=False, dump_csv_dir=None, enable_plots=True,
                           enable_forecast_plots=None, enable_backtest_plots=None):
    """
    Predict disk full dates for all nodes and mountpoints using hybrid forecasting.
    
    This function processes disk usage metrics across all nodes and mountpoints,
    using a combination of linear trend analysis and Prophet forecasting to predict
    when each disk will reach the specified threshold (default: 90%).
    
    The hybrid approach combines:
    - Linear trend: Fast, simple extrapolation based on recent growth rate
    - Prophet: Handles seasonality and non-linear patterns
    
    Args:
        df_disk: DataFrame with disk usage metrics (columns: timestamp, value, instance, filesystem)
        horizon_days: Forecast horizon in days (default: 7)
        threshold_pct: Alert threshold percentage (default: 90.0)
        manifest: Dictionary of cached disk models (loaded from disk_full_models.pkl)
        retrain_targets: Set of node/mountpoint keys to retrain (e.g., {'host02:/', 'worker01:/home'})
        show_backtest: Boolean to display backtest metrics for all models
        forecast_mode: Boolean indicating forecast mode (minimal updates vs full training)
        dump_csv_dir: Optional directory to export training datasets for analysis
        enable_plots: Master flag to enable/disable plot generation
        enable_forecast_plots: Optional boolean to override forecast plot generation
        enable_backtest_plots: Optional boolean to override backtest plot generation
    
    Returns:
        tuple: (alerts_df, manifest, manifest_changed, disk_metrics, retrained_nodes)
            - alerts_df: DataFrame with columns: instance, mountpoint, current_%, days_to_90pct, 
                        ensemble_eta, linear_eta, prophet_eta, alert
            - manifest: Updated model manifest dictionary
            - manifest_changed: Boolean indicating if manifest was modified
            - disk_metrics: Aggregated backtest metrics across all disk models
            - retrained_nodes: Set of node/mountpoint keys that were retrained
    
    Notes:
        - Supports parallel processing for large deployments (>10 disks)
        - Uses manifest-based storage for efficient model management
        - Generates forecast and backtest plots when enabled
        - Alert levels: CRITICAL (<3 days), WARNING (3-7 days), SOON (7-30 days), OK (>30 days)
    """
    # Set defaults for plot flags if not provided
    if enable_forecast_plots is None:
        enable_forecast_plots = enable_plots and not forecast_mode
    if enable_backtest_plots is None:
        enable_backtest_plots = enable_plots and (show_backtest or not forecast_mode)
    
    alerts = []
    manifest = manifest or {}
    retrain_targets = retrain_targets or set()
    manifest_changed = False
    
    # Aggregate metrics across all models
    all_mae_linear = []
    all_mae_prophet = []
    all_mae_ensemble = []
    all_rmse_linear = []
    all_rmse_prophet = []
    all_rmse_ensemble = []
    all_mape_ensemble = []
    all_mape_linear = []
    all_mape_prophet = []
    all_confidence_ensemble = []
    all_confidence_linear = []
    all_confidence_prophet = []
    all_train_points = []
    all_test_points = []
    train_starts = []
    train_ends = []
    test_starts = []
    test_ends = []
    
    if 'entity' not in df_disk.columns:
        df_disk['entity'] = df_disk.get('instance', 'unknown').map(lambda x: canonical_identity(str(x)))
    mount_col = 'filesystem' if 'filesystem' in df_disk.columns else 'mountpoint'
    retrained_nodes = set()  # Track which nodes/mounts were retrained
    
    # Prepare for parallelization
    # Sort groups for deterministic processing order (ensures consistent results between parallel/sequential)
    disk_groups = sorted(list(df_disk.groupby(['entity', mount_col])), key=lambda x: (x[0][0], x[0][1]))  # Sort by (entity, mountpoint)
    total_disks = len(disk_groups)
    # Always use Parallel() - n_workers=1 for sequential, >1 for parallel
    # If --parallel flag is set, use MAX_WORKER_THREADS (respects CLI override)
    # Otherwise, auto-parallelize if enough items (>10) and MAX_WORKER_THREADS > 1
    # Access module-level variables directly
    # CLI_PARALLEL_OVERRIDE is set in __main__ block before run_forecast_mode() is called
    # When run as script, __name__ is '__main__', so check both __main__ and metrics
    import sys
    module = sys.modules.get('__main__') or sys.modules.get(__name__) or sys.modules.get('metrics')
    if module:
        cli_override = getattr(module, 'CLI_PARALLEL_OVERRIDE', None)
        max_workers_val = getattr(module, 'MAX_WORKER_THREADS', MAX_WORKER_THREADS)
    else:
        # Fallback: direct access
        cli_override = CLI_PARALLEL_OVERRIDE
        max_workers_val = MAX_WORKER_THREADS
    
    if cli_override is not None:
        # Explicit --parallel flag: use specified workers
        n_workers = min(total_disks, max_workers_val)
    elif total_disks > 10 and max_workers_val > 1:
        # Auto-parallelize if enough items
        n_workers = min(total_disks, max_workers_val)
    else:
        # Sequential mode (n_workers=1, still uses Parallel())
        n_workers = 1
    use_parallel = n_workers > 1
    
    if total_disks > 5:
        if use_parallel:
            print(f"  Processing {total_disks} disks in PARALLEL mode:")
            print(f"    ├─ Available workers: {max_workers_val}")
            print(f"    ├─ Workers used: {n_workers} (min({total_disks}, {max_workers_val}))")
            print(f"    └─ Expected speedup: ~{n_workers}x (vs sequential)")
        else:
            print(f"  Processing {total_disks} disks in SEQUENTIAL mode:")
            print(f"    ├─ Available workers: {max_workers_val}")
            if cli_override is not None:
                reason = f'Using {n_workers} worker(s) (--parallel override)'
            elif total_disks <= 10:
                reason = 'Too few items (<10)'
            else:
                reason = 'Single worker only (MAX_WORKER_THREADS=1)'
            print(f"    ├─ Reason: {reason}")
            print(f"    └─ Workers used: {n_workers}")
    
    # Use modular processor and orchestrator if available
    # Import modular processors if available
    try:
        from models.disk_processor import DiskProcessor
        from models.io_network_processor import IONetworkCrisisProcessor
        from execution.orchestrator import process_items
        MODULAR_PROCESSORS_AVAILABLE = True
    except ImportError:
        MODULAR_PROCESSORS_AVAILABLE = False
        DiskProcessor = None
        IONetworkCrisisProcessor = None
        process_items = None
    
    if MODULAR_PROCESSORS_AVAILABLE and DiskProcessor is not None and process_items is not None:
        # Create processor instance
        processor = DiskProcessor(
            threshold_pct=threshold_pct,
            horizon_days=horizon_days,
            plot_dir=FORECAST_PLOTS_DIR,
            manifest=manifest,
            retrain_targets=retrain_targets,
            forecast_mode=forecast_mode,
            force_retrain=FORCE_TRAINING_RUN,
            retrain_all='__RETRAIN_ALL__' in retrain_targets if retrain_targets else False,
            enable_plots=enable_plots,
            show_backtest=show_backtest,
            dump_csv_dir=dump_csv_dir,
            enable_forecast_plots=enable_forecast_plots,
            enable_backtest_plots=enable_backtest_plots
        )
        
        # Prepare items: (entity, mountpoint, group, mount_col) tuples
        items = [
            (entity, mountpoint, group, mount_col)
            for (entity, mountpoint), group in disk_groups
        ]
        
        # Process items (sequential = max_workers=1, parallel = max_workers>1)
        processed_results = process_items(
            items=items,
            processor_func=lambda item: processor.process(item, mode='training' if not forecast_mode else 'forecast'),
            max_workers=n_workers
        )
        
        # Process results and aggregate metrics
        successful_count = 0
        for idx, result_wrapper in enumerate(processed_results):
            if not result_wrapper.get('success', False):
                continue
            
            proc_result = result_wrapper.get('result')
            if proc_result is None:
                # This happens when _handle_invalid_data returns None (validation failed)
                # Count it as processed but skipped
                continue
            
            # Check if proc_result has the expected structure
            if 'result' not in proc_result:
                log_verbose(f"Warning: proc_result missing 'result' key: {list(proc_result.keys())}", level=2)
                continue
            
            # Only count as successful if we have a valid result
            alerts.append(proc_result['result'])
            successful_count += 1
            
            # Store full proc_result in manifest (not just 'result') so we have model and forecast
            # This allows us to regenerate ETAs when using cached models
            # raw_label and entity are now included in the formatted result
            # In forecast mode, do NOT update manifest (only use cached models for predictions)
            # Model persistence is handled by --delta-training command
            if not forecast_mode:
                manifest_entry = {
                    **proc_result['result'],  # Include all result fields (instance, mountpoint, current_%, raw_label, entity, etc.)
                    'model': proc_result.get('model'),  # Prophet model (for regenerating forecast)
                    'forecast': proc_result.get('forecast'),  # Forecast DataFrame (for calculating ETA)
                    'linear_eta': proc_result.get('result', {}).get('linear_eta', 9999.0),
                    'prophet_eta': proc_result.get('result', {}).get('prophet_eta', 9999.0),
                    'hybrid_eta': proc_result.get('result', {}).get('days_to_90pct', 9999.0),
                    'severity': proc_result.get('result', {}).get('alert', 'OK'),
                    'metrics': proc_result.get('metrics', {}),  # Backtest metrics
                }
                manifest[proc_result['key']] = manifest_entry
                manifest_changed = True
            
            if proc_result['needs_retrain']:
                retrained_nodes.add(f"{proc_result['result']['instance']} | {proc_result['result']['mountpoint']}")
            
            # Collect metrics
            metrics = proc_result.get('metrics') or {}
            if metrics:
                # Check both key formats for compatibility (mae_linear/linear_mae, mae_prophet/prophet_mae)
                linear_mae = metrics.get('mae_linear') or metrics.get('linear_mae')
                prophet_mae = metrics.get('mae_prophet') or metrics.get('prophet_mae')
                ensemble_mae = metrics.get('mae_ensemble') or metrics.get('mae')
                
                if linear_mae is not None:
                    all_mae_linear.append(linear_mae)
                if prophet_mae is not None:
                    all_mae_prophet.append(prophet_mae)
                if ensemble_mae is not None:
                    all_mae_ensemble.append(ensemble_mae)
                
                linear_rmse = metrics.get('rmse_linear') or metrics.get('linear_rmse')
                prophet_rmse = metrics.get('rmse_prophet') or metrics.get('prophet_rmse')
                ensemble_rmse = metrics.get('rmse_ensemble') or metrics.get('rmse')
                
                if linear_rmse is not None and not pd.isna(linear_rmse):
                    all_rmse_linear.append(linear_rmse)
                if prophet_rmse is not None and not pd.isna(prophet_rmse):
                    all_rmse_prophet.append(prophet_rmse)
                if ensemble_rmse is not None and not pd.isna(ensemble_rmse):
                    all_rmse_ensemble.append(ensemble_rmse)
                
                linear_mape = metrics.get('mape_linear') or metrics.get('linear_mape')
                prophet_mape = metrics.get('mape_prophet') or metrics.get('prophet_mape')
                ensemble_mape = metrics.get('mape_ensemble') or metrics.get('mape')
                
                if linear_mape is not None and not pd.isna(linear_mape):
                    all_mape_linear.append(linear_mape)
                if prophet_mape is not None and not pd.isna(prophet_mape):
                    all_mape_prophet.append(prophet_mape)
                if ensemble_mape is not None and not pd.isna(ensemble_mape):
                    all_mape_ensemble.append(ensemble_mape)
                
                linear_conf = metrics.get('confidence_linear') or metrics.get('linear_confidence')
                prophet_conf = metrics.get('confidence_prophet') or metrics.get('prophet_confidence')
                ensemble_conf = metrics.get('confidence_ensemble') or metrics.get('confidence')
                
                if linear_conf is not None:
                    all_confidence_linear.append(linear_conf)
                if prophet_conf is not None:
                    all_confidence_prophet.append(prophet_conf)
                if ensemble_conf is not None:
                    all_confidence_ensemble.append(ensemble_conf)
            
            # Extract split_info safely (metrics may be None or empty dict)
            split_info = metrics.get('split_info', {}) if metrics else {}
            if split_info.get('train_points'):
                all_train_points.append(split_info['train_points'])
            if split_info.get('test_points'):
                all_test_points.append(split_info['test_points'])
            if split_info.get('train_start'):
                train_starts.append(split_info['train_start'])
            if split_info.get('train_end'):
                train_ends.append(split_info['train_end'])
            if split_info.get('test_start'):
                test_starts.append(split_info['test_start'])
            if split_info.get('test_end'):
                test_ends.append(split_info['test_end'])
            
            if total_disks > 5 and (idx + 1) % 10 == 0:
                print(f"    → Progress: {idx + 1}/{total_disks} disks processed...", end='\r')
        
        if total_disks > 5:
            print()  # New line after progress
        # Count only results that have actual data (not None and have 'result' key)
        successful_disks = len([r for r in processed_results 
                                if r.get('success') and r.get('result') and 'result' in r.get('result', {})])
        print(f"  ✓ {'Parallel' if use_parallel else 'Sequential'} execution complete: {successful_disks}/{total_disks} disks processed successfully")
    else:
        # Modular components should always be available - if not, there's an import error
        error_msg = (
            "ERROR: Modular components (DiskProcessor, process_items) not available.\n"
            "This should not happen - please check:\n"
            "1. All modules are in the correct location\n"
            "2. Python path includes modular-metrics-ai directory\n"
            "3. No import errors in models/disk_processor.py or execution/orchestrator.py\n"
            f"Import error details should be above this message."
        )
        print(error_msg)
        raise ImportError("Modular components required but not available. Please fix imports.")

    alerts_df = (pd.DataFrame(alerts).sort_values('days_to_90pct')
                 if alerts else pd.DataFrame(columns=["instance","mountpoint","current_%","days_to_90pct","ensemble_eta","linear_eta","prophet_eta","alert"]))
    
    # Summary for sequential processing
    if not use_parallel and total_disks > 0:
        successful_disks = len(alerts)
        print(f"  ✓ Processed {successful_disks}/{total_disks} disks successfully")
        if enable_forecast_plots or enable_backtest_plots:
            plot_count = successful_disks * (2 if (enable_forecast_plots and enable_backtest_plots) else 1)
            plot_types = []
            if enable_forecast_plots:
                plot_types.append("forecast")
            if enable_backtest_plots:
                plot_types.append("backtest")
            log_verbose(f"  Generated {plot_count} plot(s) ({', '.join(plot_types)})", level=2)
    
    # Aggregate metrics
    disk_metrics = {}
    if all_mae_ensemble:
        disk_metrics['mae_ensemble'] = np.mean(all_mae_ensemble)
    if all_mae_linear:
        disk_metrics['mae_linear'] = np.mean(all_mae_linear)
    if all_mae_prophet:
        disk_metrics['mae_prophet'] = np.mean(all_mae_prophet)
    if all_rmse_ensemble:
        disk_metrics['rmse_ensemble'] = np.mean(all_rmse_ensemble)
    if all_rmse_linear:
        disk_metrics['rmse_linear'] = np.mean(all_rmse_linear)
    if all_rmse_prophet:
        disk_metrics['rmse_prophet'] = np.mean(all_rmse_prophet)
    if all_mape_ensemble:
        disk_metrics['mape_ensemble'] = np.mean(all_mape_ensemble)
    if all_mape_linear:
        disk_metrics['mape_linear'] = np.mean(all_mape_linear)
    if all_mape_prophet:
        disk_metrics['mape_prophet'] = np.mean(all_mape_prophet)
    if all_confidence_ensemble:
        disk_metrics['confidence_ensemble'] = int(round(np.mean(all_confidence_ensemble)))
    if all_confidence_linear:
        disk_metrics['confidence_linear'] = int(round(np.mean(all_confidence_linear)))
    if all_confidence_prophet:
        disk_metrics['confidence_prophet'] = int(round(np.mean(all_confidence_prophet)))
    if all_train_points:
        disk_metrics['split_info'] = {
            'train_fraction': TRAIN_FRACTION,
            'train_points': int(np.mean(all_train_points)),
            'test_points': int(np.mean(all_test_points)),
            'train_start': min(train_starts) if train_starts else None,
            'train_end': max(train_ends) if train_ends else None,
            'test_start': min(test_starts) if test_starts else None,
            'test_end': max(test_ends) if test_ends else None
        }

    return alerts_df, manifest, manifest_changed, disk_metrics, retrained_nodes

# ----------------------------------------------------------------------
# 2. ENSEMBLE FORECAST (Prophet + ARIMA + LSTM)
# ----------------------------------------------------------------------
# Note: build_ensemble_forecast_model is imported from training.ensemble_wrapper
# This is the single source of truth - no duplicate implementation here

# ----------------------------------------------------------------------
# 3. CLASSIFICATION MODEL
# ----------------------------------------------------------------------

from core.cluster_identifier import identify_clusters

def extract_instance_features(df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, lookback_hours=LOOKBACK_HOURS, include_temporal=True):
    """
    Extract features for anomaly detection from host and pod metrics.
    
    This function aggregates time series data over a lookback window and creates
    feature vectors for each node. Features include host CPU/memory and pod CPU/memory
    averages, with optional temporal awareness for seasonality-aware anomaly detection.
    
    Args:
        df_host_cpu: DataFrame with host CPU metrics (columns: timestamp, value, entity)
        df_host_mem: DataFrame with host memory metrics (columns: timestamp, value, entity)
        df_pod_cpu: DataFrame with pod CPU metrics (columns: timestamp, value, entity)
        df_pod_mem: DataFrame with pod memory metrics (columns: timestamp, value, entity)
        lookback_hours: Time window in hours for feature aggregation (default: LOOKBACK_HOURS)
        include_temporal: If True, adds temporal features (hour, day_of_week, etc.) for
                         seasonality-aware detection. Automatically enabled when 3+ months of
                         historical data is available.
    
    Returns:
        DataFrame: Feature matrix with one row per entity (node), columns include:
                   - host_cpu, host_mem, pod_cpu, pod_mem (basic features)
                   - host_cpu_hour_*, host_cpu_dow_*, etc. (temporal features if enabled)
                   - current_hour, current_day_of_week (time context features)
    
    Notes:
        - Temporal features compare current values to same-time historical patterns
        - Reduces false positives from normal weekly/daily patterns (batch jobs, weekend backups)
        - Falls back to basic features if insufficient historical data (< 3 months)
        - Recommended when training on 3+ months of data with clear weekly/daily patterns
    """
    now = pd.Timestamp.now()
    start = now - pd.Timedelta(hours=lookback_hours)

    def recent(df):
        if df.empty:
            return df
        return df[df['timestamp'] >= start]

    def aggregate(df, label):
        if df.empty:
            return pd.Series(dtype=float, name=label)
        local = recent(df)
        if 'entity' not in local.columns:
            local = local.rename(columns={'instance': 'entity'})
        # Group by entity and get mean, but ensure we include all entities from the original df
        # This is important for standalone nodes that might not have data in the recent window
        entity_col = 'entity' if 'entity' in df.columns else 'instance'
        all_entities = set(df[entity_col].unique())
        aggregated = local.groupby('entity')['value'].mean().rename(label)
        # Add missing entities with 0 values (they'll be filtered later if needed)
        missing_entities = all_entities - set(aggregated.index)
        if missing_entities:
            missing_series = pd.Series(0.0, index=list(missing_entities), name=label)
            aggregated = pd.concat([aggregated, missing_series])
        return aggregated
    
    def aggregate_temporal(df, label):
        """Aggregate with temporal awareness - compares to same time patterns."""
        if df.empty:
            return {}
        local = recent(df)
        if 'entity' not in local.columns:
            local = local.rename(columns={'instance': 'entity'})
        
        # Add temporal features
        local['hour'] = pd.to_datetime(local['timestamp']).dt.hour
        local['day_of_week'] = pd.to_datetime(local['timestamp']).dt.dayofweek  # 0=Monday, 6=Sunday
        local['is_weekend'] = (local['day_of_week'] >= 5).astype(int)
        
        # Current time context
        current_hour = now.hour
        current_dow = now.dayofweek
        current_is_weekend = 1 if current_dow >= 5 else 0
        
        # Calculate features per entity
        temporal_feats = {}
        for entity in local['entity'].unique():
            entity_data = local[local['entity'] == entity]
            
            # Overall average (baseline)
            overall_avg = entity_data['value'].mean()
            
            # Same hour of day average (accounts for daily patterns)
            same_hour_data = entity_data[entity_data['hour'] == current_hour]
            same_hour_avg = same_hour_data['value'].mean() if len(same_hour_data) > 0 else overall_avg
            
            # Same day of week average (accounts for weekly patterns)
            same_dow_data = entity_data[entity_data['day_of_week'] == current_dow]
            same_dow_avg = same_dow_data['value'].mean() if len(same_dow_data) > 0 else overall_avg
            
            # Same time last week equivalent (same hour + same day of week)
            same_time_pattern = entity_data[
                (entity_data['hour'] == current_hour) & 
                (entity_data['day_of_week'] == current_dow)
            ]
            same_time_avg = same_time_pattern['value'].mean() if len(same_time_pattern) > 0 else overall_avg
            
            # Weekend vs weekday average
            weekend_avg = entity_data[entity_data['is_weekend'] == 1]['value'].mean() if len(entity_data[entity_data['is_weekend'] == 1]) > 0 else overall_avg
            weekday_avg = entity_data[entity_data['is_weekend'] == 0]['value'].mean() if len(entity_data[entity_data['is_weekend'] == 0]) > 0 else overall_avg
            
            temporal_feats[entity] = {
                f'{label}_overall': overall_avg,
                f'{label}_same_hour': same_hour_avg,
                f'{label}_same_dow': same_dow_avg,
                f'{label}_same_time_pattern': same_time_avg,
                f'{label}_weekend': weekend_avg,
                f'{label}_weekday': weekday_avg,
                f'{label}_current_context': same_time_avg if current_is_weekend == 0 else weekend_avg  # Best contextual average
            }
        
        return temporal_feats

    # Basic aggregation (always included)
    hcpu = aggregate(df_host_cpu, 'host_cpu')
    hmem = aggregate(df_host_mem, 'host_mem')
    pcpu = aggregate(df_pod_cpu, 'pod_cpu')
    pmem = aggregate(df_pod_mem, 'pod_mem')

    feats = pd.concat([hcpu, hmem, pcpu, pmem], axis=1).fillna(0)
    feats.index.name = 'entity'
    
    # Add temporal features if enabled (recommended for 3+ months of data)
    if include_temporal:
        # Get temporal features for each metric
        hcpu_temporal = aggregate_temporal(df_host_cpu, 'host_cpu')
        hmem_temporal = aggregate_temporal(df_host_mem, 'host_mem')
        pcpu_temporal = aggregate_temporal(df_pod_cpu, 'pod_cpu')
        pmem_temporal = aggregate_temporal(df_pod_mem, 'pod_mem')
        
        # Add temporal features to dataframe
        for entity in feats.index:
            # Host CPU temporal features
            if entity in hcpu_temporal:
                for key, value in hcpu_temporal[entity].items():
                    feats.loc[entity, key] = value
            # Host Memory temporal features
            if entity in hmem_temporal:
                for key, value in hmem_temporal[entity].items():
                    feats.loc[entity, key] = value
            # Pod CPU temporal features
            if entity in pcpu_temporal:
                for key, value in pcpu_temporal[entity].items():
                    feats.loc[entity, key] = value
            # Pod Memory temporal features
            if entity in pmem_temporal:
                for key, value in pmem_temporal[entity].items():
                    feats.loc[entity, key] = value
        
        # Add current time context features
        feats['current_hour'] = now.hour
        feats['current_day_of_week'] = now.dayofweek
        feats['current_is_weekend'] = 1 if now.dayofweek >= 5 else 0
        
        # Fill any missing temporal features with overall averages
        for col in feats.columns:
            if col.endswith('_same_hour') or col.endswith('_same_dow') or col.endswith('_same_time_pattern'):
                base_col = col.replace('_same_hour', '').replace('_same_dow', '').replace('_same_time_pattern', '')
                overall_col = f'{base_col}_overall'
                if overall_col in feats.columns:
                    feats[col] = feats[col].fillna(feats[overall_col])

    raw_lookup = {}
    for df in (df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem):
        if df.empty or 'entity' not in df.columns:
            continue
        subset = recent(df)[['entity', 'raw_instance']].dropna()
        for entity_value, raw_value in subset.values:
            raw_lookup.setdefault(entity_value, raw_value)

    feats = feats.reset_index().rename(columns={'index': 'entity'})
    feats['raw_instance'] = feats['entity'].map(lambda ent: raw_lookup.get(ent, ent))
    return feats


from anomaly.classifier import classification_model
def run_realtime_anomaly_watch(q_host_cpu, q_host_mem, q_pod_cpu, q_pod_mem,
                               iterations=1, interval_seconds=15):
    if iterations <= 0:
        return
    if not os.path.exists(ANOMALY_MODEL_PATH) or not os.path.exists(ANOMALY_SCALER_PATH):
        print("Realtime anomaly watch skipped — trained model/scaler not found.")
        return
    try:
        iso = joblib.load(ANOMALY_MODEL_PATH)
        scaler = joblib.load(ANOMALY_SCALER_PATH)
    except Exception as exc:
        print(f"Unable to load anomaly artifacts: {exc}")
        return

    print(f"\nStarting realtime anomaly watch ({iterations} iterations, {interval_seconds}s cadence)...")
    for idx in range(iterations):
        df_hcpu = fetch_and_preprocess_data(q_host_cpu)
        df_hmem = fetch_and_preprocess_data(q_host_mem)
        df_pcpu = fetch_and_preprocess_data(q_pod_cpu)
        df_pmem = fetch_and_preprocess_data(q_pod_mem)

        feats = extract_instance_features(df_hcpu, df_hmem, df_pcpu, df_pmem)
        if feats.empty:
            print(f"[Watch #{idx+1}] No data available for anomaly scoring.")
        else:
            features = feats[['host_cpu','host_mem','pod_cpu','pod_mem']]
            try:
                scaled = scaler.transform(features)
                preds = iso.predict(scaled)
                feats['anomaly'] = preds
                anomalies = feats[feats['anomaly'] == -1]
                ts_label = datetime.now().strftime("%H:%M:%S")
                if anomalies.empty:
                    print(f"[Watch #{idx+1} @ {ts_label}] ✅ No anomalies detected.")
                else:
                    print(f"[Watch #{idx+1} @ {ts_label}] ⚠️  {len(anomalies)} anomalies detected:")
                    display = anomalies.copy()
                    display['instance'] = anomalies.apply(lambda row: canonical_node_label(row['instance'], with_ip=True, raw_label=row.get('raw_instance')), axis=1)
                    # Convert to percentages and format for readability
                    display_output = display[['instance','host_cpu','host_mem','pod_cpu','pod_mem']].copy()
                    display_output['Host CPU %'] = (display_output['host_cpu'] * 100).round(1)
                    display_output['Host Mem %'] = (display_output['host_mem'] * 100).round(1)
                    display_output['Pod CPU %'] = (display_output['pod_cpu'] * 100).round(1)
                    display_output['Pod Mem %'] = (display_output['pod_mem'] * 100).round(1)
                    print(display_output[['instance', 'Host CPU %', 'Host Mem %', 'Pod CPU %', 'Pod Mem %']].to_string(index=False))
            except Exception as exc:
                print(f"[Watch #{idx+1}] Failed to score anomalies: {exc}")

        if idx < iterations - 1:
            time.sleep(interval_seconds)

# ----------------------------------------------------------------------
# 4. DISK FULL PREDICTION (7-day horizon)
# ----------------------------------------------------------------------
def detect_golden_anomaly_signals(hours=1):
    """
    SRE Golden Anomaly Detector - autonomous root-cause engine
    Returns clean DataFrame even when no signals found
    """
    queries = {
        "iowait_high":      'avg by (instance) (rate(node_cpu_seconds_total{mode="iowait"}[5m])) > 0.15',
        "inodes_critical":  'avg by (instance, mountpoint) (1 - node_filesystem_files_free / node_filesystem_files{mountpoint=~"/.*"}) > 0.90',
        "net_rx_drop":      'changes(node_network_receive_drop_total[5m]) > 10',
        "net_tx_saturated": 'sum by (instance) (avg_over_time(rate(node_network_transmit_bytes_total{device!="lo",device!~"veth.*|docker.*|br-.*"}[1m])[5m])) > 9e8',  # ~9 Gbit
        "tcp_retrans_high": 'avg by (instance) (rate(node_netstat_Tcp_RetransSegs[5m])) > 1000',
        "oom_kills":        'increase(node_vmstat_oom_kill[1h]) > 0',
        "fork_bomb":        'rate(node_fork_total[5m]) > 1000',
        "fd_leak":          'process_open_fds / process_max_fds > 0.90',
    }

    anomalies = []
    start = int((pd.Timestamp.now() - pd.Timedelta(hours=hours)).timestamp())
    end = int(pd.Timestamp.now().timestamp())

    for signal, query in queries.items():
        df = fetch_victoriametrics_metrics(query=query, start=start, end=end, step="1m")
        if df.empty or 'instance' not in df.columns:
            continue

        for inst in df['instance'].unique():
            node = canonical_node_label(inst, with_ip=True)
            severity = "CRITICAL" if signal in ["oom_kills", "inodes_critical", "fd_leak"] else "WARNING"
            anomalies.append({
                "node": node,
                "signal": signal.replace("_", " ").upper(),
                "severity": severity,
                "detected_at": pd.Timestamp.now().strftime("%H:%M")
            })

    # Handle empty anomalies list gracefully by returning empty DataFrame with proper schema
    if not anomalies:
        return pd.DataFrame(columns=["node", "signal", "severity", "detected_at"])

    return (pd.DataFrame(anomalies)
            .drop_duplicates()
            .sort_values("severity", ascending=False)
            .reset_index(drop=True))

# ----------------------------------------------------------------------
# 7. IO and NETWORK
# ----------------------------------------------------------------------
def _fetch_io_network_data(days_back=35):
    """
    Fetch and preprocess I/O and Network metrics data once for reuse.
    
    Args:
        days_back: Number of days of historical data to fetch (default: 35 to cover both crisis and ensemble needs)
    
    Returns:
        dict: Dictionary mapping signal names to preprocessed DataFrames
            {
                "DISK_IO_WAIT": DataFrame,
                "NET_TX_BW": DataFrame
            }
    """
    queries = {
        # Disk I/O Wait: rate over 1m to see bursts, then average over 5m to stabilize (per ML/QA recommendations)
        "DISK_IO_WAIT": 'avg by (instance) (avg_over_time(rate(node_cpu_seconds_total{mode="iowait"}[1m])[5m]) or avg_over_time(rate(node_disk_io_time_seconds_total[1m])[5m]))',
        # Network TX BW: sum by instance, exclude loopback/virtual interfaces, avg_over_time for smoothing
        "NET_TX_BW": 'sum by (instance) (avg_over_time(rate(node_network_transmit_bytes_total{device!="lo",device!~"veth.*|docker.*|br-.*"}[1m])[5m]))'
    }
    
    fetched_data = {}
    
    for name, query in queries.items():
        metric_name = _extract_metric_name(query)
        print(f"Fetching {name}...")
        # Operational Forecasting: Use 5m (300s) step per detailed SRE use case table
        # This matches the "Resource Contention" use case for I/O and Network metrics
        df_raw = fetch_victoriametrics_metrics(
            query=query,
            start=int((pd.Timestamp.now() - pd.Timedelta(days=days_back)).timestamp()),
            end=int(pd.Timestamp.now().timestamp()),
            step="5m"  # Operational Forecasting: 5m step per detailed SRE use case table
        )
        
        if df_raw.empty:
            log_verbose(f"  → No data for {name}")
            continue
        
        df = df_raw.copy()
        df['timestamp'] = pd.to_datetime(df['ts'], unit='s')
        
        # Apply alias resolution and canonicalization to match nodes correctly
        if 'instance' in df.columns:
            df['entity'] = df['instance'].map(lambda x: canonical_identity(str(x)))
            df['entity'] = df['entity'].map(lambda e: INSTANCE_ALIAS_MAP.get(e, e))
            df['entity'] = df['entity'].map(lambda e: canonical_identity(str(e)) if isinstance(e, str) else e)
        
        fetched_data[name] = df
    
    return fetched_data

def _process_single_node_io_crisis(inst, group, name, thresholds, units, test_days, horizon_days, 
                                    force_retrain, retrain_targets_set, retrain_all, retrain_targets_canon,
                                    manifest_snapshot, forecast_mode, dump_csv_dir, plot_dir, enable_plots, show_backtest,
                                    enable_forecast_plots=None, enable_backtest_plots=None):
    """
    Process a single node for I/O and Network crisis prediction.
    
    Process:
    - I/O wait time (DISK_IO_WAIT) and Network transmit bandwidth (NET_TX_BW) forecasting
    - Prophet-based crisis detection (predicts when metrics will exceed thresholds)
    - Hybrid ETA calculation (combines linear trend and Prophet predictions)
    - Model caching and selective retraining
    - Forecast and backtest plot generation
    
    Args:
        inst: Instance identifier (canonical or raw)
        group: DataFrame with time series data for the node/signal
        name: Signal name ('DISK_IO_WAIT' or 'NET_TX_BW')
        thresholds: Dictionary mapping signal names to threshold values
        units: Dictionary mapping signal names to unit types ('ratio' or 'bytes/sec')
        test_days: Number of days to use for backtesting (default: 7)
        horizon_days: Forecast horizon in days (default: 7)
        force_retrain: Boolean to force full model retraining
        retrain_targets_set: Set of node/signal keys to retrain
        retrain_all: Boolean indicating if all models should be retrained
        retrain_targets_canon: Dictionary mapping retrain targets to canonical identities
        manifest_snapshot: Dictionary of cached models (for parallel workers)
        forecast_mode: Boolean indicating forecast mode (minimal updates)
        dump_csv_dir: Optional directory to export training datasets
        plot_dir: Directory to save plot files
        enable_plots: Master flag to enable/disable plot generation
        show_backtest: Boolean to display backtest metrics
        enable_forecast_plots: Optional boolean to override forecast plot generation
        enable_backtest_plots: Optional boolean to override backtest plot generation
    
    Returns:
        dict: Contains 'result' (crisis info), 'key' (manifest key), 'model' (Prophet model),
              'needs_retrain' (boolean), or None if skipped
    
    Notes:
        - Uses manifest-based storage with '_backtest' suffix to avoid conflicts
        - Supports minimal updates in forecast mode (last 7 days only)
        - Generates both forecast and backtest plots when enabled
        - Thread-safe for parallel execution
        - Crisis severity: CRITICAL (<3 days), WARNING (3-7 days), SOON (7-30 days), OK (>30 days)
    """
    # Suppress warnings in parallel workers (must be done before any imports that generate warnings)
    import warnings
    import logging
    # Suppress ALL warnings by default in worker processes
    warnings.simplefilter("ignore")
    try:
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
    except:
        pass
    try:
        node = canonical_node_label(inst, with_ip=True)
        entity = canonical_identity(inst)
        ts = group.set_index('timestamp')['value'].sort_index()
        if len(ts) < 100:
            log_verbose(f"  Skipping {node} | {name}: insufficient data ({len(ts)} points, need 100+)")
            return None
        
        dump_label = f"io_crisis_{node}_{name}"
        
        # Train/test split
        test_cutoff = ts.index[-1] - pd.Timedelta(days=test_days)
        train = ts[ts.index <= test_cutoff]
        test = ts[ts.index > test_cutoff]
        
        if len(train) < 50 or len(test) < 10:
            log_verbose(f"  Skipping {node} | {name}: insufficient train/test data (train: {len(train)}, test: {len(test)}, need train>=50, test>=10)")
            return None
        
        current = ts.iloc[-1]
        threshold = thresholds[name]
        
        # Linear 7d burst
        train_last_7d = train.loc[train.index >= (train.index[-1] - pd.Timedelta(days=7))]
        trend_7d = train_last_7d.diff().mean() * 1440
        linear_eta = 9999.0
        if trend_7d > 0:
            remaining = threshold - current
            divisor = trend_7d / 100 if units[name] == "ratio" else trend_7d
            linear_eta_calc = remaining / divisor
            linear_eta = max(0.0, linear_eta_calc)
        
        # Prophet - use manifest (with _backtest suffix to avoid conflicts)
        key = f"{build_io_net_key(entity, name)}_backtest"
        
        # Determine if retraining is needed
        needs_retrain = force_retrain or retrain_all
        if not needs_retrain and retrain_targets_set:
            entity_match = entity in retrain_targets_set
            key_match = key in retrain_targets_set
            instance_canon = canonical_identity(inst)
            instance_match = instance_canon in retrain_targets_set
            node_base = node.split('(')[0].strip() if '(' in node else node
            node_base_canon = canonical_identity(node_base)
            node_match = node_base_canon in retrain_targets_set
            
            alias_match = False
            if not (entity_match or key_match or instance_match or node_match):
                for target, target_canon in retrain_targets_canon.items():
                    if target_canon == entity:
                        alias_match = True
                        break
                    alias_value = _identity_cache.get_instance_alias(target_canon)
                    if alias_value:
                        if canonical_identity(alias_value) == entity:
                            alias_match = True
                            break
                    if alias_match:
                        break
            
            needs_retrain = entity_match or key_match or instance_match or node_match or alias_match
        
        # Load or train model
        m = None
        model_updated = False
        
        if not needs_retrain and key in manifest_snapshot:
            m = manifest_snapshot[key].get('model')
            if m is not None and forecast_mode:
                recent_train = train.loc[train.index >= (train.index[-1] - pd.Timedelta(days=7))] if len(train) > 7*24*6 else train
                if len(recent_train) >= 50:
                    pdf = recent_train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
                    m_updated = Prophet(changepoint_prior_scale=0.2, daily_seasonality=True, 
                                      weekly_seasonality=True, n_changepoints=10)
                    if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
                        m_updated.add_seasonality(name='monthly', period=30.44, fourier_order=5)  # ~30.44 days = average month
                    m_updated.fit(pdf)
                    m = m_updated
                    model_updated = True
        
        if needs_retrain or key not in manifest_snapshot or m is None:
            if needs_retrain and key in manifest_snapshot:
                recent_train = train.loc[train.index >= (train.index[-1] - pd.Timedelta(days=7))] if len(train) > 7*24*6 else train
                pdf = recent_train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
                m = Prophet(changepoint_prior_scale=0.2, daily_seasonality=True, 
                           weekly_seasonality=True, n_changepoints=10)
                if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
                    m.add_seasonality(name='monthly', period=30.44, fourier_order=5)  # ~30.44 days = average month
                m.fit(pdf)
                model_updated = True
            else:
                pdf = train.reset_index().rename(columns={'timestamp': 'ds', 'value': 'y'})
                m = Prophet(changepoint_prior_scale=0.2, daily_seasonality=True, 
                           weekly_seasonality=True, n_changepoints=15)
                if has_sufficient_data_for_monthly_seasonality(pdf, min_days=30):
                    m.add_seasonality(name='monthly', period=30.44, fourier_order=5)  # ~30.44 days = average month
                m.fit(pdf)
                model_updated = True
        
        if m is None:
            return None
        
        # Forecast
        future = m.make_future_dataframe(periods=(test_days + horizon_days) * 1440, freq='min')
        forecast = m.predict(future)
        
        # Backtest - ensure proper alignment and data types
        test_forecast = forecast.set_index('ds').reindex(test.index, method='nearest')
        test_pred_series = test_forecast['yhat']
        
        # Initialize variables for later use
        test_final = None
        pred_final = None
        
        # Align indices and filter out NaN values
        aligned_test = test.align(test_pred_series, join='inner')[0]
        aligned_pred = test.align(test_pred_series, join='inner')[1]
        
        # Remove NaN values from both series
        valid_mask = ~(aligned_test.isna() | aligned_pred.isna())
        if valid_mask.sum() == 0:
            mae = np.nan
            rmse = np.nan
        else:
            test_valid = aligned_test[valid_mask]
            pred_valid = aligned_pred[valid_mask]
            
            # Ensure numeric types
            test_valid = pd.to_numeric(test_valid, errors='coerce')
            pred_valid = pd.to_numeric(pred_valid, errors='coerce')
            
            # Final NaN check after conversion
            final_valid_mask = ~(test_valid.isna() | pred_valid.isna())
            if final_valid_mask.sum() == 0:
                mae = np.nan
                rmse = np.nan
            else:
                test_final = test_valid[final_valid_mask]
                pred_final = pred_valid[final_valid_mask]
                
                # Calculate MAE and RMSE
                mae = mean_absolute_error(test_final, pred_final)
                rmse = np.sqrt(mean_squared_error(test_final, pred_final))
                
                # Validate results
                if pd.isna(mae) or np.isinf(mae):
                    mae = np.nan
                if pd.isna(rmse) or np.isinf(rmse):
                    rmse = np.nan
        
        # Prophet ETA
        future_pred = forecast[forecast['ds'] > ts.index[-1]]
        crisis = future_pred[future_pred['yhat'] >= threshold]
        prophet_eta = max(0.0, (crisis.iloc[0]['ds'] - pd.Timestamp.now()).total_seconds() / 86400) if not crisis.empty else 9999.0
        
        hybrid_eta = max(0.0, min(linear_eta, prophet_eta))
        
        severity = "CRITICAL" if hybrid_eta < 3 else "WARNING" if hybrid_eta < 7 else "SOON" if hybrid_eta < 30 else "OK"
        
        # Generate plots if requested (same logic as sequential path)
        # Save backtest plot if enable_backtest_plots is True, or if show_backtest is True, or if retraining
        if enable_backtest_plots is not None:
            should_save_backtest = enable_backtest_plots and enable_plots
        else:
            should_save_backtest = (needs_retrain or show_backtest) and enable_plots
        
        if should_save_backtest:
            try:
                from visualization.plot_generator import generate_crisis_backtest_plot, MATPLOTLIB_AVAILABLE
                from core.utils import sanitize_node_name, sanitize_signal_name
                if MATPLOTLIB_AVAILABLE:
                    test_cutoff = ts.index[-1] - pd.Timedelta(days=test_days)
                    safe_node = sanitize_node_name(node)
                    safe_name = sanitize_signal_name(name.lower())
                    plot_file = os.path.join(plot_dir, f"{safe_node}_{safe_name}_crisis_backtest.png")
                    generate_crisis_backtest_plot(
                        train=train,
                        test=test,
                        forecast=forecast,
                        threshold=threshold,
                        test_cutoff=test_cutoff,
                        node=node,
                        signal_name=name.replace('_', ' '),
                        mae=mae if not pd.isna(mae) else None,
                        rmse=rmse if not pd.isna(rmse) else None,
                        hybrid_eta=hybrid_eta,
                        severity=severity,
                        plot_file=plot_file
                    )
            except ImportError:
                log_verbose("Unified plot generator not available, skipping backtest plot", level=1)
        
        # Generate forecast plots in forecast mode OR in training mode (when enable_forecast_plots is True)
        if enable_forecast_plots is not None:
            # If enable_forecast_plots is explicitly set, use it (respect the explicit flag)
            should_save_forecast = enable_forecast_plots
        else:
            # Fallback to default logic if not explicitly set
            should_save_forecast = (forecast_mode and enable_plots) or (not forecast_mode and enable_plots and (needs_retrain or show_backtest))
        
        if should_save_forecast:
            try:
                from visualization.plot_generator import generate_crisis_forecast_plot, MATPLOTLIB_AVAILABLE
                from core.utils import sanitize_node_name, sanitize_signal_name
                if MATPLOTLIB_AVAILABLE:
                    historical = ts.loc[ts.index >= (ts.index[-1] - pd.Timedelta(hours=24))]
                    safe_node = sanitize_node_name(node)
                    safe_name = sanitize_signal_name(name.lower())
                    plot_file = os.path.join(plot_dir, f"{safe_node}_{safe_name}_crisis_forecast.png")
                    generate_crisis_forecast_plot(
                        historical=historical,
                        forecast=forecast,
                        threshold=threshold,
                        current_time=ts.index[-1],
                        current_value=current,
                        node=node,
                        signal_name=name.replace('_', ' '),
                        hybrid_eta=hybrid_eta,
                        severity=severity,
                        horizon_days=horizon_days,
                        plot_file=plot_file
                    )
            except ImportError:
                log_verbose("Unified plot generator not available, skipping forecast plot", level=1)
        
        # Build result
        result = {
            "node": node,
            "signal": name.replace("_", " "),
            "current": f"{current*100:.2f}%" if units[name] == "ratio" else f"{current/1e9:.2f} GB/s",
            "mae": round(mae, 6) if not pd.isna(mae) else np.nan,
            "hybrid_eta_days": round(hybrid_eta, 1),
            "severity": severity
        } if hybrid_eta < 30 else None
        
        # Build metrics for backtest display
        metrics = None
        if show_backtest or (needs_retrain and not forecast_mode):
            # Use unified MAPE and confidence calculation functions
            prophet_mape = np.nan
            prophet_conf = 10  # Default to lowest confidence
            
            if test_final is not None and pred_final is not None and len(test_final) > 0:
                # Use unified calculate_mape function from training.backtest
                if BACKTEST_FUNCTIONS_AVAILABLE and calculate_mape is not None:
                    prophet_mape = calculate_mape(test_final, pred_final)
                else:
                    # Fallback to local calculation
                    prophet_mape = np.nan
            
            # Calculate confidence using unified function (with signal name for context-aware thresholds)
            if BACKTEST_FUNCTIONS_AVAILABLE and calculate_model_confidence is not None:
                prophet_conf = calculate_model_confidence(mae, prophet_mape if not pd.isna(prophet_mape) else np.nan, signal_name=name)
            else:
                # Fallback to local calculation
                prophet_conf = 10
            
            # Calculate train/test split info
            train_pct = round(len(train) / (len(train) + len(test)) * 100)
            test_pct = 100 - train_pct
            
            metrics = {
                'mae': mae,
                'rmse': rmse,
                'mape': prophet_mape,
                'confidence': prophet_conf,
                'mae_prophet': mae,
                'mape_prophet': prophet_mape if prophet_mape is not None else np.nan,
                'confidence_prophet': prophet_conf,
                'split_info': {
                    'train_fraction': len(train) / (len(train) + len(test)),
                    'train_points': len(train),
                    'test_points': len(test),
                    'train_start': str(train.index[0]),
                    'train_end': str(train.index[-1]),
                    'test_start': str(test.index[0]),
                    'test_end': str(test.index[-1])
                }
            }
        
        # Return result with model update info and metrics
        return {
            'result': result,
            'key': key,
            'model': m if model_updated else None,
            'needs_retrain': needs_retrain,
            'metrics': metrics,
            'node': node,
            'signal': name.replace('_', ' ')
        }
    except Exception as e:
        log_verbose(f"  Error processing {inst}: {e}")
        return None

def predict_io_and_network_crisis_with_backtest(
    horizon_days: int = 7,
    test_days: int = 7,
    plot_dir: str | None = None,
    force_retrain: bool | None = None,
    manifest: dict | None = None,
    retrain_targets: set | None = None,
    show_backtest: bool = False,
    forecast_mode: bool = False,
    dump_csv_dir: str | None = None,
    enable_plots: bool = True,
    enable_forecast_plots: bool = None,
    enable_backtest_plots: bool = None,
    prefetched_data: dict | None = None
):
    """
    Predict I/O and Network crises using modular components.
    
    Uses:
    - models/io_network_processor.py for processing
    - execution/orchestrator.py for parallel processing (sequential = max_workers=1)
    - All modular algorithm and training components
    """
    """
    Predict I/O and Network crises with comprehensive backtesting and visualization.
    
    This function provides crisis detection for disk I/O wait time and network transmit
    bandwidth using Prophet-based forecasting. It predicts when metrics will exceed
    thresholds (30% iowait, 120 MB/s network) and calculates time-to-crisis (ETA).
    
    Features:
    - Manifest-based model storage: Single file storage for all node/signal combinations
    - Lazy model loading: Models are loaded from cache if available, trained only when missing
    - Selective retraining: Supports retraining specific nodes/signals without full retraining
    - Hybrid ETA calculation: Combines linear trend and Prophet predictions for accuracy
    - Comprehensive backtesting: MAE, RMSE, train/test split metrics
    - Plot generation: Forecast and backtest visualizations
    
    Args:
        horizon_days: Forecast horizon in days (default: 7)
        test_days: Number of days to use for backtesting (default: 7)
        plot_dir: Directory to save plot files (default: FORECAST_PLOTS_DIR)
        force_retrain: Boolean to force full model retraining (default: FORCE_TRAINING_RUN)
        manifest: Dictionary of cached models (loaded from io_net_models.pkl)
        retrain_targets: Set of node/signal keys to retrain (e.g., {'host02:DISK_IO_WAIT'})
        show_backtest: Boolean to display backtest metrics for all models
        forecast_mode: Boolean indicating forecast mode (minimal updates vs full training)
        dump_csv_dir: Optional directory to export training datasets for analysis
        enable_plots: Master flag to enable/disable plot generation
        enable_forecast_plots: Optional boolean to override forecast plot generation
        enable_backtest_plots: Optional boolean to override backtest plot generation
    
    Returns:
        tuple: (crisis_df, manifest, manifest_changed)
            - crisis_df: DataFrame of predicted crises (ETA < 30 days to threshold)
            - manifest: Updated model manifest dictionary
            - manifest_changed: Boolean indicating if manifest was modified
    
    Notes:
        - Supports parallel processing for large deployments (>10 nodes)
        - Uses optimized Prophet settings for faster training (n_changepoints=10)
        - Generates forecast and backtest plots when enabled
        - Crisis severity: CRITICAL (<3 days), WARNING (3-7 days), SOON (7-30 days), OK (>30 days)
    """
    # Import modular processors if available
    try:
        from models.io_network_processor import IONetworkCrisisProcessor
        from execution.orchestrator import process_items
        MODULAR_PROCESSORS_AVAILABLE = True
    except ImportError:
        MODULAR_PROCESSORS_AVAILABLE = False
        IONetworkCrisisProcessor = None
        process_items = None
    
    # Set defaults for plot flags if not provided
    # Only set defaults if explicitly None (not False) - False means explicitly disabled
    if enable_forecast_plots is None:
        enable_forecast_plots = enable_plots and (forecast_mode or (force_retrain if force_retrain is not None else FORCE_TRAINING_RUN))
    if enable_backtest_plots is None:
        enable_backtest_plots = enable_plots and (show_backtest or (force_retrain if force_retrain is not None else FORCE_TRAINING_RUN))
    
    if plot_dir is None:
        plot_dir = FORECAST_PLOTS_DIR
    os.makedirs(plot_dir, exist_ok=True)
    if force_retrain is None:
        force_retrain = FORCE_TRAINING_RUN
    manifest = manifest or {}
    retrain_targets = retrain_targets or set()
    manifest_changed = False
    results = []

    queries = {
        # Disk I/O Wait: rate over 1m to see bursts, then average over 5m to stabilize (per ML/QA recommendations)
        "DISK_IO_WAIT": 'avg by (instance) (avg_over_time(rate(node_cpu_seconds_total{mode="iowait"}[1m])[5m]) or avg_over_time(rate(node_disk_io_time_seconds_total[1m])[5m]))',
        # Network TX BW: sum by instance, exclude loopback/virtual interfaces, avg_over_time for smoothing
        "NET_TX_BW": 'sum by (instance) (avg_over_time(rate(node_network_transmit_bytes_total{device!="lo",device!~"veth.*|docker.*|br-.*"}[1m])[5m]))'
    }

    thresholds = {"DISK_IO_WAIT": 0.30, "NET_TX_BW": 9.5e8}
    units = {"DISK_IO_WAIT": "ratio", "NET_TX_BW": "bytes/sec"}

    for name, query in queries.items():
        # Use prefetched data if available, otherwise fetch
        if prefetched_data and name in prefetched_data:
            df = prefetched_data[name].copy()
            log_verbose(f"\nUsing prefetched data for {name}...")
        else:
            log_verbose(f"\nFetching {name}...")
            # Operational Forecasting: Use 5m (300s) step per detailed SRE use case table
            # OPTIMIZATION: Use reduced lookback in forecast mode (14 days instead of 30)
            # Only need recent data for minimal updates
            days_back = 14 if forecast_mode else 30
            df_raw = fetch_victoriametrics_metrics(
                query=query,
                start=int((pd.Timestamp.now() - pd.Timedelta(days=days_back)).timestamp()),
                end=int(pd.Timestamp.now().timestamp()),
                step="5m"  # Operational Forecasting: 5m step per detailed SRE use case table
            )

            if df_raw.empty:
                log_verbose(f"  → No data for {name}")
                continue

            df = df_raw.copy()
            df['timestamp'] = pd.to_datetime(df['ts'], unit='s')
            
            # Apply alias resolution and canonicalization to match nodes correctly
            # This ensures nodes with IP addresses (e.g., 192.168.10.81) are matched with DNS names (e.g., host01)
            if 'instance' in df.columns:
                # Add entity column with canonical identities for proper matching
                df['entity'] = df['instance'].map(lambda x: canonical_identity(str(x)))
                # Apply alias resolution: if entity has an alias, use the alias target
                df['entity'] = df['entity'].map(lambda e: INSTANCE_ALIAS_MAP.get(e, e))
                # Re-canonicalize after alias resolution
                df['entity'] = df['entity'].map(lambda e: canonical_identity(str(e)) if isinstance(e, str) else e)

        processed_nodes = 0
        # Pre-compute retrain matching logic once (outside loop) for performance
        # Only do expensive DNS lookups if retrain_targets is not empty
        retrain_targets_set = set(retrain_targets) if retrain_targets else set()
        has_retrain_targets = len(retrain_targets_set) > 0
        retrain_all = '__RETRAIN_ALL__' in retrain_targets_set if has_retrain_targets else False
        
        # Pre-compute canonical identities for retrain targets (avoid repeated canonicalization)
        retrain_targets_canon = {}
        if has_retrain_targets and not retrain_all:
            for target in retrain_targets_set:
                if '|' not in target and '_' not in target:  # Only node names, not keys
                    retrain_targets_canon[target] = canonical_identity(target)
        
        # Progress reporting for large node counts (reduces perceived slowness)
        # Group by entity (canonical identity) instead of instance to handle IP vs DNS name differences
        group_by_col = 'entity' if 'entity' in df.columns else 'instance'
        node_groups = list(df.groupby(group_by_col))
        total_nodes = len(node_groups)
        show_progress = total_nodes > 20
        # Always use Parallel() - n_workers=1 for sequential, >1 for parallel
        # If --parallel flag is set, use MAX_WORKER_THREADS (respects CLI override)
        # Otherwise, auto-parallelize if enough items (>10) and MAX_WORKER_THREADS > 1
        # Access module-level variables directly
        # When run as script, __name__ is '__main__', so check both __main__ and metrics
        import sys
        module = sys.modules.get('__main__') or sys.modules.get(__name__) or sys.modules.get('metrics')
        if module:
            cli_override = getattr(module, 'CLI_PARALLEL_OVERRIDE', None)
            max_workers = getattr(module, 'MAX_WORKER_THREADS', MAX_WORKER_THREADS)
        else:
            cli_override = CLI_PARALLEL_OVERRIDE
            max_workers = MAX_WORKER_THREADS
        
        if cli_override is not None:
            # Explicit --parallel flag: use specified workers
            n_workers = min(total_nodes, max_workers)
        elif total_nodes > 10 and max_workers > 1:
            # Auto-parallelize if enough items
            n_workers = min(total_nodes, max_workers)
        else:
            # Sequential mode (n_workers=1, still uses Parallel())
            n_workers = 1
        use_parallel = n_workers > 1
        
        if show_progress or use_parallel or total_nodes > 5:
            if use_parallel:
                print(f"  Processing {total_nodes} nodes for {name} in PARALLEL mode:")
                print(f"    ├─ Available workers: {max_workers}")
                print(f"    ├─ Workers used: {n_workers} (min({total_nodes}, {max_workers}))")
                print(f"    └─ Expected speedup: ~{n_workers}x (vs sequential)")
            else:
                print(f"  Processing {total_nodes} nodes for {name} in SEQUENTIAL mode:")
                print(f"    ├─ Available workers: {max_workers}")
                if cli_override is not None:
                    reason = f'Using {n_workers} worker(s) (--parallel override)'
                elif total_nodes <= 10:
                    reason = 'Too few items (<10)'
                else:
                    reason = 'Single worker only (MAX_WORKER_THREADS=1)'
                print(f"    ├─ Reason: {reason}")
                print(f"    └─ Workers used: {n_workers}")
        
        # Use modular processor and orchestrator if available
        if MODULAR_PROCESSORS_AVAILABLE and IONetworkCrisisProcessor is not None and process_items is not None:
            # Create processor instance
            processor = IONetworkCrisisProcessor(
                thresholds=thresholds,
                units=units,
                test_days=test_days,
                horizon_days=horizon_days,
                plot_dir=plot_dir,
                manifest=manifest,
                retrain_targets=retrain_targets_set,
                forecast_mode=forecast_mode,
                force_retrain=force_retrain,
                retrain_all=retrain_all,
                enable_plots=enable_plots,
                show_backtest=show_backtest,
                dump_csv_dir=dump_csv_dir,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
            
            # Prepare items: (inst, group, name) tuples
            items = [
                (
                    group['instance'].iloc[0] if 'instance' in group.columns else inst,
                    group,
                    name
                )
                for inst, group in node_groups
            ]
            
            # Create orchestrator
            # Process items (sequential = max_workers=1, parallel = max_workers>1)
            processed_results = process_items(
                items=items,
                processor_func=lambda item: processor.process(item, mode='training' if not forecast_mode else 'forecast'),
                max_workers=n_workers
            )
            
            # Process results and collect metrics for display
            backtest_metrics_list = []
            processed_count = 0  # Count of successfully processed items
            for idx, result_wrapper in enumerate(processed_results):
                if not result_wrapper.get('success', False):
                    # Log failed items for debugging
                    if result_wrapper.get('error'):
                        log_verbose(f"  ✗ Failed: {result_wrapper.get('error')}", level=2)
                    continue
                
                proc_result = result_wrapper.get('result')
                if proc_result is None:
                    # This was a validation failure - skip it
                    continue
                
                # Count as processed if we got a result dict (even if result['result'] is None)
                processed_count += 1
                
                # Only add to results if we have actual crisis data
                if proc_result.get('result'):
                    results.append(proc_result['result'])
                
                # Update manifest
                # In forecast mode, do NOT update manifest (only use cached models for predictions)
                # Model persistence is handled by --delta-training command
                if not forecast_mode and proc_result.get('model') is not None:
                    key = proc_result['key']
                    # Preserve existing manifest entry and update it
                    if key not in manifest:
                        manifest[key] = {}
                    manifest[key]['model'] = proc_result['model']
                    # Preserve/update last_update timestamp if present in proc_result
                    if 'last_update' in proc_result:
                        manifest[key]['last_update'] = proc_result['last_update']
                    manifest_changed = True
                
                # Note: Backtest metrics are displayed by _format_result in the processor
                # No need to collect and display them again here (would cause duplicates)
                
                if show_progress and (idx + 1) % 10 == 0:
                    print(f"    → Progress: {idx + 1}/{total_nodes} nodes processed...", end='\r')
            
            if use_parallel:
                print()  # New line after progress indicator
            # Use the count we tracked during processing
            processed_nodes = processed_count
            skipped_nodes = total_nodes - len([r for r in processed_results if r.get('success')])
            if skipped_nodes > 0 and use_parallel:
                print(f"    ⚠ Note: {skipped_nodes} node(s) skipped due to insufficient data (use -v for details)")
            if use_parallel:
                print(f"    ✓ {'Parallel' if use_parallel else 'Sequential'} execution complete: {processed_count}/{total_nodes} nodes processed successfully")
        else:
            # Fallback to old code if modular components not available
            log_verbose("  WARNING: Modular components not available, using fallback implementation")
            # This fallback should rarely be needed - keeping minimal for compatibility
            if use_parallel:
                print(f"    → Starting parallel execution with {n_workers} workers...")
                manifest_snapshot = manifest.copy()
                processed_results = Parallel(n_jobs=n_workers, verbose=0)(
                    delayed(_process_single_node_io_crisis)(
                        group['instance'].iloc[0] if 'instance' in group.columns else inst,
                        group, name, thresholds, units, test_days, horizon_days,
                        force_retrain, retrain_targets_set, retrain_all, retrain_targets_canon,
                        manifest_snapshot, forecast_mode, dump_csv_dir, plot_dir, enable_plots, show_backtest,
                        enable_forecast_plots, enable_backtest_plots
                    )
                    for inst, group in node_groups
                )
                
                for proc_result in processed_results:
                    if proc_result is None:
                        continue
                    if proc_result.get('result'):
                        results.append(proc_result['result'])
                    if proc_result.get('model') is not None:
                        manifest[proc_result['key']] = {'model': proc_result['model']}
                        manifest_changed = True
                    processed_nodes += 1
            else:
                # Modular components should always be available - if not, there's an import error
                error_msg = (
                    "ERROR: Modular components (IONetworkCrisisProcessor, process_items) not available.\n"
                    "This should not happen - please check:\n"
                    "1. All modules are in the correct location\n"
                    "2. Python path includes modular-metrics-ai directory\n"
                    "3. No import errors in models/io_network_processor.py or execution/orchestrator.py\n"
                    f"Import error details should be above this message."
                )
                print(error_msg)
                raise ImportError("Modular components required but not available. Please fix imports.")
        
        # Summary for this signal
        summary = [r for r in results if r.get('signal') == name.replace("_", " ")]
        print(f"{name}: processed {processed_nodes}/{total_nodes} nodes, crises <30d: {len(summary)}")

    results_df = pd.DataFrame(results) if results else pd.DataFrame(columns=["node","signal","current","mae","hybrid_eta_days","severity"])
    return results_df, manifest, manifest_changed

# ----------------------------------------------------------------------
# 8. I/O AND NETWORK ENSEMBLE FORECASTING
# ----------------------------------------------------------------------
def format_anomaly_description(node, signal, current_val, current_str, mae_ensemble, score, severity, deviation_pct, unit):
    """Create human-readable description of an anomaly."""
    signal_lower = signal.lower()
    
    # Determine what the signal measures
    if "disk io wait" in signal_lower or "iowait" in signal_lower:
        signal_name = "Disk I/O Wait"
        what_it_means = "how much time the CPU spends waiting for disk operations"
        impact = "High I/O wait means the system is waiting for storage, causing slowdowns"
    elif "net tx" in signal_lower or "network" in signal_lower:
        signal_name = "Network Transmit"
        what_it_means = "outgoing network bandwidth"
        impact = "Network issues can cause slow data transfers and connectivity problems"
    else:
        signal_name = signal
        what_it_means = "system performance metric"
        impact = "Anomalies indicate unexpected behavior"
    
    # Interpret the severity and score
    if severity == "CRITICAL":
        urgency = "⚠️  URGENT: Requires immediate attention"
    elif severity == "WARNING":
        urgency = "⚠️  Monitor closely"
    else:
        urgency = "ℹ️  Informational - keep an eye on it"
    
    # Interpret deviation
    if deviation_pct > 50:
        deviation_desc = f"significantly different ({deviation_pct:.1f}% off from expected)"
    elif deviation_pct > 20:
        deviation_desc = f"noticeably different ({deviation_pct:.1f}% off from expected)"
    else:
        deviation_desc = f"slightly different ({deviation_pct:.1f}% off from expected)"
    
    # Interpret MAE
    if unit == "ratio":
        if mae_ensemble > 0.05:
            mae_desc = "Model is struggling to predict this pattern accurately"
        elif mae_ensemble > 0.01:
            mae_desc = "Model has moderate prediction accuracy"
        else:
            mae_desc = "Model predictions are fairly accurate"
    else:  # bytes/sec
        threshold = 120_000_000 * 0.10  # 10% of network threshold
        if mae_ensemble > threshold:
            mae_desc = "Model is struggling to predict this pattern accurately"
        elif mae_ensemble > threshold * 0.5:
            mae_desc = "Model has moderate prediction accuracy"
        else:
            mae_desc = "Model predictions are fairly accurate"
    
    # Build the description
    description = (
        f"{urgency}\n"
        f"  • Node: {node}\n"
        f"  • Metric: {signal_name} ({what_it_means})\n"
        f"  • Current Value: {current_str}\n"
        f"  • What's Wrong: The actual value is {deviation_desc}\n"
        f"  • Prediction Quality: {mae_desc}\n"
        f"  • Impact: {impact}"
    )
    
    return description

def _process_single_node_io_ensemble(instance, group, res, test_days, horizon_days, force_retrain, retrain_targets_set,
                                     retrain_all, retrain_targets_canon, manifest_snapshot, forecast_mode,
                                     dump_csv_dir, plot_dir, enable_plots, show_backtest,
                                     enable_forecast_plots=None, enable_backtest_plots=None,
                                     df_host_cpu=None, df_host_mem=None, df_pod_cpu=None, df_pod_mem=None,
                                     io_net_dataframes=None):
    """
    Process a single node for I/O and Network ensemble forecasting and anomaly detection.
    
    Process:
    - Full ensemble forecasting (Prophet + ARIMA + LSTM) for DISK_IO_WAIT and NET_TX_BW
    - Crisis detection (predicts when metrics will exceed thresholds)
    - Anomaly detection (statistical deviation analysis)
    - Comprehensive backtesting with MAE, MAPE, and confidence levels
    - Model caching and selective retraining
    - Forecast and backtest plot generation
    
    Args:
        instance: Instance identifier (canonical or raw)
        group: DataFrame with time series data for the node/signal
        res: Resource configuration dict with name, query, threshold, unit
        test_days: Number of days to use for backtesting (default: 7)
        horizon_days: Forecast horizon in days (default: 7)
        force_retrain: Boolean to force full model retraining
        retrain_targets_set: Set of node/signal keys to retrain
        retrain_all: Boolean indicating if all models should be retrained
        retrain_targets_canon: Dictionary mapping retrain targets to canonical identities
        manifest_snapshot: Dictionary of cached models (for parallel workers)
        forecast_mode: Boolean indicating forecast mode (minimal updates)
        dump_csv_dir: Optional directory to export training datasets
        plot_dir: Directory to save plot files
        enable_plots: Master flag to enable/disable plot generation
        show_backtest: Boolean to display backtest metrics
        enable_forecast_plots: Optional boolean to override forecast plot generation
        enable_backtest_plots: Optional boolean to override backtest plot generation
    
    Returns:
        dict: Contains 'crisis_result' (crisis info), 'anomaly_result' (anomaly info),
              'backtest_metrics' (MAE, MAPE, confidence), 'retrained_node' (node identifier),
              'key' (manifest key), 'model' (ensemble model), 'needs_retrain' (boolean),
              or None if skipped
    
    Notes:
        - Uses manifest-based storage for efficient model caching
        - Supports minimal updates in forecast mode (last 7 days only)
        - Generates both forecast and backtest plots when enabled
        - Thread-safe for parallel execution
        - Ensemble prediction is simple average of Prophet, ARIMA, and LSTM
    """
    # Suppress warnings in parallel workers (must be done before any imports that generate warnings)
    import warnings
    import logging
    # Suppress ALL warnings by default in worker processes
    warnings.simplefilter("ignore")
    try:
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
    except:
        pass
    try:
        node = canonical_node_label(instance, with_ip=True)
        entity = canonical_identity(instance)
        ts = group.set_index('timestamp')['value'].sort_index()
        if len(ts) < 200:
            log_verbose(f"  Skipping {node} | {res['name']}: insufficient data ({len(ts)} points, need 200+)")
            return None
        
        cutoff = ts.index[-1] - pd.Timedelta(days=test_days)
        train_raw = ts[ts.index <= cutoff]
        if len(train_raw) < 100:
            log_verbose(f"  Skipping {node} | {res['name']}: insufficient training data ({len(train_raw)} points, need 100+)")
            return None
        
        current = ts.iloc[-1]
        train_df = train_raw.reset_index()
        train_df.columns = ['timestamp', 'value']
        
        # Extract Host/Pod metrics for this node/entity to use as features
        entity_col_h = 'entity' if df_host_cpu is not None and 'entity' in df_host_cpu.columns else 'instance'
        entity_col_p = 'entity' if df_pod_cpu is not None and 'entity' in df_pod_cpu.columns else 'instance'
        
        df_host_cpu_node = None
        df_host_mem_node = None
        df_pod_cpu_node = None
        df_pod_mem_node = None
        
        if df_host_cpu is not None:
            host_cpu_filtered = df_host_cpu[df_host_cpu[entity_col_h].apply(canonical_identity) == entity]
            if not host_cpu_filtered.empty:
                df_host_cpu_node = host_cpu_filtered[['timestamp', 'value']].copy()
                df_host_cpu_node.columns = ['timestamp', 'host_cpu']
        
        if df_host_mem is not None:
            host_mem_filtered = df_host_mem[df_host_mem[entity_col_h].apply(canonical_identity) == entity]
            if not host_mem_filtered.empty:
                df_host_mem_node = host_mem_filtered[['timestamp', 'value']].copy()
                df_host_mem_node.columns = ['timestamp', 'host_mem']
        
        if df_pod_cpu is not None:
            pod_cpu_filtered = df_pod_cpu[df_pod_cpu[entity_col_p].apply(canonical_identity) == entity]
            if not pod_cpu_filtered.empty:
                df_pod_cpu_node = pod_cpu_filtered[['timestamp', 'value']].copy()
                df_pod_cpu_node.columns = ['timestamp', 'pod_cpu']
        
        if df_pod_mem is not None:
            pod_mem_filtered = df_pod_mem[df_pod_mem[entity_col_p].apply(canonical_identity) == entity]
            if not pod_mem_filtered.empty:
                df_pod_mem_node = pod_mem_filtered[['timestamp', 'value']].copy()
                df_pod_mem_node.columns = ['timestamp', 'pod_mem']
        
        # Extract BOTH I/O/Network metrics for this node/entity to use as features
        # We extract both, and build_ensemble_forecast_model will exclude the target metric automatically
        # This allows the model to learn cross-correlations between ALL metrics
        df_disk_io_wait_node = None
        df_net_tx_bw_node = None
        
        # Extract BOTH metrics - the model will exclude the one we're predicting
        if io_net_dataframes:
            entity_col_io = 'entity' if 'entity' in list(io_net_dataframes.values())[0].columns else 'instance'
            
            # Always extract DISK_IO_WAIT if available (will be excluded if it's the target)
            if 'DISK_IO_WAIT' in io_net_dataframes:
                disk_io_filtered = io_net_dataframes['DISK_IO_WAIT'][io_net_dataframes['DISK_IO_WAIT'][entity_col_io].apply(canonical_identity) == entity]
                if not disk_io_filtered.empty:
                    df_disk_io_wait_node = disk_io_filtered[['timestamp', 'value']].copy()
                    df_disk_io_wait_node.columns = ['timestamp', 'disk_io_wait']
            
            # Always extract NET_TX_BW if available (will be excluded if it's the target)
            if 'NET_TX_BW' in io_net_dataframes:
                net_tx_filtered = io_net_dataframes['NET_TX_BW'][io_net_dataframes['NET_TX_BW'][entity_col_io].apply(canonical_identity) == entity]
                if not net_tx_filtered.empty:
                    df_net_tx_bw_node = net_tx_filtered[['timestamp', 'value']].copy()
                    df_net_tx_bw_node.columns = ['timestamp', 'net_tx_bw']
        
        key = f"{build_io_net_key(entity, res['name'])}_ensemble"
        log_debug(f"  Running ensemble forecast for {node} | {res['name']} ({len(train_df)} points)...", level=2)
        
        # ———— RETRAIN MATCHING LOGIC ————
        # Check if retraining is needed - match against entity, key, or any aliases
        needs_retrain = force_retrain or retrain_all
        if not needs_retrain and retrain_targets_set:
            entity_match = entity in retrain_targets_set
            key_match = key in retrain_targets_set
            instance_canon = canonical_identity(instance)
            instance_match = instance_canon in retrain_targets_set
            node_base = node.split('(')[0].strip() if '(' in node else node
            node_base_canon = canonical_identity(node_base)
            node_match = node_base_canon in retrain_targets_set
            alias_match = False
            if not (entity_match or key_match or instance_match or node_match):
                for target, target_canon in retrain_targets_canon.items():
                    if target_canon == entity:
                        alias_match = True
                        break
            needs_retrain = entity_match or key_match or instance_match or node_match or alias_match
        
        retrained_node = None
        if needs_retrain:
            retrained_node = f"{node} ({entity})"
            log_debug(f"   Retraining requested for {node} | {res['name']} (entity: {entity})", level=2)
        
        # ———— MODEL CACHING AND TRAINING ————
        forecast_result = None
        manifest_key_updated = False
        
        if not needs_retrain and key in manifest_snapshot:
            forecast_result = manifest_snapshot[key].get('model')
            if forecast_result is not None:
                log_debug(f"   Loaded ENSEMBLE model from manifest: {key}", level=2)
                # MINIMAL UPDATE: Use recent data only (last 7 days) for forecast mode only
                if forecast_mode:
                    train_df_sorted = train_df.sort_values('timestamp')
                    cutoff_time = train_df_sorted['timestamp'].max() - pd.Timedelta(days=7)
                    recent_train_df = train_df_sorted[train_df_sorted['timestamp'] >= cutoff_time]
                    if len(recent_train_df) < 50:
                        recent_train_df = train_df_sorted.tail(min(len(train_df_sorted), 7*24*6))
                    # Determine plot flags based on enable_forecast_plots and enable_backtest_plots
                    should_save_forecast = enable_forecast_plots if enable_forecast_plots is not None else (enable_plots if forecast_mode else False)
                    should_save_backtest = enable_backtest_plots if enable_backtest_plots is not None else False
                    forecast_result = build_ensemble_forecast_model(
                        df_cpu=recent_train_df,
                        df_mem=None,
                        horizon_min=int(horizon_days * 24 * 60),
                        model_path=None,
                        context={'node': node, 'signal': res['name']},
                        save_forecast_plot=should_save_forecast,
                        save_backtest_plot=should_save_backtest,
                        print_backtest_metrics=False,  # Suppress immediate printing - will be grouped at end
                        dump_csv_dir=dump_csv_dir,
                        enable_plots=should_save_forecast or should_save_backtest,
                        df_host_cpu=df_host_cpu_node,
                        df_host_mem=df_host_mem_node,
                        df_pod_cpu=df_pod_cpu_node,
                        df_pod_mem=df_pod_mem_node,
                        df_disk_io_wait=df_disk_io_wait_node,
                        df_net_tx_bw=df_net_tx_bw_node
                    )
                    if forecast_result is not None:
                        manifest_key_updated = True
                        log_debug(f"   Minimal update applied (recent 7 days): {key}", level=2)
                # If show_backtest is true, compute metrics even for cached models
                if show_backtest:
                    has_metrics = isinstance(forecast_result, tuple) and len(forecast_result) >= 3
                    if not has_metrics:
                        log_verbose(f"   Computing backtest metrics for cached model (display only, not saving)...")
                        # Determine plot flags based on enable_forecast_plots and enable_backtest_plots
                        should_save_forecast = enable_forecast_plots if enable_forecast_plots is not None else False
                        should_save_backtest = enable_backtest_plots if enable_backtest_plots is not None else (enable_plots and show_backtest)
                        forecast_result = build_ensemble_forecast_model(
                            df_cpu=train_df,
                            df_mem=None,
                            horizon_min=int(horizon_days * 24 * 60),
                            model_path=None,
                            context={'node': node, 'signal': res['name']},
                            save_forecast_plot=should_save_forecast,
                            save_backtest_plot=should_save_backtest,
                            print_backtest_metrics=False,  # Suppress immediate printing - will be grouped at end
                            save_model=False,
                            dump_csv_dir=dump_csv_dir,
                            enable_plots=should_save_forecast or should_save_backtest
                        )
            else:
                needs_retrain = True
        
        if needs_retrain or key not in manifest_snapshot:
            if key in manifest_snapshot:
                log_debug(f"   Retraining cached model → MINIMAL UPDATE (recent 7 days)...", level=2)
                train_df_sorted = train_df.sort_values('timestamp')
                cutoff_time = train_df_sorted['timestamp'].max() - pd.Timedelta(days=7)
                recent_train_df = train_df_sorted[train_df_sorted['timestamp'] >= cutoff_time]
                if len(recent_train_df) < 50:
                    recent_train_df = train_df_sorted.tail(min(len(train_df_sorted), 7*24*6))
                # Determine plot flags based on enable_forecast_plots and enable_backtest_plots
                should_save_forecast = enable_forecast_plots if enable_forecast_plots is not None else enable_plots
                should_save_backtest = enable_backtest_plots if enable_backtest_plots is not None else (enable_plots and show_backtest)
                forecast_result = build_ensemble_forecast_model(
                    df_cpu=recent_train_df,
                    df_mem=None,
                        horizon_min=int(horizon_days * 24 * 60),
                    model_path=None,
                    context={'node': node, 'signal': res['name']},
                    save_forecast_plot=should_save_forecast,
                    save_backtest_plot=should_save_backtest,
                    print_backtest_metrics=False,  # Suppress immediate printing - will be grouped at end
                    dump_csv_dir=dump_csv_dir,
                    enable_plots=should_save_forecast or should_save_backtest
                )
            else:
                log_debug(f"   No cached model → FULL TRAINING...", level=2)
                # Determine plot flags based on enable_forecast_plots and enable_backtest_plots
                should_save_forecast = enable_forecast_plots if enable_forecast_plots is not None else enable_plots
                should_save_backtest = enable_backtest_plots if enable_backtest_plots is not None else (enable_plots and show_backtest)
                forecast_result = build_ensemble_forecast_model(
                    df_cpu=train_df,
                    df_mem=None,
                        horizon_min=int(horizon_days * 24 * 60),
                    model_path=None,
                    context={'node': node, 'signal': res['name']},
                    save_forecast_plot=should_save_forecast,
                    save_backtest_plot=should_save_backtest,
                    enable_plots=should_save_forecast or should_save_backtest,
                    print_backtest_metrics=False,  # Suppress immediate printing - will be grouped at end
                    dump_csv_dir=dump_csv_dir
                )
            if forecast_result is not None:
                manifest_key_updated = True
                log_debug(f"   Saved ENSEMBLE to manifest → {key}", level=2)
        
        if forecast_result is None:
            return None
        
        # ———— SAFE UNPACK ————
        if isinstance(forecast_result, tuple):
            if len(forecast_result) == 3:
                _, forecast_df, metrics = forecast_result
            else:
                _, forecast_df = forecast_result
                metrics = {"mae_ensemble": 0.0}
        else:
            log_verbose(f"   Warning: unexpected forecast_result type for {key}, skipping")
            return None
        
        # Ensure features_used is in metrics (extract from available feature dataframes)
        # Exclude the target metric from features (we're predicting it, not using it as a feature)
        if 'features_used' not in metrics or not metrics.get('features_used'):
            features_list = []
            if df_host_cpu_node is not None:
                features_list.append('host_cpu')
            if df_host_mem_node is not None:
                features_list.append('host_mem')
            if df_pod_cpu_node is not None:
                features_list.append('pod_cpu')
            if df_pod_mem_node is not None:
                features_list.append('pod_mem')
            # Only include I/O/Network metrics if they're NOT the target we're predicting
            if df_disk_io_wait_node is not None and res['name'] != 'DISK_IO_WAIT':
                features_list.append('disk_io_wait')
            if df_net_tx_bw_node is not None and res['name'] != 'NET_TX_BW':
                features_list.append('net_tx_bw')
            metrics['features_used'] = features_list
        
        # ———— CRISIS DETECTION ————
        future_threshold = forecast_df[forecast_df['yhat'] >= res["threshold"]]
        eta_days = 9999.0
        if not future_threshold.empty:
            eta_days_calc = (future_threshold.iloc[0]['ds'] - pd.Timestamp.now()).total_seconds() / 86400
            eta_days = max(0.0, eta_days_calc)
        
        log_debug(f"  Done → ETA: {eta_days:.1f} days | MAE: {metrics['mae_ensemble']:.6f}", level=2)
        
        crisis_result = None
        if eta_days < 30:
            severity = "CRITICAL" if eta_days < 3 else "WARNING" if eta_days < 7 else "SOON"
            
            # ———— CORRELATION-BASED ROOT CAUSE ANALYSIS ————
            # Calculate residuals (actual y - predicted yhat) for the last 24 hours
            correlation_insights = []
            root_cause_features = []
            
            try:
                # Get last 24 hours of data
                recent_window = pd.Timedelta(hours=24)
                now = pd.Timestamp.now()
                recent_start = now - recent_window
                
                # Get actual values from time series (last 24 hours)
                recent_actual = ts[ts.index >= recent_start].sort_index()
                
                # Get forecast values for the same period (past forecasts, not future)
                forecast_df_sorted = forecast_df.sort_values('ds')
                recent_forecast = forecast_df_sorted[
                    (forecast_df_sorted['ds'] >= recent_start) & 
                    (forecast_df_sorted['ds'] <= now)
                ].set_index('ds')['yhat'].sort_index()
                
                # Calculate residuals (actual - predicted)
                if len(recent_actual) >= 6 and len(recent_forecast) >= 6:
                    # Align timestamps for correlation
                    common_timestamps = recent_actual.index.intersection(recent_forecast.index)
                    if len(common_timestamps) >= 6:
                        residuals = recent_actual.loc[common_timestamps] - recent_forecast.loc[common_timestamps]
                        
                        # Prepare feature dataframes for correlation (last 24 hours)
                        feature_data = {}
                        feature_names = []
                        
                        # Collect available features
                        if df_host_cpu_node is not None and not df_host_cpu_node.empty:
                            df_feat = df_host_cpu_node[df_host_cpu_node['timestamp'] >= recent_start].copy()
                            if not df_feat.empty:
                                feat_ts = df_feat.set_index('timestamp')['value'].sort_index()
                                common_ts = feat_ts.index.intersection(common_timestamps)
                                if len(common_ts) >= 6:
                                    feature_data['host_cpu'] = feat_ts.loc[common_ts]
                                    feature_names.append('host_cpu')
                        
                        if df_host_mem_node is not None and not df_host_mem_node.empty:
                            df_feat = df_host_mem_node[df_host_mem_node['timestamp'] >= recent_start].copy()
                            if not df_feat.empty:
                                feat_ts = df_feat.set_index('timestamp')['value'].sort_index()
                                common_ts = feat_ts.index.intersection(common_timestamps)
                                if len(common_ts) >= 6:
                                    feature_data['host_mem'] = feat_ts.loc[common_ts]
                                    feature_names.append('host_mem')
                        
                        if df_pod_cpu_node is not None and not df_pod_cpu_node.empty:
                            df_feat = df_pod_cpu_node[df_pod_cpu_node['timestamp'] >= recent_start].copy()
                            if not df_feat.empty:
                                feat_ts = df_feat.set_index('timestamp')['value'].sort_index()
                                common_ts = feat_ts.index.intersection(common_timestamps)
                                if len(common_ts) >= 6:
                                    feature_data['pod_cpu'] = feat_ts.loc[common_ts]
                                    feature_names.append('pod_cpu')
                        
                        if df_pod_mem_node is not None and not df_pod_mem_node.empty:
                            df_feat = df_pod_mem_node[df_pod_mem_node['timestamp'] >= recent_start].copy()
                            if not df_feat.empty:
                                feat_ts = df_feat.set_index('timestamp')['value'].sort_index()
                                common_ts = feat_ts.index.intersection(common_timestamps)
                                if len(common_ts) >= 6:
                                    feature_data['pod_mem'] = feat_ts.loc[common_ts]
                                    feature_names.append('pod_mem')
                        
                        # Only include I/O/Network metrics if they're NOT the target we're predicting
                        if df_disk_io_wait_node is not None and res['name'] != 'DISK_IO_WAIT' and not df_disk_io_wait_node.empty:
                            df_feat = df_disk_io_wait_node[df_disk_io_wait_node['timestamp'] >= recent_start].copy()
                            if not df_feat.empty:
                                feat_ts = df_feat.set_index('timestamp')['value'].sort_index()
                                common_ts = feat_ts.index.intersection(common_timestamps)
                                if len(common_ts) >= 6:
                                    feature_data['disk_io_wait'] = feat_ts.loc[common_ts]
                                    feature_names.append('disk_io_wait')
                        
                        if df_net_tx_bw_node is not None and res['name'] != 'NET_TX_BW' and not df_net_tx_bw_node.empty:
                            df_feat = df_net_tx_bw_node[df_net_tx_bw_node['timestamp'] >= recent_start].copy()
                            if not df_feat.empty:
                                feat_ts = df_feat.set_index('timestamp')['value'].sort_index()
                                common_ts = feat_ts.index.intersection(common_timestamps)
                                if len(common_ts) >= 6:
                                    feature_data['net_tx_bw'] = feat_ts.loc[common_ts]
                                    feature_names.append('net_tx_bw')
                        
                        # Calculate correlations between residuals and features
                        correlations = {}
                        for feat_name in feature_names:
                            if feat_name in feature_data:
                                try:
                                    # Align residuals and feature data
                                    aligned_residuals = residuals.loc[common_timestamps]
                                    aligned_feature = feature_data[feat_name].loc[common_timestamps]
                                    
                                    # Calculate correlation
                                    corr = aligned_residuals.corr(aligned_feature)
                                    if not pd.isna(corr):
                                        correlations[feat_name] = corr
                                except Exception as e:
                                    log_debug(f"  Correlation calculation failed for {feat_name}: {e}", level=2)
                                    continue
                        
                        # Find top 2 features with strongest correlation (highest absolute value)
                        if correlations:
                            sorted_correlations = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
                            top_2_features = sorted_correlations[:2]
                            
                            for feat_name, corr_value in top_2_features:
                                direction = "positive" if corr_value > 0 else "negative"
                                corr_pct = abs(corr_value) * 100
                                feat_display = feat_name.replace('_', ' ').title()
                                correlation_insights.append(f"{feat_display}: {corr_pct:.1f}% correlation ({direction})")
                                root_cause_features.append(feat_name)
                            
                            log_debug(f"  Root cause analysis: Top correlated features: {[f[0] for f in top_2_features]}", level=2)
            except Exception as e:
                log_debug(f"  Correlation-based root cause analysis failed: {e}", level=2)
            
            crisis_result = {
                "node": node,
                "signal": res["name"].replace("_", " "),
                "current": f"{current*100:.2f}%" if res["unit"] == "ratio" else f"{current/1e6:.1f} MB/s",
                "mae_ensemble": round(metrics.get('mae_ensemble', 0.0), 6),
                "hybrid_eta_days": round(max(0.0, eta_days), 1),
                "severity": severity,
                "correlation_insights": correlation_insights,
                "root_cause_features": root_cause_features
            }
            
            # Enhance crisis description with root cause if available
            if correlation_insights:
                primary_cause = correlation_insights[0] if correlation_insights else None
                if primary_cause:
                    crisis_result["description"] = f"Forecast error is {primary_cause.split(':')[1].split('%')[0].strip()}% correlated with {primary_cause.split(':')[0].strip()}"
        
        # ———— ANOMALY DETECTION ————
        anomaly_result = None
        mae_ensemble = metrics.get('mae_ensemble', 0.0)
        recent_window = pd.Timedelta(hours=24)
        now = pd.Timestamp.now()
        recent_start = now - recent_window
        recent_actual = ts[ts.index >= recent_start]
        
        if len(recent_actual) >= 6:
            forecast_df_sorted = forecast_df.sort_values('ds')
            if not forecast_df_sorted.empty:
                past_forecasts = forecast_df_sorted[forecast_df_sorted['ds'] <= now]
                if not past_forecasts.empty:
                    baseline_forecast = past_forecasts.iloc[-1]['yhat']
                else:
                    baseline_forecast = forecast_df_sorted.iloc[0]['yhat']
                
                recent_mean = recent_actual.mean()
                recent_std = recent_actual.std()
                recent_max = recent_actual.max()
                recent_min = recent_actual.min()
                
                current_deviation_abs = abs(current - baseline_forecast)
                current_deviation_pct = abs((current - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (current_deviation_abs if current != 0 else 0)
                mean_deviation_abs = abs(recent_mean - baseline_forecast)
                mean_deviation_pct = abs((recent_mean - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (mean_deviation_abs if recent_mean != 0 else 0)
                spike_deviation_abs = abs(recent_max - baseline_forecast)
                spike_deviation = abs((recent_max - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (spike_deviation_abs if recent_max != 0 else 0)
                drop_deviation_abs = abs(baseline_forecast - recent_min)
                drop_deviation = abs((baseline_forecast - recent_min) / baseline_forecast) if baseline_forecast != 0 else (drop_deviation_abs if recent_min != 0 else 0)
                
                if res["unit"] == "ratio":
                    min_abs_threshold = 0.01
                    mae_threshold = 0.05
                    concerning_threshold = 0.05
                    baseline_too_small = baseline_forecast < 0.01
                else:
                    min_abs_threshold = 5_000_000
                    mae_threshold = res["threshold"] * 0.10
                    concerning_threshold = res["threshold"] * 0.30
                    baseline_too_small = baseline_forecast < 5_000_000
                
                if res["unit"] == "ratio":
                    mae_confidence_factor = 1.0 if mae_ensemble < 0.005 else (0.7 if mae_ensemble < 0.01 else 0.3)
                else:
                    mae_confidence_factor = 1.0 if mae_ensemble < mae_threshold * 0.1 else (0.7 if mae_ensemble < mae_threshold * 0.3 else 0.3)
                
                is_concerning_value = (
                    (res["unit"] == "ratio" and current >= concerning_threshold) or
                    (res["unit"] != "ratio" and current >= concerning_threshold)
                )
                has_significant_abs_diff = (
                    current_deviation_abs >= min_abs_threshold or
                    mean_deviation_abs >= min_abs_threshold
                )
                
                if baseline_too_small:
                    is_anomaly = has_significant_abs_diff and is_concerning_value
                else:
                    has_significant_pct_diff = (
                        current_deviation_pct > 0.50 or
                        mean_deviation_pct > 0.30
                    )
                    is_anomaly = (
                        has_significant_abs_diff and
                        has_significant_pct_diff and
                        (is_concerning_value or mae_confidence_factor < 0.5 or mae_ensemble > mae_threshold)
                    )
                
                if is_anomaly:
                    anomaly_score = min(1.0, max(
                        current_deviation_pct,
                        mean_deviation_pct,
                        spike_deviation / 2.0,
                        drop_deviation / 2.0,
                        min(1.0, mae_ensemble / mae_threshold) if mae_threshold > 0 else 0
                    ))
                    
                    if anomaly_score > 0.8:
                        severity = "CRITICAL"
                    elif anomaly_score > 0.5:
                        severity = "WARNING"
                    else:
                        severity = "INFO"
                    
                    signal_display = res["name"].replace("_", " ")
                    current_str = f"{current*100:.2f}%" if res["unit"] == "ratio" else f"{current/1e6:.1f} MB/s"
                    
                    description = format_anomaly_description(
                        node, signal_display, current, current_str, mae_ensemble, 
                        anomaly_score, severity, current_deviation_pct * 100, res["unit"]
                    )
                    
                    anomaly_result = {
                        "node": node,
                        "signal": signal_display,
                        "current": current_str,
                        "mae_ensemble": round(mae_ensemble, 6),
                        "score": round(anomaly_score, 3),
                        "severity": severity,
                        "deviation_pct": round(current_deviation_pct * 100, 1),
                        "description": description
                    }
                    
                    log_debug(f"   ⚠️  Anomaly detected: {node} | {res['name']} (score: {anomaly_score:.3f}, deviation: {current_deviation_pct*100:.1f}%)", level=2)
        
        # ———— COLLECT BACKTEST METRICS ————
        backtest_metrics = None
        if (show_backtest or (needs_retrain and not forecast_mode)) and metrics:
            # Ensure features_used is always populated (even for cached models)
            if 'features_used' not in metrics or not metrics.get('features_used'):
                features_list = []
                if df_host_cpu_node is not None:
                    features_list.append('host_cpu')
                if df_host_mem_node is not None:
                    features_list.append('host_mem')
                if df_pod_cpu_node is not None:
                    features_list.append('pod_cpu')
                if df_pod_mem_node is not None:
                    features_list.append('pod_mem')
                # Only include I/O/Network metrics if they're NOT the target we're predicting
                if df_disk_io_wait_node is not None and res['name'] != 'DISK_IO_WAIT':
                    features_list.append('disk_io_wait')
                if df_net_tx_bw_node is not None and res['name'] != 'NET_TX_BW':
                    features_list.append('net_tx_bw')
                metrics['features_used'] = features_list
            
            backtest_metrics = {
                'node': node,
                'signal': res['name'],
                'metrics': metrics
            }
        
        return {
            'crisis_result': crisis_result,
            'anomaly_result': anomaly_result,
            'backtest_metrics': backtest_metrics,
            'retrained_node': retrained_node,
            'key': key,
            'model': forecast_result if manifest_key_updated else None,
            'needs_retrain': needs_retrain
        }
    except Exception as e:
        log_verbose(f"  Error processing {instance}: {e}")
        return None

def _process_single_node_unified_correlated_model(entity, df_host_cpu_node, df_host_mem_node, df_pod_cpu_node, 
                                                  df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node,
                                                  test_days, horizon_days, force_retrain, retrain_targets_set,
                                                  retrain_all, retrain_targets_canon, manifest_snapshot, forecast_mode,
                                                  dump_csv_dir, plot_dir, enable_plots, show_backtest,
                                                  enable_forecast_plots=None, enable_backtest_plots=None):
    """
    Process a single node with ONE unified correlated ensemble model using ALL 6 metrics as features.
    
    This creates a single model that learns cross-correlations between all metrics:
    - host_cpu, host_mem, pod_cpu, pod_mem, disk_io_wait, net_tx_bw
    
    The model predicts a composite system performance metric using all metric relationships.
    """
    import warnings
    import logging
    warnings.simplefilter("ignore")
    try:
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
    except:
        pass
    
    try:
        # Get node label for display
        node = canonical_node_label(entity, with_ip=True)
        
        # Create composite target metric: weighted combination of all metrics
        # Normalize each metric to 0-1 scale, then combine
        # First, verify that dataframes have the expected structure
        all_dataframes = {}
        if df_host_cpu_node is not None and not df_host_cpu_node.empty and 'timestamp' in df_host_cpu_node.columns and 'value' in df_host_cpu_node.columns:
            all_dataframes['host_cpu'] = df_host_cpu_node
        if df_host_mem_node is not None and not df_host_mem_node.empty and 'timestamp' in df_host_mem_node.columns and 'value' in df_host_mem_node.columns:
            all_dataframes['host_mem'] = df_host_mem_node
        if df_pod_cpu_node is not None and not df_pod_cpu_node.empty and 'timestamp' in df_pod_cpu_node.columns and 'value' in df_pod_cpu_node.columns:
            all_dataframes['pod_cpu'] = df_pod_cpu_node
        if df_pod_mem_node is not None and not df_pod_mem_node.empty and 'timestamp' in df_pod_mem_node.columns and 'value' in df_pod_mem_node.columns:
            all_dataframes['pod_mem'] = df_pod_mem_node
        if df_disk_io_wait_node is not None and not df_disk_io_wait_node.empty and 'timestamp' in df_disk_io_wait_node.columns and 'value' in df_disk_io_wait_node.columns:
            all_dataframes['disk_io_wait'] = df_disk_io_wait_node
        if df_net_tx_bw_node is not None and not df_net_tx_bw_node.empty and 'timestamp' in df_net_tx_bw_node.columns and 'value' in df_net_tx_bw_node.columns:
            all_dataframes['net_tx_bw'] = df_net_tx_bw_node
        
        # Find common timestamps across all available metrics
        # Only include dataframes that have both 'timestamp' and 'value' columns
        available_dfs = {}
        for k, v in all_dataframes.items():
            try:
                if v is not None and not v.empty and 'timestamp' in v.columns and 'value' in v.columns:
                    available_dfs[k] = v
            except (KeyError, AttributeError) as e:
                log_verbose(f"  Warning: Error checking dataframe {k} for {node}: {e}")
                continue
        
        if len(available_dfs) < 2:
            log_verbose(f"  Skipping {node}: insufficient metrics ({len(available_dfs)} available, need 2+)")
            return None
        
        # Log which metrics we're using
        log_debug(f"  Processing {node} with metrics: {list(available_dfs.keys())}", level=2)
        
        # Get all timestamps
        all_timestamps = set()
        for df in available_dfs.values():
            if 'timestamp' in df.columns:
                all_timestamps.update(df['timestamp'].unique())
        
        if len(all_timestamps) < 200:
            log_verbose(f"  Skipping {node}: insufficient data points ({len(all_timestamps)}, need 200+)")
            return None
        
        # Create unified dataframe with all metrics
        try:
            unified_df = pd.DataFrame({'timestamp': sorted(all_timestamps)})
        except Exception as e:
            log_verbose(f"  Error creating unified_df for {node}: {e}")
            return None
        
        # Merge all metrics
        successfully_merged = []
        for metric_name, df in available_dfs.items():
            try:
                if df is None or df.empty:
                    continue
                if 'timestamp' not in df.columns or 'value' not in df.columns:
                    log_verbose(f"  Warning: {metric_name} missing required columns for {node} (has: {list(df.columns)})")
                    continue
                
                # Safely extract columns
                try:
                    df_metric = df[['timestamp', 'value']].copy()
                except KeyError as ke:
                    log_verbose(f"  KeyError extracting columns from {metric_name} for {node}: {ke} (available: {list(df.columns)})")
                    continue
                # Ensure timestamp is datetime type for proper merging
                if not pd.api.types.is_datetime64_any_dtype(df_metric['timestamp']):
                    df_metric['timestamp'] = pd.to_datetime(df_metric['timestamp'])
                if not pd.api.types.is_datetime64_any_dtype(unified_df['timestamp']):
                    unified_df['timestamp'] = pd.to_datetime(unified_df['timestamp'])
                
                df_metric.columns = ['timestamp', metric_name]
                unified_df_before_cols = list(unified_df.columns)
                unified_df = pd.merge(unified_df, df_metric, on='timestamp', how='left')
                unified_df_after_cols = list(unified_df.columns)
                
                # Verify the column was actually added before tracking it
                if metric_name in unified_df.columns:
                    successfully_merged.append(metric_name)
                    log_debug(f"  Successfully merged {metric_name} for {node}", level=2)
                else:
                    log_verbose(f"  Warning: Column {metric_name} not found after merge for {node} (before: {unified_df_before_cols}, after: {unified_df_after_cols})")
            except KeyError as e:
                log_verbose(f"  KeyError merging {metric_name} for {node}: {e} (df columns: {list(df.columns) if df is not None else 'None'})")
                continue
            except Exception as e:
                import traceback
                log_verbose(f"  Warning: Failed to merge {metric_name} for {node}: {e}")
                log_verbose(f"  Traceback: {traceback.format_exc()}", level=2)
                continue
        
        # Verify we have at least 2 metrics successfully merged
        if len(successfully_merged) < 2:
            log_verbose(f"  Skipping {node}: only {len(successfully_merged)} metrics successfully merged (need 2+)")
            return None
        
        # Fill missing values forward then backward
        # Only fill columns that were successfully merged
        for col in successfully_merged:
            if col != 'timestamp' and col in unified_df.columns:
                try:
                    unified_df[col] = unified_df[col].ffill().bfill().fillna(0)
                except KeyError:
                    log_verbose(f"  Warning: Column {col} not found when filling missing values for {node}")
                    continue
        
        # Create composite target: weighted average of normalized metrics
        # Normalize each metric to 0-1 scale
        # Only use columns that were successfully merged
        metric_cols = [col for col in successfully_merged if col in unified_df.columns]
        if not metric_cols:
            log_verbose(f"  Skipping {node}: no metric columns found after merge")
            return None
        
        # Store original (unnormalized) values for later analysis - BEFORE normalization
        original_values = {}
        for col in metric_cols:
            if col in unified_df.columns:
                original_values[col] = unified_df[col].copy()
        
        for col in metric_cols:
            try:
                if col in unified_df.columns:
                    # Check for NaN values and fill them
                    if unified_df[col].isna().any():
                        unified_df[col] = unified_df[col].ffill().bfill().fillna(0)
                    
                    # Use improved min-max normalization with outlier handling
                    col_values = unified_df[col].dropna()
                    if len(col_values) > 0:
                        col_min = col_values.min()
                        col_max = col_values.max()
                        
                        # Handle edge cases
                        if pd.isna(col_min) or pd.isna(col_max):
                            unified_df[col] = 0.0
                        elif col_max > col_min:
                            # Standard min-max normalization
                            unified_df[col] = (unified_df[col] - col_min) / (col_max - col_min)
                            # Clip to [0, 1] to handle any extreme values
                            unified_df[col] = unified_df[col].clip(0, 1)
                        else:
                            # Constant or near-constant column
                            unified_df[col] = 0.0
                    else:
                        unified_df[col] = 0.0
            except KeyError as e:
                log_verbose(f"  Warning: Column {col} not found in unified_df for {node}: {e}")
                continue
            except Exception as e:
                log_verbose(f"  Warning: Failed to normalize {col} for {node}: {e}")
                continue
        
        # Composite target: weighted average (I/O wait and network get higher weight as they're more critical)
        weights = {
            'host_cpu': 0.15,
            'host_mem': 0.15,
            'pod_cpu': 0.15,
            'pod_mem': 0.15,
            'disk_io_wait': 0.20,  # Higher weight - critical for user experience
            'net_tx_bw': 0.20      # Higher weight - critical for user experience
        }
        
        unified_df['composite_target'] = 0.0
        total_weight = 0.0
        for col in metric_cols:
            try:
                if col in weights and col in unified_df.columns:
                    unified_df['composite_target'] += unified_df[col] * weights[col]
                    total_weight += weights[col]
            except KeyError as e:
                log_verbose(f"  Warning: Column {col} not found in unified_df for {node}: {e}")
                continue
            except Exception as e:
                log_verbose(f"  Warning: Failed to add {col} to composite target for {node}: {e}")
                continue
        
        if total_weight > 0:
            unified_df['composite_target'] /= total_weight
        else:
            # Fallback: simple average - only use columns that actually exist
            existing_cols = [col for col in metric_cols if col in unified_df.columns]
            if existing_cols:
                unified_df['composite_target'] = unified_df[existing_cols].mean(axis=1)
            else:
                log_verbose(f"  Skipping {node}: no valid columns for composite target")
                return None
        
        # Prepare data for model training
        unified_df = unified_df.sort_values('timestamp')
        ts = unified_df.set_index('timestamp')['composite_target'].sort_index()
        
        # Log composite target statistics for debugging performance differences
        target_mean = ts.mean()
        target_std = ts.std()
        target_min = ts.min()
        target_max = ts.max()
        log_debug(f"  Composite target stats for {node}: mean={target_mean:.6f}, std={target_std:.6f}, min={target_min:.6f}, max={target_max:.6f}", level=2)
        
        if len(ts) < 200:
            log_verbose(f"  Skipping {node}: insufficient data ({len(ts)} points, need 200+)")
            return None
        
        cutoff = ts.index[-1] - pd.Timedelta(days=test_days)
        train_raw = ts[ts.index <= cutoff]
        test_raw = ts[ts.index > cutoff]
        
        # Log composite target statistics for debugging performance differences
        if len(train_raw) > 0:
            train_mean = train_raw.mean()
            train_std = train_raw.std()
            train_min = train_raw.min()
            train_max = train_raw.max()
            log_debug(f"  Composite target (train) for {node}: mean={train_mean:.6f}, std={train_std:.6f}, min={train_min:.6f}, max={train_max:.6f}", level=2)
        if len(test_raw) > 0:
            test_mean = test_raw.mean()
            test_std = test_raw.std()
            log_debug(f"  Composite target (test) for {node}: mean={test_mean:.6f}, std={test_std:.6f}", level=2)
        
        if len(train_raw) < 100:
            log_verbose(f"  Skipping {node}: insufficient training data ({len(train_raw)} points, need 100+)")
            return None
        
        # Create training dataframe with target
        train_df = train_raw.reset_index()
        train_df.columns = ['timestamp', 'value']
        
        # Prepare feature dataframes (all available metrics as features)
        # Use train_df timestamps to ensure exact alignment
        # Convert train_df timestamps to the same type as unified_df
        train_timestamps = pd.to_datetime(train_df['timestamp']).unique()
        unified_df_train = unified_df[unified_df['timestamp'].isin(train_timestamps)].copy()
        
        # Ensure unified_df_train timestamps match train_df exactly (merge to get exact alignment)
        train_df_for_merge = train_df[['timestamp']].copy()
        train_df_for_merge['timestamp'] = pd.to_datetime(train_df_for_merge['timestamp'])
        
        feature_dfs = {}
        for metric_name in metric_cols:
            try:
                if metric_name in unified_df_train.columns:
                    # Create feature dataframe with metric values
                    feature_df = unified_df_train[['timestamp', metric_name]].copy()
                    feature_df.columns = ['timestamp', 'value']
                    feature_df['timestamp'] = pd.to_datetime(feature_df['timestamp'])
                    
                    # Merge with train_df to ensure exact timestamp alignment
                    feature_df = pd.merge(train_df_for_merge, feature_df, on='timestamp', how='left')
                    feature_df = feature_df.sort_values('timestamp')
                    
                    # Fill any missing values (shouldn't happen, but just in case)
                    feature_df['value'] = feature_df['value'].ffill().bfill().fillna(0)
                    
                    # Verify we have data for the training period
                    if len(feature_df) > 0 and not feature_df['value'].isna().all():
                        feature_dfs[metric_name] = feature_df[['timestamp', 'value']]
                        log_debug(f"  Created feature dataframe for {metric_name}: {len(feature_df)} points", level=2)
                    else:
                        log_verbose(f"  Warning: {metric_name} feature dataframe is empty or all NaN after alignment", level=2)
            except KeyError as e:
                log_verbose(f"  Warning: Column {metric_name} not found in unified_df for {node}: {e}")
                continue
            except Exception as e:
                log_verbose(f"  Warning: Failed to create feature dataframe for {metric_name} for {node}: {e}")
                continue
        
        # Map to expected parameter names (only use metrics that are actually available)
        df_host_cpu_feat = feature_dfs.get('host_cpu')
        df_host_mem_feat = feature_dfs.get('host_mem')
        df_pod_cpu_feat = feature_dfs.get('pod_cpu')
        df_pod_mem_feat = feature_dfs.get('pod_mem')
        df_disk_io_wait_feat = feature_dfs.get('disk_io_wait')
        df_net_tx_bw_feat = feature_dfs.get('net_tx_bw')
        
        # Log which features are available for debugging
        available_feature_names = [name for name, df in feature_dfs.items() if df is not None and not df.empty]
        log_debug(f"  Available features for {node}: {available_feature_names} ({len(available_feature_names)} total)", level=2)
        
        # Model key for unified correlated model
        canonical_entity = canonical_identity(entity)
        key = f"unified_correlated_{canonical_entity}_ensemble"
        
        # Create proper model path for unified correlated models
        # Use canonical identity (hostname only) for filename, not the display label with IP
        # This avoids redundant "host01 (192.168.10.81)" -> "host01__192_168_10_81" in filename
        canonical_entity = canonical_identity(entity)
        safe_node_name = canonical_entity.replace('.', '_').replace(' ', '_').replace('/', '_')
        model_path = os.path.join(MODEL_DIR, f"unified_correlated_{safe_node_name}_forecast.pkl")
        
        # Check if retraining is needed
        needs_retrain = force_retrain or retrain_all
        if not needs_retrain:
            entity_match = entity in retrain_targets_set
            key_match = key in retrain_targets_set
            needs_retrain = entity_match or key_match
        
        # Train or load model
        minimal_update_performed = False  # Initialize flag
        if not needs_retrain and key in manifest_snapshot:
            cached_model_tuple = manifest_snapshot[key].get('model')
            if cached_model_tuple is not None:
                log_debug(f"   Loaded unified correlated model from manifest: {key}", level=2)
                # In forecast mode, use minimal updates with cached model
                # Otherwise, use cached model directly (unless plots need regeneration)
                if forecast_mode:
                    # Forecast mode: use minimal updates (last 7 days) with cached model
                    should_save_forecast = enable_forecast_plots if enable_forecast_plots is not None else False
                    should_save_backtest = enable_backtest_plots if enable_backtest_plots is not None else False
                    forecast_result = build_ensemble_forecast_model(
                        df_cpu=train_df,
                        df_mem=None,
                        horizon_min=int(horizon_days * 24 * 60),
                        model_path=model_path,
                        context={'node': node, 'signal': 'UNIFIED_CORRELATED'},
                        save_forecast_plot=should_save_forecast,
                        save_backtest_plot=should_save_backtest,
                        print_backtest_metrics=show_backtest,  # Print metrics if --show-backtest is used
                        save_model=True,  # Save after minimal update in forecast mode
                        dump_csv_dir=dump_csv_dir,
                        enable_plots=should_save_forecast or should_save_backtest,
                        df_host_cpu=df_host_cpu_feat,
                        df_host_mem=df_host_mem_feat,
                        df_pod_cpu=df_pod_cpu_feat,
                        df_pod_mem=df_pod_mem_feat,
                        df_disk_io_wait=df_disk_io_wait_feat,
                        df_net_tx_bw=df_net_tx_bw_feat,
                        cached_model=cached_model_tuple  # Pass cached model for minimal updates
                    )
                    # Mark that we performed a minimal update (so model gets saved below)
                    minimal_update_performed = True
                else:
                    # Training mode: use cached model directly, or regenerate if plots needed
                    should_regenerate_plots = (show_backtest or (enable_backtest_plots is not None and enable_backtest_plots) or (enable_forecast_plots is not None and enable_forecast_plots))
                    if should_regenerate_plots:
                        should_save_forecast = enable_forecast_plots if enable_forecast_plots is not None else False
                        should_save_backtest = enable_backtest_plots if enable_backtest_plots is not None else (show_backtest if show_backtest else False)
                        forecast_result = build_ensemble_forecast_model(
                            df_cpu=train_df,
                            df_mem=None,
                            horizon_min=int(horizon_days * 24 * 60),
                            model_path=model_path,
                            context={'node': node, 'signal': 'UNIFIED_CORRELATED'},
                            save_forecast_plot=should_save_forecast,
                            save_backtest_plot=should_save_backtest,
                            print_backtest_metrics=False,
                            save_model=False,
                            dump_csv_dir=dump_csv_dir,
                            enable_plots=should_save_forecast or should_save_backtest,
                            df_host_cpu=df_host_cpu_feat,
                            df_host_mem=df_host_mem_feat,
                            df_pod_cpu=df_pod_cpu_feat,
                            df_pod_mem=df_pod_mem_feat,
                            df_disk_io_wait=df_disk_io_wait_feat,
                            df_net_tx_bw=df_net_tx_bw_feat,
                            cached_model=cached_model_tuple  # Pass cached model for minimal updates
                        )
                    else:
                        # Use cached model directly without regeneration
                        forecast_result = cached_model_tuple
            else:
                needs_retrain = True
        else:
            forecast_result = None
        
        if needs_retrain or forecast_result is None:
            log_debug(f"   Training unified correlated model for {node}...", level=2)
            # Plot generation controlled ONLY via --plot flag (no fallback logic)
            should_save_forecast = enable_forecast_plots if enable_forecast_plots is not None else False
            should_save_backtest = enable_backtest_plots if enable_backtest_plots is not None else False
            forecast_result = build_ensemble_forecast_model(
                df_cpu=train_df,
                df_mem=None,
                horizon_min=int(horizon_days * 24 * 60),
                model_path=model_path,
                context={'node': node, 'signal': 'UNIFIED_CORRELATED'},
                save_forecast_plot=should_save_forecast,
                save_backtest_plot=should_save_backtest,
                print_backtest_metrics=False,
                save_model=True,
                dump_csv_dir=dump_csv_dir,
                enable_plots=should_save_forecast or should_save_backtest,
                df_host_cpu=df_host_cpu_feat,
                df_host_mem=df_host_mem_feat,
                df_pod_cpu=df_pod_cpu_feat,
                df_pod_mem=df_pod_mem_feat,
                df_disk_io_wait=df_disk_io_wait_feat,
                df_net_tx_bw=df_net_tx_bw_feat
            )
        
        if forecast_result is None:
            return None
        
        # Save complete ensemble model if we just trained it OR performed minimal update in forecast mode
        # Note: build_ensemble_forecast_model already saves the model internally when save_model=True (as dict),
        # and also saves Prophet params separately. However, the outer save overwrites the dict with a tuple.
        # We need to ensure Prophet params are saved even when the outer save happens.
        # In forecast mode, always save if minimal update was performed OR if save_model was True in build_ensemble_forecast_model
        should_save_outer = needs_retrain or (forecast_mode and minimal_update_performed)
        if should_save_outer and model_path:
            # Before saving tuple, ensure Prophet params are saved from the dict that build_ensemble_forecast_model created
            # (The dict format is saved first, then we overwrite with tuple, so we need to extract params first)
            prophet_params_to_save = None
            try:
                if os.path.exists(model_path):
                    existing_artifact = joblib.load(model_path)
                    if isinstance(existing_artifact, dict) and existing_artifact.get('prophet_params'):
                        prophet_params_to_save = existing_artifact['prophet_params']
            except Exception as e:
                pass  # Ignore errors, continue with tuple save
            
            try:
                joblib.dump(forecast_result, model_path)
                print(f"Saved unified correlated ensemble model → {model_path}")
                
                # Save Prophet params if we extracted them from the dict before overwriting
                if prophet_params_to_save:
                    from core.utils import build_model_artifact_path
                    prophet_params_path = build_model_artifact_path(model_path, 'prophet_params')
                    joblib.dump(prophet_params_to_save, prophet_params_path)
                    print(f"Saved Prophet params to {prophet_params_path}")
                
                # Also save metadata
                if isinstance(forecast_result, tuple) and len(forecast_result) >= 3:
                    metrics = forecast_result[2] if len(forecast_result) == 3 else {}
                    split_info = metrics.get('split_info') if isinstance(metrics, dict) else None
                    if split_info:
                        persist_model_metadata(model_path, split_info)
            except Exception as e:
                log_verbose(f"Warning: Failed to save unified correlated ensemble model: {e}", level=1)
        
        # Unpack results
        if isinstance(forecast_result, tuple):
            if len(forecast_result) == 3:
                _, forecast_df, metrics = forecast_result
            else:
                _, forecast_df = forecast_result
                metrics = {"mae_ensemble": 0.0}
        else:
            return None
        
        # Ensure features_used is populated
        if 'features_used' not in metrics or not metrics.get('features_used'):
            features_list = list(metric_cols)  # All metrics used as features
            metrics['features_used'] = features_list
        
        # ———— CRISIS DETECTION (ETA to threshold) ————
        # For unified correlated model, composite metric is normalized (0-1)
        # Use threshold of 0.8 (80% of normalized composite) for crisis detection
        crisis_result = None
        if forecast_df is not None and not forecast_df.empty:
            # Get current composite value from training data
            current = train_df['value'].iloc[-1] if not train_df.empty else 0.0
            threshold = 0.8  # 80% of normalized composite metric
            
            # Calculate ETA to threshold using ensemble forecast
            forecast_df_sorted = forecast_df.sort_values('ds')
            future_threshold = forecast_df_sorted[forecast_df_sorted['yhat'] >= threshold]
            
            if not future_threshold.empty:
                eta_days_calc = (future_threshold.iloc[0]['ds'] - pd.Timestamp.now()).total_seconds() / 86400
                eta_days = max(0.0, eta_days_calc)
            else:
                # Forecast never reaches threshold
                eta_days = 9999.0
            
            if eta_days < 30:
                severity = "CRITICAL" if eta_days < 3 else "WARNING" if eta_days < 7 else "SOON"
                
                # Analyze which metrics are contributing most to the composite value
                # Get latest normalized values and their contributions
                # Use the latest timestamp from unified_df (which has all metrics)
                latest_timestamp = unified_df['timestamp'].iloc[-1] if not unified_df.empty and 'timestamp' in unified_df.columns else None
                metric_contributions = {}
                metric_current_values = {}
                weights = {
                    'host_cpu': 0.15, 'host_mem': 0.15, 'pod_cpu': 0.15, 'pod_mem': 0.15,
                    'disk_io_wait': 0.20, 'net_tx_bw': 0.20
                }
                
                if latest_timestamp is not None and not unified_df.empty:
                    # Get the latest row from unified_df
                    latest_row = unified_df.iloc[-1] if len(unified_df) > 0 else None
                    if latest_row is not None:
                        for col in metric_cols:
                            if col in weights and col in latest_row.index:
                                normalized_val = latest_row[col]
                                contribution = normalized_val * weights[col]
                                metric_contributions[col] = contribution
                                
                                # Get original (unnormalized) value for display
                                # original_values is a dict of Series, get the latest value
                                if col in original_values:
                                    orig_series = original_values[col]
                                    if len(orig_series) > 0:
                                        # Match by timestamp if possible, otherwise use last value
                                        if isinstance(orig_series, pd.Series) and orig_series.index.name == 'timestamp':
                                            # Try to get value at latest_timestamp
                                            if latest_timestamp in orig_series.index:
                                                orig_val = orig_series.loc[latest_timestamp]
                                            else:
                                                orig_val = orig_series.iloc[-1]
                                        else:
                                            orig_val = orig_series.iloc[-1] if len(orig_series) > 0 else None
                                        
                                        if orig_val is not None and not pd.isna(orig_val):
                                            # Format based on metric type
                                            if 'cpu' in col or 'mem' in col:
                                                metric_current_values[col] = f"{orig_val*100:.1f}%"
                                            elif 'disk_io_wait' in col:
                                                metric_current_values[col] = f"{orig_val:.3f}"
                                            elif 'net_tx_bw' in col:
                                                metric_current_values[col] = f"{orig_val/1e6:.1f} MB/s"
                                            else:
                                                metric_current_values[col] = f"{orig_val:.2f}"
                
                # Sort by contribution (highest first) to identify primary contributors
                sorted_contributions = sorted(metric_contributions.items(), key=lambda x: x[1], reverse=True)
                top_contributors = [f"{col.replace('_', ' ').title()}: {metric_current_values.get(col, 'N/A')} (contribution: {contrib*100:.1f}%)" 
                                   for col, contrib in sorted_contributions[:3]]  # Top 3 contributors
                
                # Calculate correlations between metrics (for last 24 hours)
                correlation_insights = []
                if latest_timestamp is not None:
                    recent_window = pd.Timedelta(hours=24)
                    recent_start = latest_timestamp - recent_window
                    recent_df = unified_df[unified_df['timestamp'] >= recent_start]
                    
                    if len(recent_df) > 10:  # Need enough data for correlation
                        for col1 in metric_cols:
                            for col2 in metric_cols:
                                if col1 < col2 and col1 in recent_df.columns and col2 in recent_df.columns:
                                    try:
                                        corr = recent_df[col1].corr(recent_df[col2])
                                        if not pd.isna(corr) and abs(corr) > 0.7:  # Strong correlation
                                            direction = "increases together" if corr > 0 else "opposite trends"
                                            correlation_insights.append(f"{col1.replace('_', ' ').title()} ↔ {col2.replace('_', ' ').title()}: {corr:.2f} ({direction})")
                                    except:
                                        pass
                
                primary_metric = sorted_contributions[0][0] if sorted_contributions else "unknown"
                primary_metric_name = primary_metric.replace('_', ' ').title()
                
                crisis_result = {
                    "node": node,
                    "signal": f"{primary_metric_name} Crisis (Multi-Metric)",
                    "current": f"{current*100:.2f}%",
                    "mae_ensemble": round(metrics.get('mae_ensemble', 0.0), 6),
                    "hybrid_eta_days": round(max(0.0, eta_days), 1),
                    "severity": severity,
                    "top_contributors": top_contributors,
                    "metric_values": metric_current_values,
                    "correlations": correlation_insights[:5],  # Top 5 correlations
                    "primary_metric": primary_metric_name
                }
                log_debug(f"   ⚠️  Crisis detected: {node} | {primary_metric_name} (ETA: {eta_days:.1f} days, severity: {severity})", level=2)
        
        # ———— ANOMALY DETECTION (statistical deviation) ————
        anomaly_result = None
        if forecast_df is not None and not forecast_df.empty:
            mae_ensemble = metrics.get('mae_ensemble', 0.0)
            current = train_df['value'].iloc[-1] if not train_df.empty else 0.0
            
            # Get recent actual values (last 24 hours)
            recent_window = pd.Timedelta(hours=24)
            now = pd.Timestamp.now()
            recent_start = now - recent_window
            train_ts = train_df.set_index('timestamp')['value'].sort_index()
            recent_actual = train_ts[train_ts.index >= recent_start]
            
            if len(recent_actual) >= 6:
                forecast_df_sorted = forecast_df.sort_values('ds')
                if not forecast_df_sorted.empty:
                    past_forecasts = forecast_df_sorted[forecast_df_sorted['ds'] <= now]
                    if not past_forecasts.empty:
                        baseline_forecast = past_forecasts.iloc[-1]['yhat']
                    else:
                        baseline_forecast = forecast_df_sorted.iloc[0]['yhat']
                    
                    recent_mean = recent_actual.mean()
                    recent_std = recent_actual.std()
                    recent_max = recent_actual.max()
                    recent_min = recent_actual.min()
                    
                    current_deviation_abs = abs(current - baseline_forecast)
                    current_deviation_pct = abs((current - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (current_deviation_abs if current != 0 else 0)
                    mean_deviation_abs = abs(recent_mean - baseline_forecast)
                    mean_deviation_pct = abs((recent_mean - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (mean_deviation_abs if recent_mean != 0 else 0)
                    
                    # For normalized composite metric (0-1), use configurable thresholds
                    min_abs_threshold = get_anomaly_setting('unified.min_abs_threshold', 0.05)  # Original hardcoded: 0.05
                    min_abs_value_threshold = get_anomaly_setting('unified.min_abs_value_threshold', 0)  # Default 0 = disabled (matches old behavior)
                    mae_threshold = get_anomaly_setting('unified.mae_threshold', 0.10)
                    concerning_threshold = get_anomaly_setting('unified.concerning_threshold', 0.70)  # Original hardcoded: 0.70
                    baseline_too_small_threshold = get_anomaly_setting('unified.baseline_too_small_threshold', 0.05)
                    min_pct_deviation = get_anomaly_setting('unified.min_pct_deviation', 0.50)  # Original hardcoded: 0.50
                    min_mean_pct_deviation = get_anomaly_setting('unified.min_mean_pct_deviation', 0.30)  # Original hardcoded: 0.30
                    critical_threshold = get_anomaly_setting('severity.critical_threshold', 0.8)
                    warning_threshold = get_anomaly_setting('severity.warning_threshold', 0.5)
                    
                    baseline_too_small = baseline_forecast < baseline_too_small_threshold
                    
                    # Bypass all thresholds if flag is set (for testing)
                    if SHOW_ALL_ANOMALIES:
                        # Show ALL anomalies regardless of thresholds - flag ANY deviation
                        current_deviation_abs = abs(current - baseline_forecast)
                        current_deviation_pct = abs((current - baseline_forecast) / baseline_forecast) if baseline_forecast != 0 else (current_deviation_abs if current != 0 else float('inf') if current != 0 else 0)
                        # Flag as anomaly if there's ANY deviation (even tiny ones)
                        is_anomaly = current_deviation_abs > 0 or current_deviation_pct > 0
                        has_significant_abs_diff = current_deviation_abs > 0
                        has_significant_pct_diff = current_deviation_pct > 0
                        is_concerning_value = True  # Always true in bypass mode
                        mae_confidence_factor = 1.0  # Assume high confidence in test mode
                    # Check if absolute value is too small to care about (even with high % deviation)
                    # Only check if threshold is > 0 (disabled when 0 to match old behavior)
                    elif min_abs_value_threshold > 0 and current < min_abs_value_threshold:
                        # Value is too small, ignore anomaly even if percentage deviation is high
                        is_anomaly = False
                    else:
                        # Normal mode: apply thresholds
                        mae_confidence_factor = 1.0 if mae_ensemble < 0.02 else (0.7 if mae_ensemble < 0.05 else 0.3)
                        
                        # Only apply min_abs_value_threshold if > 0 (disabled when 0)
                        # Other thresholds are always applied (use original hardcoded defaults)
                        is_concerning_value = current >= concerning_threshold
                        has_significant_abs_diff = current_deviation_abs >= min_abs_threshold or mean_deviation_abs >= min_abs_threshold
                        
                        if baseline_too_small:
                            is_anomaly = has_significant_abs_diff and is_concerning_value
                        else:
                            has_significant_pct_diff = current_deviation_pct > min_pct_deviation or mean_deviation_pct > min_mean_pct_deviation
                            is_anomaly = (
                                has_significant_abs_diff and
                                has_significant_pct_diff and
                                (is_concerning_value or mae_confidence_factor < 0.5 or mae_ensemble > mae_threshold)
                            )
                    
                    if is_anomaly:
                        anomaly_score = min(1.0, max(
                            current_deviation_pct,
                            mean_deviation_pct,
                            min(1.0, mae_ensemble / mae_threshold) if mae_threshold > 0 else 0
                        ))
                        
                        if anomaly_score > critical_threshold:
                            severity = "CRITICAL"
                        elif anomaly_score > warning_threshold:
                            severity = "WARNING"
                        else:
                            severity = "INFO"
                        
                        # Analyze which metrics are contributing most to the anomaly
                        # Get latest normalized values and their contributions
                        latest_timestamp = unified_df['timestamp'].iloc[-1] if not unified_df.empty else None
                        metric_contributions = {}
                        metric_current_values = {}
                        metric_deviations = {}
                        weights = {
                            'host_cpu': 0.15, 'host_mem': 0.15, 'pod_cpu': 0.15, 'pod_mem': 0.15,
                            'disk_io_wait': 0.20, 'net_tx_bw': 0.20
                        }
                        
                        if latest_timestamp is not None and not unified_df.empty:
                            # Get the latest row from unified_df (most recent data)
                            latest_row = unified_df.iloc[-1] if len(unified_df) > 0 else None
                            if latest_row is not None:
                                # Get recent mean for each metric to calculate deviation
                                recent_window = pd.Timedelta(hours=24)
                                recent_start = latest_timestamp - recent_window
                                recent_df = unified_df[unified_df['timestamp'] >= recent_start]
                                
                                for col in metric_cols:
                                    if col in weights and col in latest_row.index:
                                        normalized_val = latest_row[col]
                                        contribution = normalized_val * weights[col]
                                        metric_contributions[col] = contribution
                                        
                                        # Calculate deviation from recent mean
                                        if col in recent_df.columns and len(recent_df) > 0:
                                            recent_mean = recent_df[col].mean()
                                            deviation = abs(normalized_val - recent_mean)
                                            metric_deviations[col] = deviation
                                        
                                        # Get original (unnormalized) value for display
                                        # original_values[col] is a Series with integer index matching unified_df
                                        if col in original_values:
                                            orig_series = original_values[col]
                                            if len(orig_series) > 0:
                                                # Get the latest value (corresponds to unified_df.iloc[-1])
                                                orig_val = orig_series.iloc[-1] if len(orig_series) > 0 else None
                                                if orig_val is not None and not pd.isna(orig_val):
                                                    # Format based on metric type
                                                    if 'cpu' in col or 'mem' in col:
                                                        metric_current_values[col] = f"{orig_val*100:.1f}%"
                                                    elif 'disk_io_wait' in col:
                                                        metric_current_values[col] = f"{orig_val:.3f}"
                                                    elif 'net_tx_bw' in col:
                                                        metric_current_values[col] = f"{orig_val/1e6:.1f} MB/s"
                                                    else:
                                                        metric_current_values[col] = f"{orig_val:.2f}"
                                
                                # Calculate correlations between metrics
                                correlation_insights = []
                                if len(recent_df) > 10:
                                    for col1 in metric_cols:
                                        for col2 in metric_cols:
                                            if col1 < col2 and col1 in recent_df.columns and col2 in recent_df.columns:
                                                try:
                                                    corr = recent_df[col1].corr(recent_df[col2])
                                                    if not pd.isna(corr) and abs(corr) > 0.7:  # Strong correlation
                                                        direction = "increases together" if corr > 0 else "opposite trends"
                                                        correlation_insights.append(f"{col1.replace('_', ' ').title()} ↔ {col2.replace('_', ' ').title()}: {corr:.2f} ({direction})")
                                                except:
                                                    pass
                        
                        # Identify top contributors and top deviators
                        sorted_contributions = sorted(metric_contributions.items(), key=lambda x: x[1], reverse=True)
                        top_contributors = [f"{col.replace('_', ' ').title()}: {metric_current_values.get(col, 'N/A')} (contribution: {contrib*100:.1f}%)" 
                                           for col, contrib in sorted_contributions[:3]]
                        
                        sorted_deviations = sorted(metric_deviations.items(), key=lambda x: x[1], reverse=True) if metric_deviations else []
                        top_deviators = [f"{col.replace('_', ' ').title()}: {metric_current_values.get(col, 'N/A')} (deviation: {dev*100:.1f}%)" 
                                        for col, dev in sorted_deviations[:3]]
                        
                        current_str = f"{current*100:.2f}%"
                        
                        # Create detailed description with specific metrics
                        primary_metric = sorted_contributions[0][0] if sorted_contributions else "unknown"
                        primary_metric_name = primary_metric.replace('_', ' ').title()
                        primary_value = metric_current_values.get(primary_metric, "N/A")
                        
                        description = f"⚠️  ANOMALY DETECTED: {node} | {primary_metric_name} Anomaly\n\n"
                        description += f"Current system performance is {current_str}, which is {current_deviation_pct*100:.1f}% higher than forecasted baseline.\n"
                        description += f"Primary contributing metric: {primary_metric_name} at {primary_value}\n\n"
                        description += f"Top contributing metrics:\n"
                        for contrib in top_contributors:
                            description += f"  • {contrib}\n"
                        if top_deviators:
                            description += f"\nMetrics showing largest deviations:\n"
                            for dev in top_deviators:
                                description += f"  • {dev}\n"
                        if correlation_insights:
                            description += f"\nStrong correlations detected:\n"
                            for corr in correlation_insights[:3]:
                                description += f"  • {corr}\n"
                        description += f"\nModel confidence: MAE {mae_ensemble:.6f} | Anomaly score: {anomaly_score:.3f}"
                        
                        anomaly_result = {
                            "node": node,
                            "signal": f"{primary_metric_name} Anomaly (Multi-Metric)",
                            "current": current_str,
                            "mae_ensemble": round(mae_ensemble, 6),
                            "score": round(anomaly_score, 3),
                            "severity": severity,
                            "deviation_pct": round(current_deviation_pct * 100, 1),
                            "description": description,
                            "top_contributors": top_contributors,
                            "top_deviators": top_deviators,
                            "metric_values": metric_current_values,
                            "correlations": correlation_insights[:5],
                            "primary_metric": primary_metric_name
                        }
                        
                        log_debug(f"   ⚠️  Anomaly detected: {node} | {primary_metric_name} (score: {anomaly_score:.3f}, deviation: {current_deviation_pct*100:.1f}%)", level=2)
        
        # Collect backtest metrics
        backtest_metrics = None
        if (show_backtest or (needs_retrain and not forecast_mode)) and metrics:
            backtest_metrics = {
                'node': node,
                'signal': 'UNIFIED_CORRELATED',
                'metrics': metrics
            }
        
        return {
            'crisis_result': crisis_result,
            'anomaly_result': anomaly_result,
            'backtest_metrics': backtest_metrics,
            'retrained_node': node if needs_retrain else None,
            'key': key,
            'model': forecast_result if (needs_retrain or (forecast_mode and minimal_update_performed)) else None,
            'needs_retrain': needs_retrain
        }
        
    except KeyError as e:
        # KeyError is likely from accessing a column that doesn't exist
        log_verbose(f"  Error processing {entity}: KeyError - {e}")
        log_verbose(f"  Available columns in dataframes:", level=2)
        for name, df in [('host_cpu', df_host_cpu_node), ('host_mem', df_host_mem_node), 
                         ('pod_cpu', df_pod_cpu_node), ('pod_mem', df_pod_mem_node),
                         ('disk_io_wait', df_disk_io_wait_node), ('net_tx_bw', df_net_tx_bw_node)]:
            if df is not None and not df.empty:
                log_verbose(f"    {name}: columns = {list(df.columns)}", level=2)
        return None
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        log_verbose(f"  Error processing {entity}: {e}")
        log_verbose(f"  Traceback: {error_details}", level=2)
        return None

def predict_io_and_network_ensemble(horizon_days=7, test_days=7, plot_dir="forecast_plots", force_retrain: bool | None = None,
                                    manifest: dict | None = None, retrain_targets: set | None = None, show_backtest: bool = False,
                                    forecast_mode: bool = False, dump_csv_dir: str | None = None, enable_plots: bool = True,
                                    enable_forecast_plots: bool = None, enable_backtest_plots: bool = None,
                                    prefetched_data: dict | None = None,
                                    df_host_cpu: pd.DataFrame | None = None,
                                    df_host_mem: pd.DataFrame | None = None,
                                    df_pod_cpu: pd.DataFrame | None = None,
                                    df_pod_mem: pd.DataFrame | None = None):
    """
    Disk I/O and Network ensemble forecasting using unified correlated models.
    
    This function uses IONetworkEnsembleProcessor in unified_mode=True to process
    all 6 metrics (host_cpu, host_mem, pod_cpu, pod_mem, disk_io_wait, net_tx_bw)
    together as a single composite system performance metric.
    
    Features:
    - Unified correlated model: One model per node using all 6 metrics as features
    - Composite target: Weighted combination of all normalized metrics
    - Cross-correlation learning: Models learn relationships between metrics
    - Manifest-based model storage: Single file storage for all node models
    - Lazy model loading: Models are loaded from cache if available
    - Selective retraining: Supports retraining specific nodes without full retraining
    
    Returns:
        crisis_df: DataFrame of predicted crises (ETA < 30 days to threshold)
        anomaly_df: DataFrame of detected anomalies (statistical deviations)
        manifest: Updated model manifest dictionary
        manifest_changed: Boolean indicating if manifest was modified
    """
    if plot_dir is None:
        plot_dir = FORECAST_PLOTS_DIR
    os.makedirs(plot_dir, exist_ok=True)
    if force_retrain is None:
        force_retrain = FORCE_TRAINING_RUN
    manifest = manifest or {}
    retrain_targets = retrain_targets or set()
    manifest_changed = False
    crisis_results = []
    anomaly_results = []
    retrained_nodes = set()  # Track which nodes were actually retrained

    resources = [
        {
            "name": "DISK_IO_WAIT",
            # Rate over 1m to see bursts, then average over 5m to stabilize (per ML/QA recommendations)
            "query": 'avg by (instance) (avg_over_time(rate(node_cpu_seconds_total{mode="iowait"}[1m])[5m]) or avg_over_time(rate(node_disk_io_time_seconds_total[1m])[5m]))',
            "threshold": 0.30,                    # 30% iowait = user pain
            "unit": "ratio"
        },
        {
            "name": "NET_TX_BW",
            # Sum by instance, exclude loopback/virtual interfaces, avg_over_time for smoothing
            "query": 'sum by (instance) (avg_over_time(rate(node_network_transmit_bytes_total{device!="lo",device!~"veth.*|docker.*|br-.*"}[1m])[5m]))',
            "threshold": 120_000_000,             # 120 MB/s = 96% of 1Gbps → real crisis
            "unit": "bytes/sec"
        }
    ]

    # Collect backtest metrics when show_backtest is true
    backtest_metrics_list = []
    
    # Step 1: Fetch all metrics
    # Store all dataframes for unified model training
    io_net_dataframes = {}
    
    # Log Host/Pod metrics status
    host_cpu_count = len(df_host_cpu) if df_host_cpu is not None and not df_host_cpu.empty else 0
    host_mem_count = len(df_host_mem) if df_host_mem is not None and not df_host_mem.empty else 0
    pod_cpu_count = len(df_pod_cpu) if df_pod_cpu is not None and not df_pod_cpu.empty else 0
    pod_mem_count = len(df_pod_mem) if df_pod_mem is not None and not df_pod_mem.empty else 0
    
    if host_cpu_count > 0:
        log_debug(f"  Using prefetched data for Host CPU ({host_cpu_count:,} data points)...", level=2)
    else:
        log_debug("  ⚠ Host CPU data not available (will be skipped as feature)", level=2)
    
    if host_mem_count > 0:
        log_debug(f"  Using prefetched data for Host Memory ({host_mem_count:,} data points)...", level=2)
    else:
        log_debug("  ⚠ Host Memory data not available (will be skipped as feature)", level=2)
    
    if pod_cpu_count > 0:
        log_debug(f"  Using prefetched data for Pod CPU ({pod_cpu_count:,} data points)...", level=2)
    else:
        log_debug("  ⚠ Pod CPU data not available (will be skipped as feature)", level=2)
    
    if pod_mem_count > 0:
        log_debug(f"  Using prefetched data for Pod Memory ({pod_mem_count:,} data points)...", level=2)
    else:
        log_debug("  ⚠ Pod Memory data not available (will be skipped as feature)", level=2)
    
    for res in resources:
        # Use prefetched data if available, otherwise fetch
        if prefetched_data and res['name'] in prefetched_data:
            df = prefetched_data[res['name']].copy()
            data_count = len(df) if not df.empty else 0
            log_debug(f"  Using prefetched data for {res['name']} ({data_count:,} data points)...", level=2)
        else:
            log_debug(f"  Fetching {res['name']}...", level=2)
            # OPTIMIZATION: Use reduced lookback in forecast mode (14 days instead of 35)
            # Only need recent data for minimal updates
            days_back = 14 if forecast_mode else 35
            df_raw = fetch_victoriametrics_metrics(
                query=res["query"],
                start=int((pd.Timestamp.now() - pd.Timedelta(days=days_back)).timestamp()),
                end=int(pd.Timestamp.now().timestamp()),
                step="10m"
            )
            if df_raw.empty:
                print(f"  ⚠ {res['name']} query returned no data (will be skipped)")
                continue

            df = df_raw.copy()
            df['timestamp'] = pd.to_datetime(df['ts'], unit='s')
            data_count = len(df)
            print(f"  ✓ Fetched {res['name']} ({data_count:,} data points)...")
            
            # Apply alias resolution and canonicalization to match nodes correctly
            # This ensures nodes with IP addresses (e.g., 192.168.10.81) are matched with DNS names (e.g., host01)
            if 'instance' in df.columns:
                # Add entity column with canonical identities for proper matching
                df['entity'] = df['instance'].map(lambda x: canonical_identity(str(x)))
                # Apply alias resolution: if entity has an alias, use the alias target
                df['entity'] = df['entity'].map(lambda e: INSTANCE_ALIAS_MAP.get(e, e))
                # Re-canonicalize after alias resolution
                df['entity'] = df['entity'].map(lambda e: canonical_identity(str(e)) if isinstance(e, str) else e)
        
        # Store dataframe for cross-feature usage
        io_net_dataframes[res['name']] = df
    
    # Step 2: Collect all unique nodes across all metrics
    all_unique_entities = set()
    for res_name, df in io_net_dataframes.items():
        group_col = 'entity' if 'entity' in df.columns else 'instance'
        all_instances = df[group_col].unique()
        for inst in all_instances:
            entity = canonical_identity(str(inst))
            all_unique_entities.add(entity)
    
    if not all_unique_entities:
        print("  ⚠ No nodes found in I/O and Network data")
        return pd.DataFrame(), pd.DataFrame(), manifest, False
    
    print(f"  Found {len(all_unique_entities)} unique nodes")
    print(f"  Training unified correlated ensemble models:")
    print(f"    • One model per node using all available metrics as features")
    print(f"    • Learns cross-correlations between all metrics")
    print(f"    • Predicts composite system performance metric")
    
    # Step 3: Train unified ensemble model per node using all 6 metrics
    # Group by node (entity) and process each node with all metrics together
    total_nodes = len(all_unique_entities)
    # Pre-compute retrain matching logic
    retrain_targets_set = set(retrain_targets) if retrain_targets else set()
    retrain_all = '__RETRAIN_ALL__' in retrain_targets_set if retrain_targets_set else False
    retrain_targets_canon = {}
    if retrain_targets_set and not retrain_all:
        for target in retrain_targets_set:
            if '|' not in target and '_' not in target:
                retrain_targets_canon[target] = canonical_identity(target)
    
    # Always use Parallel() - n_workers=1 for sequential, >1 for parallel
    # If --parallel flag is set, use MAX_WORKER_THREADS (respects CLI override)
    # Otherwise, auto-parallelize if enough items (>10) and MAX_WORKER_THREADS > 1
    # Access module-level variables directly
    # When run as script, __name__ is '__main__', so check both __main__ and metrics
    import sys
    module = sys.modules.get('__main__') or sys.modules.get(__name__) or sys.modules.get('metrics')
    if module:
        cli_override = getattr(module, 'CLI_PARALLEL_OVERRIDE', None)
        max_workers = getattr(module, 'MAX_WORKER_THREADS', MAX_WORKER_THREADS)
    else:
        cli_override = CLI_PARALLEL_OVERRIDE
        max_workers = MAX_WORKER_THREADS
    
    if cli_override is not None:
        # Explicit --parallel flag: use specified workers
        n_workers = min(total_nodes, max_workers)
    elif total_nodes > 10 and max_workers > 1:
        # Auto-parallelize if enough items
        n_workers = min(total_nodes, max_workers)
    else:
        # Sequential mode (n_workers=1, still uses Parallel())
        n_workers = 1
    use_parallel = n_workers > 1
    
    if total_nodes > 5:
        if use_parallel:
            print(f"  Processing {total_nodes} nodes with unified ensemble model (all 6 metrics) in PARALLEL mode:")
            print(f"    ├─ Available workers: {max_workers}")
            print(f"    ├─ Workers used: {n_workers} (min({total_nodes}, {max_workers}))")
            print(f"    └─ Expected speedup: ~{n_workers}x (vs sequential)")
        else:
            print(f"  Processing {total_nodes} nodes with unified ensemble model (all 6 metrics) in SEQUENTIAL mode:")
            print(f"    ├─ Available workers: {max_workers}")
            if cli_override is not None:
                reason = f'Using {n_workers} worker(s) (--parallel override)'
            elif total_nodes <= 10:
                reason = 'Too few items (<10)'
            else:
                reason = 'Single worker only (MAX_WORKER_THREADS=1)'
            print(f"    ├─ Reason: {reason}")
            print(f"    └─ Workers used: {n_workers}")
    
    if use_parallel:
        # Parallel processing - iterate over nodes first, then process both metrics for each node
        print(f"    → Starting parallel execution with {n_workers} workers...")
        manifest_snapshot = manifest.copy()  # Snapshot for parallel workers
        # Create snapshots of Host/Pod dataframes for parallel workers
        df_hcpu_snapshot = df_host_cpu.copy() if df_host_cpu is not None else None
        df_hmem_snapshot = df_host_mem.copy() if df_host_mem is not None else None
        df_pcpu_snapshot = df_pod_cpu.copy() if df_pod_cpu is not None else None
        df_pmem_snapshot = df_pod_mem.copy() if df_pod_mem is not None else None
        # Create snapshot of I/O Network dataframes for parallel workers
        io_net_dataframes_snapshot = {k: v.copy() for k, v in io_net_dataframes.items()} if io_net_dataframes else {}
        
        # Create tasks: for each node, create ONE unified correlated model using all 6 metrics
        tasks = []
        for entity in all_unique_entities:
            # Extract all metrics for this node
            entity_col_h = 'entity' if df_hcpu_snapshot is not None and 'entity' in df_hcpu_snapshot.columns else 'instance'
            entity_col_p = 'entity' if df_pcpu_snapshot is not None and 'entity' in df_pcpu_snapshot.columns else 'instance'
            entity_col_io = 'entity' if io_net_dataframes_snapshot and 'entity' in list(io_net_dataframes_snapshot.values())[0].columns else 'instance'
            
            df_host_cpu_node = None
            df_host_mem_node = None
            df_pod_cpu_node = None
            df_pod_mem_node = None
            df_disk_io_wait_node = None
            df_net_tx_bw_node = None
            
            if df_hcpu_snapshot is not None:
                host_cpu_filtered = df_hcpu_snapshot[df_hcpu_snapshot[entity_col_h].apply(canonical_identity) == entity]
                if not host_cpu_filtered.empty and 'timestamp' in host_cpu_filtered.columns and 'value' in host_cpu_filtered.columns:
                    df_host_cpu_node = host_cpu_filtered[['timestamp', 'value']].copy()
            
            if df_hmem_snapshot is not None:
                host_mem_filtered = df_hmem_snapshot[df_hmem_snapshot[entity_col_h].apply(canonical_identity) == entity]
                if not host_mem_filtered.empty and 'timestamp' in host_mem_filtered.columns and 'value' in host_mem_filtered.columns:
                    df_host_mem_node = host_mem_filtered[['timestamp', 'value']].copy()
            
            if df_pcpu_snapshot is not None:
                pod_cpu_filtered = df_pcpu_snapshot[df_pcpu_snapshot[entity_col_p].apply(canonical_identity) == entity]
                if not pod_cpu_filtered.empty and 'timestamp' in pod_cpu_filtered.columns and 'value' in pod_cpu_filtered.columns:
                    df_pod_cpu_node = pod_cpu_filtered[['timestamp', 'value']].copy()
            
            if df_pmem_snapshot is not None:
                pod_mem_filtered = df_pmem_snapshot[df_pmem_snapshot[entity_col_p].apply(canonical_identity) == entity]
                if not pod_mem_filtered.empty and 'timestamp' in pod_mem_filtered.columns and 'value' in pod_mem_filtered.columns:
                    df_pod_mem_node = pod_mem_filtered[['timestamp', 'value']].copy()
            
            if io_net_dataframes_snapshot:
                if 'DISK_IO_WAIT' in io_net_dataframes_snapshot:
                    disk_io_filtered = io_net_dataframes_snapshot['DISK_IO_WAIT'][io_net_dataframes_snapshot['DISK_IO_WAIT'][entity_col_io].apply(canonical_identity) == entity]
                    if not disk_io_filtered.empty and 'timestamp' in disk_io_filtered.columns and 'value' in disk_io_filtered.columns:
                        df_disk_io_wait_node = disk_io_filtered[['timestamp', 'value']].copy()
                
                if 'NET_TX_BW' in io_net_dataframes_snapshot:
                    net_tx_filtered = io_net_dataframes_snapshot['NET_TX_BW'][io_net_dataframes_snapshot['NET_TX_BW'][entity_col_io].apply(canonical_identity) == entity]
                    if not net_tx_filtered.empty and 'timestamp' in net_tx_filtered.columns and 'value' in net_tx_filtered.columns:
                        df_net_tx_bw_node = net_tx_filtered[['timestamp', 'value']].copy()
            
            # Only add task if we have at least 2 metrics
            available_count = sum(1 for df in [df_host_cpu_node, df_host_mem_node, df_pod_cpu_node, 
                                                df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node] if df is not None)
            if available_count >= 2:
                tasks.append((
                    entity,
                    df_host_cpu_node,
                    df_host_mem_node,
                    df_pod_cpu_node,
                    df_pod_mem_node,
                    df_disk_io_wait_node,
                    df_net_tx_bw_node
                ))
        
        # Process all tasks in parallel - ONE unified model per node
        from core.performance import time_loop_iteration
        
        # Create processor instance for unified mode (shared across all parallel tasks)
        # Note: Each worker will create its own processor instance, but we pass the same config
        processor_config = {
            'thresholds': {},  # Unified mode doesn't use per-signal thresholds
            'units': {},  # Unified mode doesn't use per-signal units
            'test_days': test_days,
            'horizon_days': horizon_days,
            'plot_dir': plot_dir,
            'force_retrain': force_retrain,
            'retrain_all': retrain_all,
            'df_host_cpu': df_hcpu_snapshot,
            'df_host_mem': df_hmem_snapshot,
            'df_pod_cpu': df_pcpu_snapshot,
            'df_pod_mem': df_pmem_snapshot,
            'io_net_dataframes': io_net_dataframes_snapshot,
            'unified_mode': True,  # Enable unified mode
            'manifest': manifest_snapshot,
            'retrain_targets': retrain_targets_set,
            'show_backtest': show_backtest,
            'forecast_mode': forecast_mode,
            'dump_csv_dir': dump_csv_dir,
            'enable_plots': enable_plots,
            'enable_forecast_plots': enable_forecast_plots,
            'enable_backtest_plots': enable_backtest_plots
        }
        
        def _process_with_timing(args):
            """Wrapper to add timing to each parallel task."""
            entity, df_host_cpu_node, df_host_mem_node, df_pod_cpu_node, \
            df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node = args
            
            with time_loop_iteration("unified_ensemble_node", 
                                     loop_name="Unified Ensemble Processing", 
                                     log_level=1, min_iterations=5):
                # Create processor instance for this task (each worker needs its own)
                processor = IONetworkEnsembleProcessor(**processor_config)
                # Use processor in unified mode
                item = (entity, df_host_cpu_node, df_host_mem_node, df_pod_cpu_node,
                       df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node)
                mode = 'forecast' if forecast_mode else 'training'
                return processor.process(item, mode=mode)
        
        processed_results = Parallel(n_jobs=n_workers, verbose=0)(
            delayed(_process_with_timing)(task) for task in tasks
        )
        
        # Process results and aggregate
        for proc_result in processed_results:
            if proc_result is None:
                continue
            
            # Update manifest with new/updated models
            # Processor returns 'model' key with the model if it was trained/updated
            if proc_result.get('model') is not None:
                key = proc_result.get('key')
                if key:
                    # Preserve existing manifest entry and update it
                    if key not in manifest:
                        manifest[key] = {}
                    manifest[key]['model'] = proc_result['model']
                    # Preserve/update last_update timestamp if present in proc_result
                    if 'last_update' in proc_result:
                        manifest[key]['last_update'] = proc_result['last_update']
                    manifest_changed = True
            
            # Collect crisis results
            if proc_result.get('crisis_result'):
                crisis_results.append(proc_result['crisis_result'])
            
            # Collect anomaly results
            if proc_result.get('anomaly_result'):
                anomaly_results.append(proc_result['anomaly_result'])
            
            # Collect backtest metrics
            if proc_result.get('backtest_metrics'):
                backtest_metrics_list.append(proc_result['backtest_metrics'])
            
            # Track retrained nodes
            if proc_result.get('retrained_node'):
                retrained_nodes.add(proc_result['retrained_node'])
        
        print()  # New line after progress indicator
        # Count only results that have actual data (not None and have model or backtest_metrics)
        # The function returns a dict with 'model', 'backtest_metrics', 'crisis_result', 'anomaly_result' keys
        successful_nodes = len([r for r in processed_results 
                                if r is not None and (r.get('model') is not None or r.get('backtest_metrics') is not None)])
        total_tasks = len(tasks)
        skipped_nodes = total_tasks - successful_nodes
        if skipped_nodes > 0:
            print(f"    ⚠ Note: {skipped_nodes} node(s) skipped due to insufficient data (use -v for details)")
        print(f"    ✓ Completed: {successful_nodes}/{total_tasks} unified models processed successfully")
    else:
        # Sequential processing - ONE unified model per node using all 6 metrics
        skipped_count = 0
        for entity in all_unique_entities:
            # Extract all metrics for this node
            entity_col_h = 'entity' if df_host_cpu is not None and 'entity' in df_host_cpu.columns else 'instance'
            entity_col_p = 'entity' if df_pod_cpu is not None and 'entity' in df_pod_cpu.columns else 'instance'
            entity_col_io = 'entity' if io_net_dataframes and 'entity' in list(io_net_dataframes.values())[0].columns else 'instance'
            
            df_host_cpu_node = None
            df_host_mem_node = None
            df_pod_cpu_node = None
            df_pod_mem_node = None
            df_disk_io_wait_node = None
            df_net_tx_bw_node = None
            
            if df_host_cpu is not None:
                host_cpu_filtered = df_host_cpu[df_host_cpu[entity_col_h].apply(canonical_identity) == entity]
                if not host_cpu_filtered.empty:
                    df_host_cpu_node = host_cpu_filtered[['timestamp', 'value']].copy()
            
            if df_host_mem is not None:
                host_mem_filtered = df_host_mem[df_host_mem[entity_col_h].apply(canonical_identity) == entity]
                if not host_mem_filtered.empty:
                    df_host_mem_node = host_mem_filtered[['timestamp', 'value']].copy()
            
            if df_pod_cpu is not None:
                pod_cpu_filtered = df_pod_cpu[df_pod_cpu[entity_col_p].apply(canonical_identity) == entity]
                if not pod_cpu_filtered.empty:
                    df_pod_cpu_node = pod_cpu_filtered[['timestamp', 'value']].copy()
            
            if df_pod_mem is not None:
                pod_mem_filtered = df_pod_mem[df_pod_mem[entity_col_p].apply(canonical_identity) == entity]
                if not pod_mem_filtered.empty:
                    df_pod_mem_node = pod_mem_filtered[['timestamp', 'value']].copy()
            
            if io_net_dataframes:
                if 'DISK_IO_WAIT' in io_net_dataframes:
                    disk_io_filtered = io_net_dataframes['DISK_IO_WAIT'][io_net_dataframes['DISK_IO_WAIT'][entity_col_io].apply(canonical_identity) == entity]
                    if not disk_io_filtered.empty:
                        df_disk_io_wait_node = disk_io_filtered[['timestamp', 'value']].copy()
                
                if 'NET_TX_BW' in io_net_dataframes:
                    net_tx_filtered = io_net_dataframes['NET_TX_BW'][io_net_dataframes['NET_TX_BW'][entity_col_io].apply(canonical_identity) == entity]
                    if not net_tx_filtered.empty:
                        df_net_tx_bw_node = net_tx_filtered[['timestamp', 'value']].copy()
            
            # Only process if we have at least 2 metrics
            available_count = sum(1 for df in [df_host_cpu_node, df_host_mem_node, df_pod_cpu_node, 
                                                df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node] if df is not None)
            if available_count < 2:
                skipped_count += 1
                continue
            
            # Create processor instance for unified mode (sequential path)
            processor = IONetworkEnsembleProcessor(
                thresholds={},  # Unified mode doesn't use per-signal thresholds
                units={},  # Unified mode doesn't use per-signal units
                test_days=test_days,
                horizon_days=horizon_days,
                plot_dir=plot_dir,
                force_retrain=force_retrain,
                retrain_all=retrain_all,
                df_host_cpu=df_host_cpu,
                df_host_mem=df_host_mem,
                df_pod_cpu=df_pod_cpu,
                df_pod_mem=df_pod_mem,
                io_net_dataframes=io_net_dataframes,
                unified_mode=True,  # Enable unified mode
                manifest=manifest,
                retrain_targets=retrain_targets_set,
                show_backtest=show_backtest,
                forecast_mode=forecast_mode,
                dump_csv_dir=dump_csv_dir,
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
            
            # Use processor in unified mode
            item = (entity, df_host_cpu_node, df_host_mem_node, df_pod_cpu_node,
                   df_pod_mem_node, df_disk_io_wait_node, df_net_tx_bw_node)
            mode = 'forecast' if forecast_mode else 'training'
            proc_result = processor.process(item, mode=mode)
            
            if proc_result is None:
                skipped_count += 1
                continue
            
            # Update manifest with new/updated models
            # Processor returns 'model' key with the model if it was trained/updated
            # In forecast mode, do NOT update manifest (only use cached models for predictions)
            # Model persistence is handled by --delta-training command
            if not forecast_mode and proc_result.get('model') is not None:
                key = proc_result.get('key')
                if key:
                    manifest[key] = {'model': proc_result['model']}
                    manifest_changed = True
            
            # Collect crisis results
            if proc_result.get('crisis_result'):
                crisis_results.append(proc_result['crisis_result'])
            
            # Collect anomaly results
            if proc_result.get('anomaly_result'):
                anomaly_results.append(proc_result['anomaly_result'])
            
            # Collect backtest metrics
            if proc_result.get('backtest_metrics'):
                backtest_metrics_list.append(proc_result['backtest_metrics'])
            
            # Track retrained nodes
            if proc_result.get('retrained_node'):
                retrained_nodes.add(proc_result['retrained_node'])
        
        # Print skipped count warning after sequential processing completes
        if skipped_count > 0:
            print(f"    ⚠ Note: {skipped_count} node(s) skipped due to insufficient data (use -v for details)")

    crisis_df = pd.DataFrame(crisis_results) if crisis_results else pd.DataFrame()
    anomaly_df = pd.DataFrame(anomaly_results) if anomaly_results else pd.DataFrame()
    print(f"\nEnsemble forecasts complete: {len(crisis_results)} crises, {len(anomaly_results)} anomalies flagged.")
    
    # Display healthy status if no crises or anomalies
    if crisis_df.empty and anomaly_df.empty:
        print("\n" + "="*80)
        print("✅ UNIFIED CORRELATED MODEL — SYSTEM HEALTH STATUS")
        print("="*80)
        print("All nodes are operating within normal parameters.")
        print("No crises predicted in the next 30 days.")
        print("No anomalies detected in system performance metrics.")
        print("\nSystem is healthy and stable across all monitored metrics:")
        print("  • Host CPU, Host Memory, Pod CPU, Pod Memory")
        print("  • Disk I/O Wait, Network Transmit Bandwidth")
        print("  • All cross-correlations are within expected ranges")
        print("="*80)
    
    # Display crisis results if any
    if not crisis_df.empty:
        print(f"\n{len(crisis_df)} UNIFIED CORRELATED MODEL CRISES DETECTED — ACTION REQUIRED:")
        print("="*80)
        print("System performance predicted to exceed 80% threshold (weighted combination of all metrics)")
        print("="*80)
        
        for idx, row in crisis_df.sort_values('hybrid_eta_days').iterrows():
            print(f"\n  Node: {row['node']}")
            print(f"  {'─'*76}")
            print(f"  Signal: {row.get('signal', 'System Performance')}")
            print(f"  Current: {row['current']} | ETA: {row['hybrid_eta_days']:.1f} days | Severity: {row['severity']}")
            
            # Show primary metric and top contributors
            if 'primary_metric' in row and pd.notna(row['primary_metric']):
                print(f"  Primary contributing metric: {row['primary_metric']}")
            
            if 'top_contributors' in row and row['top_contributors']:
                print(f"  Top contributing metrics:")
                for contrib in row['top_contributors']:
                    print(f"    • {contrib}")
            
            if 'metric_values' in row and row['metric_values']:
                print(f"  Current metric values:")
                for metric, value in row['metric_values'].items():
                    print(f"    • {metric.replace('_', ' ').title()}: {value}")
            
            if 'correlations' in row and row['correlations']:
                print(f"  Strong correlations detected:")
                for corr in row['correlations']:
                    print(f"    • {corr}")
            
            # Show root cause analysis (residual-to-feature correlation) if available
            if 'correlation_insights' in row and row['correlation_insights']:
                print(f"  Root cause (forecast error correlation):")
                for insight in row['correlation_insights']:
                    print(f"    • {insight}")
                if row.get('description'):
                    print(f"    → {row['description']}")
        
        print("\nSeverity Guide:")
        print("  • CRITICAL: System performance will exceed 80% within 3 days")
        print("  • WARNING:  System performance will exceed 80% within 7 days")
        print("  • SOON:     System performance will exceed 80% within 30 days")
    
    # Display anomaly results if any
    if not anomaly_df.empty:
        print(f"\n{len(anomaly_df)} UNIFIED CORRELATED MODEL ANOMALIES DETECTED:")
        print("="*80)
        print("System performance showing unusual patterns (multi-metric analysis)")
        print("="*80)
        
        # Print detailed descriptions with specific metrics
        for idx, row in anomaly_df.iterrows():
            if 'description' in row and pd.notna(row['description']):
                print(f"\n{row['description']}")
            else:
                # Fallback: construct description from available data
                print(f"\n  Node: {row['node']}")
                print(f"  {'─'*76}")
                print(f"  Signal: {row.get('signal', 'System Performance Anomaly')}")
                print(f"  Current: {row['current']} | Deviation: {row.get('deviation_pct', 0):.1f}% | Severity: {row['severity']}")
                
                if 'primary_metric' in row and pd.notna(row['primary_metric']):
                    print(f"  Primary contributing metric: {row['primary_metric']}")
                
                if 'top_contributors' in row and row['top_contributors']:
                    print(f"  Top contributing metrics:")
                    for contrib in row['top_contributors']:
                        print(f"    • {contrib}")
                
                if 'top_deviators' in row and row['top_deviators']:
                    print(f"  Metrics showing largest deviations:")
                    for dev in row['top_deviators']:
                        print(f"    • {dev}")
                
                if 'metric_values' in row and row['metric_values']:
                    print(f"  Current metric values:")
                    for metric, value in row['metric_values'].items():
                        print(f"    • {metric.replace('_', ' ').title()}: {value}")
                
                if 'correlations' in row and row['correlations']:
                    print(f"  Strong correlations detected:")
                    for corr in row['correlations']:
                        print(f"    • {corr}")
            
            print("-" * 80)
        
        # Also show technical summary table for reference
        if len(anomaly_df) > 0:
            print("\n" + "="*80)
            print("TECHNICAL SUMMARY (for detailed analysis):")
            tech_cols = ['node', 'signal', 'current', 'mae_ensemble', 'score', 'severity', 'deviation_pct']
            tech_cols = [c for c in tech_cols if c in anomaly_df.columns]
            print(anomaly_df[tech_cols].to_string(index=False))
    
    # Display backtest metrics when show_backtest is true or when models were retrained (but not in forecast mode)
    # In training mode (not forecast_mode), always show backtest metrics if available
    if (show_backtest or (retrained_nodes and not forecast_mode) or not forecast_mode) and backtest_metrics_list:
        print("\n" + "="*80)
        print("UNIFIED CORRELATED ENSEMBLE MODEL — BACKTEST RESULTS")
        print("\nSingle unified model per node:")
        print("  • Uses ALL available metrics as features (host_cpu, host_mem, pod_cpu, pod_mem, disk_io_wait, net_tx_bw)")
        print("  • Learns cross-correlations between all metrics")
        print("  • Predicts composite system performance metric")
        print("="*80)
        
        # Process each node (now only one model per node)
        for item in sorted(backtest_metrics_list, key=lambda x: x['node']):
            node = item['node']
            metrics = item['metrics']
            
            # Use format_backtest_metrics for consistent formatting (includes RMSE, SMAPE, Error column)
            # Note: format_backtest_metrics will print "Features Used" just above "Model Performance:"
            # Filter out LSTM if not available and LightGBM if disabled or identical to ARIMA
            filtered_metrics = metrics.copy()
            
            # Remove LSTM metrics if TensorFlow is not available
            if not LSTM_AVAILABLE:
                for key in ['mae_lstm', 'rmse_lstm', 'mape_lstm', 'confidence_lstm']:
                    filtered_metrics.pop(key, None)
            
            # Remove LightGBM metrics if disabled
            if not LIGHTGBM_ENABLED:
                for key in ['mae_lightgbm', 'rmse_lightgbm', 'mape_lightgbm', 'confidence_lightgbm']:
                    filtered_metrics.pop(key, None)
            else:
                # Check if LightGBM is identical to ARIMA (fallback case)
                mae_lightgbm = filtered_metrics.get('mae_lightgbm')
                mae_arima = filtered_metrics.get('mae_arima')
                if (mae_lightgbm is not None and not pd.isna(mae_lightgbm) and 
                    mae_arima is not None and not pd.isna(mae_arima) and 
                    abs(mae_lightgbm - mae_arima) < 1e-10):
                    # LightGBM is identical to ARIMA (fallback) - remove it
                    for key in ['mae_lightgbm', 'rmse_lightgbm', 'mape_lightgbm', 'confidence_lightgbm']:
                        filtered_metrics.pop(key, None)
            
            # Format using the unified formatter (signal is empty for unified correlated ensemble)
            # This already includes Train/Test Split, so no need to print it again
            format_backtest_metrics(
                metrics=filtered_metrics,
                context={'node': node, 'signal': ''},
                format_type='ensemble'
            )
        
        # Add summary showing correlation benefits
        print("\n" + "─"*80)
        print("UNIFIED CORRELATED MODEL SUMMARY:")
        total_models = len(backtest_metrics_list)
        models_with_features = sum(1 for item in backtest_metrics_list if item['metrics'].get('features_used') and len(item['metrics'].get('features_used', [])) > 0)
        avg_features = sum(len(item['metrics'].get('features_used', [])) for item in backtest_metrics_list if item['metrics'].get('features_used')) / max(models_with_features, 1)
        
        print(f"  • {total_models} unified correlated ensemble models trained (one per node)")
        print(f"  • {models_with_features}/{total_models} models using all 6 metrics as features (avg {avg_features:.1f} features per model)")
        print(f"  • Single model per node learns all cross-correlations:")
        print(f"    - CPU ↔ I/O wait: High CPU usage correlates with I/O bottlenecks")
        print(f"    - Memory ↔ Network: Memory pressure affects network performance")
        print(f"    - Pod ↔ Host: Pod resource usage impacts host resource availability")
        print(f"    - I/O ↔ Network: Disk I/O and network bandwidth compete for system resources")
        print(f"  • Unified model captures system-wide relationships for better prediction accuracy")
    
    # Summary of retraining
    if retrain_targets and all_unique_nodes:
        print(f"\nAvailable nodes in data ({len(all_unique_nodes)} total):")
        for node in sorted(all_unique_nodes):
            print(f"  • {node}")
    
    if retrain_targets:
        # Check for "all" flag
        if '__RETRAIN_ALL__' in retrain_targets:
            print(f"\nRetrain Summary:")
            print(f"  Requested targets: all")
            if retrained_nodes:
                print(f"  ✓ Retrained all nodes/signals: {len(retrained_nodes)}")
            else:
                print(f"  ⚠️  No nodes/signals were retrained")
        else:
            node_targets = {t for t in retrain_targets if '|' not in t and '_' not in t}
            # Show summary if we have retrain targets (even if filtered node_targets is empty)
            if retrain_targets:
                if retrained_nodes:
                    # Show success summary
                    if node_targets:
                        print(f"\nRetrain Summary:")
                        print(f"  Requested targets: {', '.join(sorted(node_targets))}")
                        print(f"  ✓ Retrained nodes: {', '.join(sorted(retrained_nodes))}")
                else:
                    # Show warning when nothing matched
                    print(f"\n" + "="*80)
                    print("DISK I/O + NETWORK — RETRAIN SUMMARY")
                    print("="*80)
                    # Show all requested targets (including those with underscores)
                    all_targets = {t for t in retrain_targets if t != '__RETRAIN_ALL__'}
                    print(f"\n⚠️  No nodes/signals matched the retrain targets")
                    print(f"  Requested targets: {', '.join(sorted(all_targets))}")
                    if all_unique_nodes:
                        print(f"\n  Available nodes ({len(all_unique_nodes)} total):")
                        for node in sorted(all_unique_nodes):
                            print(f"    • {node}")
                    print(f"\n  Note: Using cached models (if available) for predictions.")
                    print(f"  To retrain all I/O and network models, use: --io-net-retrain all")
                    print(f"  To retrain specific nodes, use: --io-net-retrain host02,host03")
                    print(f"  To retrain specific signals, use: --io-net-retrain host02:DISK_IO_WAIT,worker01:NET_TX_BW")
            
            # Check which targets didn't match
            matched_targets = set()
            for retrained in retrained_nodes:
                # Format is "node (entity)" where node is like "hostname (IP)"
                # So full format is "hostname (IP) (canonical_name)"
                if '(' in retrained and ')' in retrained:
                    # Extract entity (last part in parentheses)
                    entity_match = retrained.split('(')[-1].rstrip(')').strip()
                    # Extract node display (everything before last parentheses)
                    node_display = retrained.rsplit('(', 1)[0].strip()
                    # Extract IP from node display if present
                    node_ip = None
                    if '(' in node_display and ')' in node_display:
                        node_ip = node_display.split('(')[1].split(')')[0].strip()
                else:
                    entity_match = retrained
                    node_display = retrained
                    node_ip = None
                
                for target in node_targets:
                    if target in matched_targets:
                        continue
                    target_canon = canonical_identity(target)
                    # Check entity match
                    if target_canon == entity_match:
                        matched_targets.add(target)
                        continue
                    # Try DNS resolution with domain suffixes (only if target looks like hostname)
                    if looks_like_hostname(target) and node_ip:
                        target_variants = [target] + [f"{target}{d}" for d in DNS_DOMAIN_SUFFIXES if d and not target.endswith(d)]
                        for target_var in target_variants:
                            try:
                                target_ip = socket.gethostbyname(target_var)
                                if target_ip == node_ip:
                                    matched_targets.add(target)
                                    break
                            except:
                                pass
                        if target in matched_targets:
                            continue
            
            unmatched_targets = node_targets - matched_targets
            if unmatched_targets:
                print(f"  ⚠️  Unmatched targets: {', '.join(sorted(unmatched_targets))}")
                for target in unmatched_targets:
                    # Only try DNS resolution if target looks like a hostname
                    if looks_like_hostname(target):
                        target_variants = [target] + [f"{target}{d}" for d in DNS_DOMAIN_SUFFIXES if d and not target.endswith(d)]
                        resolved = False
                        for target_var in target_variants:
                            try:
                                target_ip = socket.gethostbyname(target_var)
                                print(f"      {target} ({target_var}) resolves to {target_ip}")
                                # Check if this IP exists in any of the available nodes
                                ip_found = False
                                for node_str in all_unique_nodes:
                                    if f"({target_ip})" in node_str:
                                        print(f"        → IP found in data as: {node_str}")
                                        ip_found = True
                                        break
                                if not ip_found:
                                    print(f"        → IP {target_ip} not found in any node in data")
                                resolved = True
                                break
                            except Exception as e:
                                pass
                        if not resolved:
                            print(f"      {target} DNS resolution failed (tried: {', '.join(target_variants)})")
                    else:
                        print(f"      {target} does not look like a valid hostname or IP address")
    
    return crisis_df, anomaly_df, manifest, manifest_changed

# ----------------------------------------------------------------------
# 8.4. ALERT DISPATCHING
# ----------------------------------------------------------------------
def summarize_alert_counts(disk_alerts, crisis_df, anomaly_df, anomalies_df, classification_anomalies_df=None, host_pressure_df=None, include_samples=True, sample_limit=5):
    """Summarize all alerts and return a summary dict with counts and sample records."""
    # Use a flat structure so webhook consumers can parse without nesting lookups.
    summary = {
        'timestamp': datetime.now().isoformat(),
        'disk': {'critical': 0, 'warning': 0, 'soon': 0, 'total': 0, 'samples': []},
        'io_network_crisis': {'total': 0, 'samples': []},
        'io_network_anomaly': {'total': 0, 'samples': []},
        'golden_anomaly': {'total': 0, 'samples': []},
        'classification_anomaly': {'total': 0, 'samples': []},
        'host_pressure': {'total': 0, 'samples': []}
    }
    
    # Disk alerts (exclude OK status)
    if disk_alerts is not None and not disk_alerts.empty:
        # Normalize alert column - handle both string and numeric types
        alerts_series = disk_alerts['alert'].astype(str).fillna('').str.strip()
        alerts_upper = alerts_series.str.upper()
        
        # Verbose logging: display unique alert values for diagnostics
        if should_verbose():
            unique_alerts = alerts_series.unique()
            print(f"DEBUG: Unique alert values in disk_alerts: {unique_alerts}")
        
        # Keep anything that is not strictly "OK" (case-insensitive)
        non_ok_mask = alerts_upper != 'OK'
        non_ok_alerts = disk_alerts[non_ok_mask].copy() if non_ok_mask.any() else pd.DataFrame()
        
        if not non_ok_alerts.empty:
            alerts_filtered_upper = non_ok_alerts['alert'].astype(str).fillna('').str.strip().str.upper()
            critical_mask = alerts_filtered_upper.str.contains('CRITICAL', case=False, na=False)
            warning_mask = alerts_filtered_upper.str.contains('WARNING', case=False, na=False)
            soon_mask = alerts_filtered_upper.str.contains('SOON', case=False, na=False)
            
            summary['disk']['critical'] = int(critical_mask.sum())
            summary['disk']['warning'] = int(warning_mask.sum())
            summary['disk']['soon'] = int(soon_mask.sum())
            summary['disk']['total'] = len(non_ok_alerts)
            
            if should_verbose():
                print(f"DEBUG: Disk alert counts - Critical: {summary['disk']['critical']}, Warning: {summary['disk']['warning']}, Soon: {summary['disk']['soon']}, Total: {summary['disk']['total']}")
            
            if include_samples:
                cols = ['instance', 'mountpoint', 'current_%', 'days_to_90pct',
                        'ensemble_eta', 'linear_eta', 'prophet_eta', 'alert']
                cols = [c for c in cols if c in non_ok_alerts.columns]
                sort_field = 'days_to_90pct' if 'days_to_90pct' in non_ok_alerts.columns else None
                def pick(mask):
                    if not mask.any():
                        return pd.DataFrame(columns=cols if cols else non_ok_alerts.columns)
                    subset = non_ok_alerts.loc[mask, cols].copy() if cols else non_ok_alerts.loc[mask].copy()
                    if sort_field and sort_field in subset.columns:
                        subset = subset.sort_values(sort_field, ascending=True, na_position='last')
                    return subset
                sample_frames = [
                    pick(critical_mask),
                    pick(warning_mask),
                    pick(soon_mask)
                ]
                # Filter out empty dataframes before concatenating
                sample_frames = [df for df in sample_frames if not df.empty]
                if sample_frames:
                    top_alerts = pd.concat(sample_frames).drop_duplicates().head(sample_limit)
                    summary['disk']['samples'] = top_alerts.to_dict('records') if not top_alerts.empty else []
                else:
                    summary['disk']['samples'] = []
    
    # I/O + Network Crisis
    if crisis_df is not None and not crisis_df.empty:
        summary['io_network_crisis']['total'] = len(crisis_df)
        if include_samples:
            crisis_cols = ['node', 'signal', 'severity', 'hybrid_eta_days', 'current', 'mae_ensemble']
            crisis_cols = [c for c in crisis_cols if c in crisis_df.columns]
            crisis_sample = crisis_df[crisis_cols].head(sample_limit) if crisis_cols else crisis_df.head(sample_limit)
            summary['io_network_crisis']['samples'] = crisis_sample.to_dict('records')
    
    # I/O + Network Anomaly
    if anomaly_df is not None and not anomaly_df.empty:
        summary['io_network_anomaly']['total'] = len(anomaly_df)
        if include_samples:
            anomaly_cols = ['node', 'signal', 'severity', 'score', 'mae_ensemble']
            anomaly_cols = [c for c in anomaly_cols if c in anomaly_df.columns]
            anomaly_sample = anomaly_df[anomaly_cols].head(sample_limit) if anomaly_cols else anomaly_df.head(sample_limit)
            summary['io_network_anomaly']['samples'] = anomaly_sample.to_dict('records')
    
    # Golden Anomaly
    if anomalies_df is not None and not anomalies_df.empty:
        summary['golden_anomaly']['total'] = len(anomalies_df)
        if include_samples:
            golden_cols = ['node', 'signal', 'severity', 'detected_at']
            golden_cols = [c for c in golden_cols if c in anomalies_df.columns]
            golden_sample = anomalies_df[golden_cols].head(sample_limit) if golden_cols else anomalies_df.head(sample_limit)
            summary['golden_anomaly']['samples'] = golden_sample.to_dict('records')
    
    # Classification Anomalies (anomalous nodes)
    if classification_anomalies_df is not None and not classification_anomalies_df.empty:
        summary['classification_anomaly']['total'] = len(classification_anomalies_df)
        if include_samples:
            class_cols = ['instance', 'host_cpu', 'host_mem', 'pod_cpu', 'pod_mem', 'severity', 'signal', 'detected_at']
            class_cols = [c for c in class_cols if c in classification_anomalies_df.columns]
            class_sample = classification_anomalies_df[class_cols].head(sample_limit) if class_cols else classification_anomalies_df.head(sample_limit)
            summary['classification_anomaly']['samples'] = class_sample.to_dict('records')
    
    # Host Pressure (high host usage with low pod usage)
    if host_pressure_df is not None and not host_pressure_df.empty:
        # Host pressure is lower severity but useful when correlating noisy dashboards.
        summary['host_pressure']['total'] = len(host_pressure_df)
        if include_samples:
            pressure_cols = ['instance', 'host_cpu', 'host_mem', 'severity', 'signal', 'detected_at']
            pressure_cols = [c for c in pressure_cols if c in host_pressure_df.columns]
            pressure_sample = host_pressure_df[pressure_cols].head(sample_limit) if pressure_cols else host_pressure_df.head(sample_limit)
            summary['host_pressure']['samples'] = pressure_sample.to_dict('records')
    
    # Summary text for webhook consumers
    summary['summary_text'] = (
        f"Disk → {summary['disk']['critical']} critical, {summary['disk']['warning']} warning, "
        f"{summary['disk']['soon']} soon | "
        f"I/O+Network Crisis → {summary['io_network_crisis']['total']} | "
        f"I/O+Network Anomaly → {summary['io_network_anomaly']['total']} | "
        f"Golden Signals → {summary['golden_anomaly']['total']} | "
        f"Classification Anomalies → {summary['classification_anomaly']['total']} | "
        f"Host Pressure → {summary['host_pressure']['total']}"
    )
    
    return summary

def post_alert_webhook(webhook_url, summary):
    """Send alert summary to HTTP webhook."""
    try:
        response = requests.post(
            webhook_url,
            json=summary,
            headers={'Content-Type': 'application/json'},
            timeout=10
        )
        response.raise_for_status()
        print(f"✓ Alert webhook sent → {webhook_url} (status: {response.status_code})")
        return True
    except Exception as e:
        print(f"✗ Alert webhook failed → {webhook_url}: {e}")
        return False

def push_to_pushgateway(pushgateway_url, summary):
    """Push alert metrics to Prometheus Pushgateway."""
    try:
        # Format metrics for Pushgateway
        metrics = []
        metrics.append(f"metrics_ai_disk_alerts_critical {summary['disk']['critical']}")
        metrics.append(f"metrics_ai_disk_alerts_warning {summary['disk']['warning']}")
        metrics.append(f"metrics_ai_disk_alerts_soon {summary['disk']['soon']}")
        metrics.append(f"metrics_ai_disk_alerts_total {summary['disk']['total']}")
        metrics.append(f"metrics_ai_io_network_crisis_total {summary['io_network_crisis']['total']}")
        metrics.append(f"metrics_ai_io_network_anomaly_total {summary['io_network_anomaly']['total']}")
        metrics.append(f"metrics_ai_golden_anomaly_total {summary['golden_anomaly']['total']}")
        metrics.append(f"metrics_ai_classification_anomaly_total {summary['classification_anomaly']['total']}")
        metrics.append(f"metrics_ai_host_pressure_total {summary['host_pressure']['total']}")
        
        payload = '\n'.join(metrics) + '\n'
        
        response = requests.post(
            f"{pushgateway_url}/metrics/job/metrics_ai",
            data=payload,
            timeout=10
        )
        response.raise_for_status()
        print(f"✓ Metrics pushed to Pushgateway → {pushgateway_url} (status: {response.status_code})")
        return True
    except Exception as e:
        print(f"✗ Pushgateway push failed → {pushgateway_url}: {e}")
        return False

def dispatch_alerts(disk_alerts, crisis_df, anomaly_df, anomalies_df, classification_anomalies_df=None, host_pressure_df=None, alert_webhook=None, pushgateway_url=None, sli_slo_results=None):
    """Dispatch alerts to webhook and/or Pushgateway."""
    if alert_webhook is None and pushgateway_url is None:
        return
    
    if should_verbose():
        print(f"\n[VERBOSE] disk_alerts type: {type(disk_alerts)}")
    if disk_alerts is not None and hasattr(disk_alerts, 'empty'):
        print(f"DEBUG: disk_alerts.empty: {disk_alerts.empty}")
        print(f"DEBUG: disk_alerts.shape: {disk_alerts.shape if hasattr(disk_alerts, 'shape') else 'N/A'}")
        if not disk_alerts.empty and 'alert' in disk_alerts.columns:
            print(f"DEBUG: Unique alert values: {disk_alerts['alert'].unique()}")
            print(f"DEBUG: Alert value counts:\n{disk_alerts['alert'].value_counts()}")
            # Show first few rows
            print(f"DEBUG: First 3 rows of disk_alerts:\n{disk_alerts.head(3).to_string()}")
    
    summary = summarize_alert_counts(disk_alerts, crisis_df, anomaly_df, anomalies_df, classification_anomalies_df, host_pressure_df)
    
    # Add SLI/SLO results to summary if available
    if sli_slo_results:
        summary['sli_slo'] = {
            'results': sli_slo_results,
            'budget_at_risk_count': sum(1 for r in sli_slo_results if r.get('budget_at_risk', False)),
            'non_compliant_count': sum(1 for r in sli_slo_results if r.get('compliance_percent', 100) < r.get('slo_target', 100))
        }
    
    total_alerts = (
        summary['disk']['total'] +
        summary['io_network_crisis']['total'] +
        summary['io_network_anomaly']['total'] +
        summary['golden_anomaly']['total'] +
        summary['classification_anomaly']['total'] +
        summary['host_pressure']['total']
    )
    
    # Add SLI/SLO budget at risk to total alerts if applicable
    if sli_slo_results:
        budget_at_risk_count = sum(1 for r in sli_slo_results if r.get('budget_at_risk', False))
        if budget_at_risk_count > 0:
            print(f"SLI/SLO Error Budgets at Risk: {budget_at_risk_count}")
    
    # Display alert summary for operational visibility
    print(f"\n{'='*80}")
    if total_alerts > 0:
        print(f"ALERT SUMMARY (Total: {total_alerts})")
    else:
        print("ALERT SUMMARY (No actionable alerts - all OK)")
    print(f"{'='*80}")
    print(f"Disk Alerts: {summary['disk']['critical']} CRITICAL, {summary['disk']['warning']} WARNING, {summary['disk']['soon']} SOON (Total non-OK: {summary['disk']['total']})")
    print(f"I/O+Network Crisis: {summary['io_network_crisis']['total']}")
    print(f"I/O+Network Anomaly: {summary['io_network_anomaly']['total']}")
    print(f"Golden Anomaly: {summary['golden_anomaly']['total']}")
    print(f"Classification Anomalies: {summary['classification_anomaly']['total']}")
    print(f"Host Pressure: {summary['host_pressure']['total']}")
    
    # Only send webhook if there are actionable alerts (non-OK)
    if total_alerts > 0:
        if alert_webhook:
            post_alert_webhook(alert_webhook, summary)
        
        if pushgateway_url:
            push_to_pushgateway(pushgateway_url, summary)
    else:
        print("Skipping webhook dispatch - no actionable alerts (all OK)")

# ----------------------------------------------------------------------
# 8.5. FORECAST MODE (lightweight, frequent runs)
# ----------------------------------------------------------------------

# Import forecast mode runner
from cli.forecast_runner import run_forecast_mode
from cli.delta_training_runner import run_delta_training
from cli.arg_parser import (
    parse_cli_args,
    parse_plot_argument,
    parse_disk_retrain_targets,
    parse_io_net_retrain_targets
)
from core.storage import (
    load_disk_manifest,
    save_disk_manifest,
    load_io_net_manifest,
    save_io_net_manifest
)
from models.io_network_ensemble_processor import IONetworkEnsembleProcessor

if __name__ == "__main__":
    # Print module availability warnings once at startup (before parallel processing)
    if not LSTM_AVAILABLE:
        print("TensorFlow not found. LSTM disabled. Install with: pip install tensorflow-cpu")
    if not LIGHTGBM_AVAILABLE:
        # LightGBM warning already printed at import time, but check if it was suppressed
        pass  # Already printed at module level
    # Print plotly warning if detected during Prophet import
    if '_prophet_import_output' in globals() and 'plotly' in _prophet_import_output.lower():
        print("Importing plotly failed. Interactive plots will not work.")
    
    args = parse_cli_args()
    csv_dump_dir = args.dump_csv
    
    # Override MAX_WORKER_THREADS if --parallel flag is provided
    # Direct assignment to module-level variables (__main__ is the metrics module when run as script)
    if args.parallel is not None:
        if args.parallel < 1:
            print(f"⚠️  Warning: --parallel value must be >= 1, got {args.parallel}. Using 1 worker.")
            MAX_WORKER_THREADS = 1
            CLI_PARALLEL_OVERRIDE = 1
        else:
            MAX_WORKER_THREADS = args.parallel
            CLI_PARALLEL_OVERRIDE = args.parallel
    
    # Override HORIZON_MIN if --forecast-horizon flag is provided
    horizon_override = None
    if args.forecast_horizon:
        horizon_map = {
            "realtime": 15,      # 15 minutes - short-term real-time decisions
            "neartime": 180,     # 3 hours - near-term planning
            "future": 10080      # 7 days - long-term capacity planning
        }
        horizon_override = horizon_map[args.forecast_horizon]
        HORIZON_MIN = horizon_override
        print(f"Forecast horizon override: {args.forecast_horizon} = {horizon_override} minutes ({horizon_override//60}h {horizon_override%60}m)")
    
    # Delta training mode: update stale models
    if args.delta_training:
        if args.quiet:
            VERBOSE_LEVEL = 0
        else:
            VERBOSE_LEVEL = max(VERBOSE_LEVEL, args.verbose)
        
        # Parse plot arguments
        plot_forecast, plot_backtest = parse_plot_argument(args.plot)
        enable_forecast_plots = plot_forecast
        enable_backtest_plots = plot_backtest
        enable_plots = plot_forecast or plot_backtest
        
        # Get model types to update
        model_types = args.model_type if args.model_type else None
        
        # Run delta training
        run_delta_training(
            model_types=model_types,
            force_update=args.force_update,
            config_path=args.model_config,
            enable_plots=enable_plots,
            enable_forecast_plots=enable_forecast_plots,
            enable_backtest_plots=enable_backtest_plots
        )
        sys.exit(0)
    
    # Forecast mode: lightweight, frequent runs
    if args.forecast:
        if args.quiet:
            VERBOSE_LEVEL = 0
        else:
            VERBOSE_LEVEL = max(VERBOSE_LEVEL, args.verbose)
        
        # In forecast mode: only generate plots if --plot is specified
        plot_forecast, plot_backtest = parse_plot_argument(args.plot)
        enable_forecast_plots = plot_forecast
        enable_backtest_plots = plot_backtest
        enable_plots = plot_forecast or plot_backtest
        
        # Handle continuous runs with --interval
        if args.interval > 0:
            print(f"Running forecast mode continuously with {args.interval}s interval")
            print("Press Ctrl+C to stop")
            iteration = 0
            try:
                while True:
                    iteration += 1
                    print(f"\n{'='*80}")
                    print(f"Forecast Run #{iteration} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"{'='*80}")
                    run_forecast_mode(alert_webhook=args.alert_webhook, pushgateway_url=args.pushgateway, csv_dump_dir=csv_dump_dir, sli_slo_config_path=args.sli_slo_config, enable_plots=enable_plots, enable_forecast_plots=enable_forecast_plots, enable_backtest_plots=enable_backtest_plots, horizon_min=horizon_override, show_backtest=show_backtest, show_all_anomalies=getattr(args, 'show_all_anomalies', False))
                    if args.interval > 0:
                        print(f"\nWaiting {args.interval} seconds until next run...")
                        time.sleep(args.interval)
            except KeyboardInterrupt:
                print("\n\nForecast mode stopped by user")
                sys.exit(0)
        else:
            # Single run
            show_backtest = args.show_backtest or plot_backtest
            run_forecast_mode(alert_webhook=args.alert_webhook, pushgateway_url=args.pushgateway, csv_dump_dir=csv_dump_dir, sli_slo_config_path=args.sli_slo_config, enable_plots=enable_plots, enable_forecast_plots=enable_forecast_plots, enable_backtest_plots=enable_backtest_plots, horizon_min=horizon_override, show_backtest=show_backtest, show_all_anomalies=getattr(args, 'show_all_anomalies', False))
        sys.exit(0)
    
    # Normal mode: training or pre-trained with full analysis
    force_training = args.training_mode
    FORCE_TRAINING_RUN = force_training
    if args.quiet:
        VERBOSE_LEVEL = 0
    else:
        VERBOSE_LEVEL = max(VERBOSE_LEVEL, args.verbose)

    refresh_dynamic_aliases()

    print_config_summary()
    print_cpu_info(cli_override=CLI_PARALLEL_OVERRIDE)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting Dual-Layer + LSTM AI\n")
    mode_label = "TRAINING" if force_training else "PRE-TRAINED"
    print(f"Execution mode: {mode_label}")
    
    # Plot generation logic: ONLY controlled via --plot flag
    # - --plot forecast → only forecast plots
    # - --plot backtest → only backtest plots
    # - --plot both → both plots
    # - No --plot → no plots
    plot_forecast, plot_backtest = parse_plot_argument(args.plot)
    enable_forecast_plots = plot_forecast
    enable_backtest_plots = plot_backtest
    enable_plots = plot_forecast or plot_backtest
    show_backtest = args.show_backtest or plot_backtest
    disk_retrain_targets = parse_disk_retrain_targets(args.disk_retrain)
    disk_manifest = load_disk_manifest(DISK_MODEL_MANIFEST_PATH)
    io_net_manifest = load_io_net_manifest(IO_NET_MODEL_MANIFEST_PATH)
    io_net_retrain_targets = parse_io_net_retrain_targets(args.io_net_retrain)

    # ====================== IDENTIFY KUBERNETES VS STANDALONE NODES ======================
    # Include 'cluster' in by() clause to preserve cluster labels if they exist
    # If cluster label doesn't exist, it will be ignored (won't break the query)
    q_host_cpu = '1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) by (instance, cluster)'
    q_host_mem = '(node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes) / node_memory_MemTotal_bytes'
    q_pod_cpu = 'sum(rate(container_cpu_usage_seconds_total{container!="POD",container!=""}[5m])) by (instance, cluster)'
    q_pod_mem = 'sum(container_memory_working_set_bytes{container!="POD",container!=""}[5m]) by (instance, cluster)'

    with time_block("data_fetching_preprocessing", log_level=1):
        df_hcpu = fetch_and_preprocess_data(q_host_cpu)
        df_hmem = fetch_and_preprocess_data(q_host_mem)
        df_pcpu = fetch_and_preprocess_data(q_pod_cpu)
        df_pmem = fetch_and_preprocess_data(q_pod_mem)
        
        # Alias resolution and entity canonicalization
        augment_aliases_from_dns(df_hcpu, df_pcpu)
        infer_aliases_from_timeseries(df_hcpu, df_pcpu)
        recanonicalize_entities(df_hcpu, df_hmem, df_pcpu, df_pmem)
        topology_info = summarize_instance_roles(df_hcpu, df_pcpu)
        hosts_with_pods_from_topology = set(topology_info.get('hosts_with_pods', []))
        
        # Identify clusters to understand which nodes belong to which Kubernetes cluster
        cluster_map = identify_clusters(df_hcpu, df_hmem, df_pcpu, df_pmem, lookback_hours=LOOKBACK_HOURS)
    
    # Group entities by cluster
    def get_entity_set(df):
        if df.empty:
            return set()
        entity_col = 'entity' if 'entity' in df.columns else 'instance'
        return set(df[entity_col].unique())
    
    # Group entities by cluster using shared function to avoid duplication
    from core.cluster_identifier import group_entities_by_cluster
    k8s_clusters, standalone_entities, unknown_cluster_entities = group_entities_by_cluster(
        df_hcpu, df_pcpu, cluster_map
    )
    
    # If we have nodes with pods but no clusters identified, check if they're all being classified as standalone
    # This can happen if identify_clusters isn't finding pods or if entity matching is failing
    # Use the topology snapshot to find hosts with pods that were misclassified as standalone
    if not k8s_clusters and hosts_with_pods_from_topology:
        # Check if any hosts with pods (from topology) are in standalone
        standalone_but_has_pods = hosts_with_pods_from_topology & standalone_entities
        if standalone_but_has_pods:
            # These nodes have pods but were classified as standalone - create an inferred cluster for them
            log_verbose(f"  [INFO] Found {len(standalone_but_has_pods)} nodes with pods classified as standalone - creating inferred cluster", level=1)
            k8s_clusters['inferred_cluster_0'] = standalone_but_has_pods
            # Remove them from standalone
            standalone_entities = standalone_entities - standalone_but_has_pods
    
    # Debug: Print what cluster_map contains
    if VERBOSE_LEVEL >= 2:
        print(f"\n[DEBUG] Cluster map contents:")
        for entity, cluster_id in sorted(cluster_map.items()):
            print(f"  {entity} -> {cluster_id}")
        print(f"[DEBUG] k8s_clusters keys: {sorted(k8s_clusters.keys())}")
    
    print(f"\nNode Classification:")
    print(f"  • Kubernetes clusters: {len(k8s_clusters)}")
    for cluster_id, entities in sorted(k8s_clusters.items()):
        cluster_display = "inferred" if cluster_id.startswith('inferred_cluster') else cluster_id
        print(f"    - Cluster '{cluster_display}': {len(entities)} nodes")
    if unknown_cluster_entities:
        print(f"  • Kubernetes nodes (cluster unknown): {len(unknown_cluster_entities)}")
    print(f"  • Standalone nodes (no pods): {len(standalone_entities)}")
    
    # Import shared utility function to avoid duplication
    from core.utils import combine_host_pod
    
    # ====================== KUBERNETES CLUSTER MODELS (Host + Pod per cluster) ======================
    k8s_cluster_forecasts = {}  # cluster_id -> forecast
    k8s_cluster_metrics = {}    # cluster_id -> metrics
    k8s_cluster_saved = {}      # cluster_id -> was_saved
    k8s_host_fc = None  # Combined host forecast for all K8s nodes (for divergence)
    
    # If we have unknown_cluster entities (nodes with pods but no cluster ID), treat them as a cluster
    # This ensures Kubernetes processing happens even when clusters aren't explicitly identified
    if unknown_cluster_entities and not k8s_clusters:
        # Create a temporary cluster entry for unknown_cluster entities
        # This will be processed separately but allows the Kubernetes section to be shown
        k8s_clusters['unknown_cluster'] = unknown_cluster_entities
    
    if k8s_clusters:
        print("\n" + "="*80)
        print("KUBERNETES CLUSTER MODELS (Host + Pod data per cluster)")
        horizon_hours = HORIZON_MIN // 60
        horizon_mins = HORIZON_MIN % 60
        horizon_display = f"{horizon_hours}h {horizon_mins}m" if horizon_hours > 0 else f"{horizon_mins}m"
        print(f"Forecasts CPU and memory usage per Kubernetes cluster ({horizon_display} lookahead)")
        print("Monitors: Host CPU, Host Memory, Pod CPU, Pod Memory (combined per cluster)")
        print("="*80 + "\n")
        
        entity_col_h = 'entity' if 'entity' in df_hcpu.columns else 'instance'
        entity_col_p = 'entity' if 'entity' in df_pcpu.columns else 'instance'
        
        def _process_single_cluster_training(cluster_id, cluster_entities, df_hcpu_snapshot, df_hmem_snapshot,
                                              df_pcpu_snapshot, df_pmem_snapshot, entity_col_h, entity_col_p,
                                              force_training, show_backtest, csv_dump_dir, enable_plots,
                                              enable_forecast_plots, enable_backtest_plots):
            """Process a single cluster for training mode."""
            # Suppress warnings in parallel workers
            import warnings
            import logging
            warnings.simplefilter("ignore")
            try:
                logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
                logging.getLogger("prophet").setLevel(logging.WARNING)
            except:
                pass
            
            try:
                # Filter data to this cluster's nodes
                # OPTIMIZATION: Use direct filtering on canonical entity column instead of .apply()
                # The 'entity' column is already canonicalized by recanonicalize_entities()
                df_hcpu_cluster = df_hcpu_snapshot[df_hcpu_snapshot[entity_col_h].isin(cluster_entities)].copy()
                df_hmem_cluster = df_hmem_snapshot[df_hmem_snapshot[entity_col_h].isin(cluster_entities)].copy()
                df_pcpu_cluster = df_pcpu_snapshot[df_pcpu_snapshot[entity_col_p].isin(cluster_entities)].copy()
                df_pmem_cluster = df_pmem_snapshot[df_pmem_snapshot[entity_col_p].isin(cluster_entities)].copy()
                
                # Combine host + pod data for this cluster (for target metric)
                host_agg_cpu = df_hcpu_cluster.groupby('timestamp')['value'].mean().reset_index(name='host')
                pod_agg_cpu = df_pcpu_cluster.groupby('timestamp')['value'].mean().reset_index(name='pod')
                combined_cpu = pd.merge(host_agg_cpu, pod_agg_cpu, on='timestamp', how='outer')
                combined_cpu['value'] = (combined_cpu['host'].fillna(0) + combined_cpu['pod'].fillna(0)) / 2
                combined_cpu.loc[combined_cpu['host'].isna(), 'value'] = combined_cpu.loc[combined_cpu['host'].isna(), 'pod']
                combined_cpu.loc[combined_cpu['pod'].isna(), 'value'] = combined_cpu.loc[combined_cpu['pod'].isna(), 'host']
                df_combined_cpu = combined_cpu[['timestamp', 'value']]
                
                host_agg_mem = df_hmem_cluster.groupby('timestamp')['value'].mean().reset_index(name='host')
                pod_agg_mem = df_pmem_cluster.groupby('timestamp')['value'].mean().reset_index(name='pod')
                combined_mem = pd.merge(host_agg_mem, pod_agg_mem, on='timestamp', how='outer')
                combined_mem['value'] = (combined_mem['host'].fillna(0) + combined_mem['pod'].fillna(0)) / 2
                combined_mem.loc[combined_mem['host'].isna(), 'value'] = combined_mem.loc[combined_mem['host'].isna(), 'pod']
                combined_mem.loc[combined_mem['pod'].isna(), 'value'] = combined_mem.loc[combined_mem['pod'].isna(), 'host']
                df_combined_mem = combined_mem[['timestamp', 'value']]
                
                if df_combined_cpu.empty or df_combined_mem.empty:
                    return {'cluster_id': cluster_id, 'forecast': None, 'metrics': None, 'saved': False, 'error': 'insufficient_data'}
                
                # Create separate aggregated DataFrames for host_cpu, pod_cpu, host_mem, pod_mem as features
                # This enables LightGBM to see the individual signals, not just the combined total
                df_host_cpu_feat = host_agg_cpu.rename(columns={'host': 'value'})[['timestamp', 'value']]
                df_pod_cpu_feat = pod_agg_cpu.rename(columns={'pod': 'value'})[['timestamp', 'value']]
                df_host_mem_feat = host_agg_mem.rename(columns={'host': 'value'})[['timestamp', 'value']]
                df_pod_mem_feat = pod_agg_mem.rename(columns={'pod': 'value'})[['timestamp', 'value']]
                
                # Create cluster-specific model path
                cluster_model_path = os.path.join(MODEL_DIR, f"k8s_cluster_{sanitize_label(cluster_id)}_forecast.pkl")
                
                _, cluster_fc, cluster_metrics, cluster_saved = train_or_load_ensemble(
                    df_combined_cpu,
                    df_combined_mem,
                    horizon_min=HORIZON_MIN,
                    model_path=cluster_model_path,
                    force_retrain=force_training,
                    show_backtest=show_backtest,
                    dump_csv_dir=csv_dump_dir,
                    context={'node': 'k8s_cluster', 'cluster_id': cluster_id},
                    enable_plots=enable_plots,
                    enable_forecast_plots=enable_forecast_plots,
                    enable_backtest_plots=enable_backtest_plots,
                    # Pass individual host/pod metrics as features for LightGBM
                    df_host_cpu=df_host_cpu_feat,
                    df_host_mem=df_host_mem_feat,
                    df_pod_cpu=df_pod_cpu_feat,
                    df_pod_mem=df_pod_mem_feat
                )
                
                return {'cluster_id': cluster_id, 'forecast': cluster_fc, 'metrics': cluster_metrics, 
                        'saved': cluster_saved, 'error': None}
            except Exception as e:
                return {'cluster_id': cluster_id, 'forecast': None, 'metrics': None, 'saved': False, 'error': str(e)}
        
        # Determine number of workers (always use Parallel, n_workers=1 for sequential)
        n_workers = MAX_WORKER_THREADS if len(k8s_clusters) > 1 else 1
        use_parallel = n_workers > 1 and len(k8s_clusters) > 1
        
        with time_block("k8s_cluster_processing", log_level=1):
            if use_parallel:
                print(f"\n  [PARALLEL] Processing {len(k8s_clusters)} cluster(s) with {n_workers} worker(s)")
            else:
                print(f"\n  [SEQUENTIAL] Processing {len(k8s_clusters)} cluster(s)")
            
            # Create snapshots of dataframes for parallel workers
            df_hcpu_snapshot = df_hcpu.copy()
            df_hmem_snapshot = df_hmem.copy()
            df_pcpu_snapshot = df_pcpu.copy()
            df_pmem_snapshot = df_pmem.copy()
            
            # Process clusters using Parallel (n_workers=1 for sequential)
            processed_results = Parallel(n_jobs=n_workers, verbose=0)(
                delayed(_process_single_cluster_training)(
                    cluster_id, cluster_entities, df_hcpu_snapshot, df_hmem_snapshot,
                    df_pcpu_snapshot, df_pmem_snapshot, entity_col_h, entity_col_p,
                    force_training, show_backtest, csv_dump_dir, enable_plots,
                    enable_forecast_plots, enable_backtest_plots
                )
                for cluster_id, cluster_entities in sorted(k8s_clusters.items())
            )
            
            # Process results with clean formatting
            successful = []
            warnings = []
            errors = []
            metrics_to_show = []
            
            for result in processed_results:
                cluster_id = result['cluster_id']
                if result['error'] == 'insufficient_data':
                    warnings.append(f"  ⚠ {cluster_id}: Insufficient data")
                elif result['error']:
                    errors.append(f"  ✗ {cluster_id}: {result['error']}")
                else:
                    k8s_cluster_forecasts[cluster_id] = result['forecast']
                    k8s_cluster_metrics[cluster_id] = result['metrics']
                    k8s_cluster_saved[cluster_id] = result['saved']
                    successful.append(f"  ✓ {cluster_id}")
                    
                    if (force_training or show_backtest) and result['metrics']:
                        metrics_to_show.append((cluster_id, result['metrics']))
            
            # Print results in organized groups
            if successful:
                print(f"  Completed: {len(successful)}/{len(processed_results)}")
                for msg in successful:
                    print(msg)
            
            # Show metrics if requested - use unified formatter
            if metrics_to_show and VISUALIZATION_AVAILABLE and format_backtest_metrics is not None:
                for cluster_id, metrics in metrics_to_show:
                    # Use unified formatter for consistent display
                    format_backtest_metrics(
                        metrics=metrics,
                        context={'node': f'Cluster: {cluster_id}', 'signal': ''},
                        format_type='ensemble'
                    )
            
            if warnings:
                for msg in warnings:
                    print(msg)
            if errors:
                for msg in errors:
                    print(msg)
        
        # Also create combined host forecast for all K8s nodes (for divergence calculation)
        all_k8s_entities = set()
        for entities in k8s_clusters.values():
            all_k8s_entities.update(entities)
        
        if all_k8s_entities:
            df_hcpu_all_k8s = df_hcpu[df_hcpu[entity_col_h].isin(all_k8s_entities)].copy()
            df_hmem_all_k8s = df_hmem[df_hmem[entity_col_h].isin(all_k8s_entities)].copy()
            
            # Diagnostic: Show data reduction at filtering step
            log_debug(f"DEBUG k8s_host_all: After filtering to K8s entities:", level=2)
            log_debug(f"  df_hcpu_all_k8s: {len(df_hcpu_all_k8s)} rows (from {len(df_hcpu)} raw rows)", level=2)
            log_debug(f"  df_hmem_all_k8s: {len(df_hmem_all_k8s)} rows (from {len(df_hmem)} raw rows)", level=2)
            log_debug(f"  K8s entities: {sorted(all_k8s_entities)}", level=2)
            if len(df_hmem_all_k8s) < len(df_hcpu_all_k8s) * 0.5:
                log_verbose(f"  ⚠️ Warning: Memory data has significantly fewer rows than CPU data ({len(df_hmem_all_k8s)} vs {len(df_hcpu_all_k8s)})", level=1)
                log_verbose(f"  This suggests memory data has gaps or fewer entities reporting", level=1)
            
            _, k8s_host_fc, _, _ = train_or_load_ensemble(
                df_hcpu_all_k8s,
                df_hmem_all_k8s,
                horizon_min=HORIZON_MIN,
                model_path=HOST_MODEL_PATH,  # Reuse for backward compatibility
                force_retrain=False,
                show_backtest=show_backtest,  # Enable backtest when --plot is used
                dump_csv_dir=None,
                context={'node': 'k8s_host_all'},
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
    
    # ====================== UNKNOWN CLUSTER & STANDALONE MODELS ======================
    # These are independent operations and can run in parallel
    unknown_fc = None
    unknown_metrics = None
    unknown_saved = False
    standalone_fc = None
    standalone_metrics = None
    standalone_saved = False
    
    def _process_unknown_cluster_training(unknown_cluster_entities, df_hcpu_snapshot, df_hmem_snapshot,
                                          df_pcpu_snapshot, df_pmem_snapshot, entity_col_h, entity_col_p,
                                          force_training, show_backtest, csv_dump_dir, enable_plots,
                                          enable_forecast_plots, enable_backtest_plots):
        """Process unknown cluster for training mode."""
        import warnings
        import logging
        warnings.simplefilter("ignore")
        try:
            logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
            logging.getLogger("prophet").setLevel(logging.WARNING)
        except:
            pass
        
        try:
            df_hcpu_unknown = df_hcpu_snapshot[df_hcpu_snapshot[entity_col_h].isin(unknown_cluster_entities)].copy()
            df_hmem_unknown = df_hmem_snapshot[df_hmem_snapshot[entity_col_h].isin(unknown_cluster_entities)].copy()
            df_pcpu_unknown = df_pcpu_snapshot[df_pcpu_snapshot[entity_col_p].isin(unknown_cluster_entities)].copy()
            df_pmem_unknown = df_pmem_snapshot[df_pmem_snapshot[entity_col_p].isin(unknown_cluster_entities)].copy()
            
            host_agg_cpu = df_hcpu_unknown.groupby('timestamp')['value'].mean().reset_index(name='host')
            pod_agg_cpu = df_pcpu_unknown.groupby('timestamp')['value'].mean().reset_index(name='pod')
            combined_cpu = pd.merge(host_agg_cpu, pod_agg_cpu, on='timestamp', how='outer')
            combined_cpu['value'] = (combined_cpu['host'].fillna(0) + combined_cpu['pod'].fillna(0)) / 2
            combined_cpu.loc[combined_cpu['host'].isna(), 'value'] = combined_cpu.loc[combined_cpu['host'].isna(), 'pod']
            combined_cpu.loc[combined_cpu['pod'].isna(), 'value'] = combined_cpu.loc[combined_cpu['pod'].isna(), 'host']
            df_combined_cpu = combined_cpu[['timestamp', 'value']]
            
            host_agg_mem = df_hmem_unknown.groupby('timestamp')['value'].mean().reset_index(name='host')
            pod_agg_mem = df_pmem_unknown.groupby('timestamp')['value'].mean().reset_index(name='pod')
            combined_mem = pd.merge(host_agg_mem, pod_agg_mem, on='timestamp', how='outer')
            combined_mem['value'] = (combined_mem['host'].fillna(0) + combined_mem['pod'].fillna(0)) / 2
            combined_mem.loc[combined_mem['host'].isna(), 'value'] = combined_mem.loc[combined_mem['host'].isna(), 'pod']
            combined_mem.loc[combined_mem['pod'].isna(), 'value'] = combined_mem.loc[combined_mem['pod'].isna(), 'host']
            df_combined_mem = combined_mem[['timestamp', 'value']]
            
            if df_combined_cpu.empty or df_combined_mem.empty:
                return {'type': 'unknown_cluster', 'forecast': None, 'metrics': None, 'saved': False, 'error': 'insufficient_data'}
            
            unknown_model_path = os.path.join(MODEL_DIR, "k8s_unknown_cluster_forecast.pkl")
            _, unknown_fc, unknown_metrics, unknown_saved = train_or_load_ensemble(
                df_combined_cpu,
                df_combined_mem,
                horizon_min=HORIZON_MIN,
                model_path=unknown_model_path,
                force_retrain=force_training,
                show_backtest=show_backtest,
                dump_csv_dir=csv_dump_dir,
                context={'node': 'k8s_unknown_cluster'},
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
            
            return {'type': 'unknown_cluster', 'forecast': unknown_fc, 'metrics': unknown_metrics,
                    'saved': unknown_saved, 'error': None}
        except Exception as e:
            return {'type': 'unknown_cluster', 'forecast': None, 'metrics': None, 'saved': False, 'error': str(e)}
    
    def _process_standalone_training(standalone_entities, df_hcpu_snapshot, df_hmem_snapshot, entity_col,
                                      force_training, show_backtest, csv_dump_dir, enable_plots,
                                      enable_forecast_plots, enable_backtest_plots):
        """Process standalone nodes for training mode."""
        import warnings
        import logging
        warnings.simplefilter("ignore")
        try:
            logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
            logging.getLogger("prophet").setLevel(logging.WARNING)
        except:
            pass
        
        try:
            df_hcpu_standalone = df_hcpu_snapshot[df_hcpu_snapshot[entity_col].isin(standalone_entities)].copy()
            df_hmem_standalone = df_hmem_snapshot[df_hmem_snapshot[entity_col].isin(standalone_entities)].copy()
            
            if df_hcpu_standalone.empty or df_hmem_standalone.empty:
                return {'type': 'standalone', 'forecast': None, 'metrics': None, 'saved': False, 'error': 'insufficient_data'}
            
            _, standalone_fc, standalone_metrics, standalone_saved = train_or_load_ensemble(
                df_hcpu_standalone,
                df_hmem_standalone,
                horizon_min=HORIZON_MIN,
                model_path=STANDALONE_MODEL_PATH,
                force_retrain=force_training,
                show_backtest=show_backtest,
                dump_csv_dir=csv_dump_dir,
                context={'node': 'standalone'},
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
            
            return {'type': 'standalone', 'forecast': standalone_fc, 'metrics': standalone_metrics,
                    'saved': standalone_saved, 'error': None}
        except Exception as e:
            return {'type': 'standalone', 'forecast': None, 'metrics': None, 'saved': False, 'error': str(e)}
    
    # Process unknown_cluster and standalone in parallel if both exist
    tasks_to_run = []
    if unknown_cluster_entities:
        tasks_to_run.append(('unknown_cluster', unknown_cluster_entities))
    if standalone_entities:
        tasks_to_run.append(('standalone', standalone_entities))
    
    if tasks_to_run:
        use_parallel_others = len(tasks_to_run) > 1 and MAX_WORKER_THREADS > 1
        
        with time_block("standalone_processing", log_level=1):
            if use_parallel_others:
                entity_col_h = 'entity' if 'entity' in df_hcpu.columns else 'instance'
            entity_col_p = 'entity' if 'entity' in df_pcpu.columns else 'instance'
            entity_col = 'entity' if 'entity' in df_hcpu.columns else 'instance'
            
            # Create snapshots for parallel workers
            df_hcpu_snapshot = df_hcpu.copy()
            df_hmem_snapshot = df_hmem.copy()
            df_pcpu_snapshot = df_pcpu.copy()
            df_pmem_snapshot = df_pmem.copy()
            
            # Build parallel tasks
            parallel_tasks = []
            for task_type, entities in tasks_to_run:
                if task_type == 'unknown_cluster':
                    parallel_tasks.append(
                        delayed(_process_unknown_cluster_training)(
                            entities, df_hcpu_snapshot, df_hmem_snapshot, df_pcpu_snapshot, df_pmem_snapshot,
                            entity_col_h, entity_col_p, force_training, show_backtest, csv_dump_dir, enable_plots,
                            enable_forecast_plots, enable_backtest_plots
                        )
                    )
                elif task_type == 'standalone':
                    parallel_tasks.append(
                        delayed(_process_standalone_training)(
                            entities, df_hcpu_snapshot, df_hmem_snapshot, entity_col,
                            force_training, show_backtest, csv_dump_dir, enable_plots, enable_forecast_plots,
                            enable_backtest_plots
                        )
                    )
            
            print(f"\n  [PARALLEL] Processing {len(tasks_to_run)} independent model(s) with {min(len(parallel_tasks), MAX_WORKER_THREADS)} worker(s)")
            
            # Execute in parallel
            results = Parallel(n_jobs=min(len(parallel_tasks), MAX_WORKER_THREADS), verbose=0)(parallel_tasks)
            
            # Process results
            for result in results:
                if result['type'] == 'unknown_cluster':
                    if result['error'] == 'insufficient_data':
                        print(f"  ⚠ Warning: Insufficient data for unknown cluster model.")
                    elif result['error']:
                        print(f"  ⚠ Error processing unknown cluster: {result['error']}")
                    else:
                        k8s_cluster_forecasts['unknown_cluster'] = result['forecast']
                        k8s_cluster_metrics['unknown_cluster'] = result['metrics']
                        k8s_cluster_saved['unknown_cluster'] = result['saved']
                        print(f"  ✓ Processed Unknown Cluster")
                elif result['type'] == 'standalone':
                    if result['error'] == 'insufficient_data':
                        print(f"  ⚠ Warning: Insufficient data for standalone model.")
                    elif result['error']:
                        print(f"  ⚠ Error processing standalone: {result['error']}")
                    else:
                        standalone_fc = result['forecast']
                        # Ensure standalone_metrics is a dictionary, not a module
                        metrics_dict = result.get('metrics')
                        if metrics_dict is not None and not isinstance(metrics_dict, dict):
                            # If it's not a dict, it might be the metrics module - set to None
                            standalone_metrics = None
                        else:
                            standalone_metrics = metrics_dict
                        standalone_saved = result['saved']
                        
                        # Metrics are already displayed by format_backtest_metrics in train_or_load_ensemble
                        print(f"  ✓ Standalone")
            else:
                # Sequential processing (fallback)
                if unknown_cluster_entities:
                    print("\n" + "="*80)
                    print("KUBERNETES UNKNOWN CLUSTER MODEL (Host + Pod data - cluster unknown)")
                    horizon_hours = HORIZON_MIN // 60
                    horizon_mins = HORIZON_MIN % 60
                    horizon_display = f"{horizon_hours}h {horizon_mins}m" if horizon_hours > 0 else f"{horizon_mins}m"
                    print(f"Forecasts CPU and memory usage for nodes with pods but unknown cluster ({horizon_display} lookahead)")
                    print("Monitors: Host CPU, Host Memory, Pod CPU, Pod Memory (combined)")
                    print("="*80)
                    print(f"  Processing {len(unknown_cluster_entities)} nodes with pods but unknown cluster")
                    
                    entity_col_h = 'entity' if 'entity' in df_hcpu.columns else 'instance'
                    entity_col_p = 'entity' if 'entity' in df_pcpu.columns else 'instance'
                    
                    df_hcpu_unknown = df_hcpu[df_hcpu[entity_col_h].isin(unknown_cluster_entities)].copy()
                    df_hmem_unknown = df_hmem[df_hmem[entity_col_h].isin(unknown_cluster_entities)].copy()
                    df_pcpu_unknown = df_pcpu[df_pcpu[entity_col_p].isin(unknown_cluster_entities)].copy()
                    df_pmem_unknown = df_pmem[df_pmem[entity_col_p].isin(unknown_cluster_entities)].copy()
                    
                    df_combined_cpu = combine_host_pod(df_hcpu_unknown, df_pcpu_unknown, 'cpu')
                    df_combined_mem = combine_host_pod(df_hmem_unknown, df_pmem_unknown, 'mem')
                    
                    if not df_combined_cpu.empty and not df_combined_mem.empty:
                        unknown_model_path = os.path.join(MODEL_DIR, "k8s_unknown_cluster_forecast.pkl")
                        _, unknown_fc, unknown_metrics, unknown_saved = train_or_load_ensemble(
                            df_combined_cpu,
                            df_combined_mem,
                            horizon_min=HORIZON_MIN,
                            model_path=unknown_model_path,
                            force_retrain=force_training,
                            show_backtest=show_backtest,
                            dump_csv_dir=csv_dump_dir,
                            context={'node': 'k8s_unknown_cluster'},
                            enable_plots=enable_plots,
                            enable_forecast_plots=enable_forecast_plots,
                            enable_backtest_plots=enable_backtest_plots
                        )
                        k8s_cluster_forecasts['unknown_cluster'] = unknown_fc
                        k8s_cluster_metrics['unknown_cluster'] = unknown_metrics
                        k8s_cluster_saved['unknown_cluster'] = unknown_saved
                
                if standalone_entities:
                    print("\n" + "="*80)
                    print("STANDALONE MODEL (Host data only - no Kubernetes)")
                    horizon_hours = HORIZON_MIN // 60
                    horizon_mins = HORIZON_MIN % 60
                    horizon_display = f"{horizon_hours}h {horizon_mins}m" if horizon_hours > 0 else f"{horizon_mins}m"
                    print(f"Forecasts CPU and memory usage for standalone nodes ({horizon_display} lookahead)")
                    print("Monitors: Host CPU, Host Memory (no Kubernetes workloads)")
                    print("="*80)
                    
                    entity_col = 'entity' if 'entity' in df_hcpu.columns else 'instance'
                    df_hcpu_standalone = df_hcpu[df_hcpu[entity_col].isin(standalone_entities)].copy()
                    df_hmem_standalone = df_hmem[df_hmem[entity_col].isin(standalone_entities)].copy()
                    
                    if not df_hcpu_standalone.empty and not df_hmem_standalone.empty:
                        result = train_or_load_ensemble(
                            df_hcpu_standalone,
                            df_hmem_standalone,
                            horizon_min=HORIZON_MIN,
                            model_path=STANDALONE_MODEL_PATH,
                            force_retrain=force_training,
                            show_backtest=show_backtest,
                            dump_csv_dir=csv_dump_dir,
                            context={'node': 'standalone'},
                            enable_plots=enable_plots,
                            enable_forecast_plots=enable_forecast_plots,
                            enable_backtest_plots=enable_backtest_plots
                        )
                        
                        # Unpack result safely
                        if isinstance(result, tuple) and len(result) >= 3:
                            _, standalone_fc, metrics_dict, standalone_saved = result[:4]
                            # Ensure standalone_metrics is a dictionary, not a module
                            if metrics_dict is not None and not isinstance(metrics_dict, dict):
                                standalone_metrics = None
                            else:
                                standalone_metrics = metrics_dict
                        else:
                            standalone_fc = None
                            standalone_metrics = None
                            standalone_saved = False
                        
                        # Metrics are already displayed by format_backtest_metrics in train_or_load_ensemble
                    else:
                        print("⚠ Warning: Insufficient data for standalone model")
                else:
                    print("\n⚠ Warning: No standalone nodes found (all nodes have pods)")
    
    # For backward compatibility, set host_fc and pod_fc
    # Use first available cluster forecast, or unknown_cluster, or standalone
    pod_fc = None
    if k8s_cluster_forecasts:
        # Use the first cluster's forecast (or unknown_cluster if available)
        if 'unknown_cluster' in k8s_cluster_forecasts:
            pod_fc = k8s_cluster_forecasts['unknown_cluster']
        else:
            pod_fc = list(k8s_cluster_forecasts.values())[0]
    
    host_fc = k8s_host_fc if k8s_host_fc is not None else standalone_fc

    # ====================== DIVERGENCE & ANOMALY ======================
    # Divergence only makes sense for Kubernetes nodes (comparing host vs combined host+pod)
    if k8s_host_fc is not None and pod_fc is not None:
        host_mem = k8s_host_fc['yhat'].iloc[-1]
        combined_mem = pod_fc['yhat'].iloc[-1]
        div = abs(host_mem - combined_mem)
        log_verbose(f"\nDivergence (K8s host vs combined host+pod memory): {div:.3f}", level=2)
    elif host_fc is not None:
        node_type = 'Kubernetes' if pod_fc is not None else 'Standalone'
        print(f"\nForecast available for {node_type} nodes")

    _, _, classification_anomalies_df, host_pressure_df = classification_model(
        df_hcpu,
        df_hmem,
        df_pcpu,
        df_pmem,
        lookback_hours=LOOKBACK_HOURS,
        contamination=CONTAMINATION,
        forecast_mode=False,  # Explicitly set for training mode
        dump_csv_dir=csv_dump_dir
    )

    # Print "models saved" message only when models were actually saved
    any_saved = any(k8s_cluster_saved.values()) if k8s_cluster_saved else False
    any_saved = any_saved or standalone_saved
    
    if any_saved:
        saved_models = []
        # Add all saved cluster models
        for cluster_id, was_saved in k8s_cluster_saved.items():
            if was_saved:
                if cluster_id == 'unknown_cluster':
                    saved_models.append("k8s_unknown_cluster_forecast.pkl")
                else:
                    saved_models.append(f"k8s_cluster_{sanitize_label(cluster_id)}_forecast.pkl")
        if standalone_saved:
            saved_models.append(os.path.basename(STANDALONE_MODEL_PATH))
        # LSTM is saved as part of ensemble training, so include it if any model was saved
        if any_saved and LSTM_AVAILABLE:
            saved_models.append(os.path.basename(LSTM_MODEL_PATH))
        if saved_models:
            print(f"\nAll models saved: {', '.join(saved_models)}")
    print("\nDual-layer + LSTM + classification complete.")

    # ====================== DISK FULL PREDICTION — FULL TRANSPARENCY ======================
    disk_horizon_days = 7  # Default for disk capacity planning
    print("\n" + "="*80)
    print(f"DISK FULL PREDICTION ({disk_horizon_days}-day horizon) — FULL ETA FOR ALL DISKS")
    print(f"Forecast horizon: {disk_horizon_days} days (capacity planning)")
    print("="*80)

    q_disk = '''
    1 - (
      node_filesystem_free_bytes{mountpoint=~"/$|/var$|/data$|/home$|/opt$"}
      /
      node_filesystem_size_bytes{mountpoint=~"/$|/var$|/data$|/home$|/opt$"}
    )
    '''

    df_disk_raw = fetch_victoriametrics_metrics(
        query=q_disk,
        start=int((pd.Timestamp.now() - pd.Timedelta(days=30)).timestamp()),
        end=int(pd.Timestamp.now().timestamp()),
        step="10m"
    )

    if df_disk_raw.empty:
        print("No disk metrics found")
    else:
        df_disk = df_disk_raw.copy()
        df_disk['timestamp'] = pd.to_datetime(df_disk['ts'], unit='s')
        df_disk['value'] = pd.to_numeric(df_disk['value'], errors='coerce').fillna(0)
        if 'mountpoint' in df_disk.columns:
            df_disk = df_disk.rename(columns={'mountpoint': 'filesystem'})
        if 'instance' not in df_disk.columns:
            df_disk['instance'] = 'unknown'
        
        # Preserve raw_instance BEFORE canonicalization (critical for displaying original hostname)
        df_disk['raw_instance'] = df_disk['instance'].copy()
        df_disk['raw_entity'] = df_disk['instance'].copy()
        
        if 'entity' not in df_disk.columns:
            df_disk['entity'] = df_disk['instance'].map(lambda x: canonical_identity(str(x)))

        print(f"Analyzing {df_disk['instance'].nunique()} nodes, {df_disk['filesystem'].nunique()} mountpoints")

        with time_block("disk_prediction", log_level=1):
            disk_alerts, disk_manifest, manifest_changed, disk_metrics, disk_retrained_nodes = predict_disk_full_days(
                df_disk,
                horizon_days=disk_horizon_days,
                manifest=disk_manifest,
                retrain_targets=disk_retrain_targets,
                show_backtest=show_backtest,
                forecast_mode=False,
                dump_csv_dir=csv_dump_dir,
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
        if manifest_changed:
            save_disk_manifest(DISK_MODEL_MANIFEST_PATH, disk_manifest)

        # Show backtest metrics when training, retraining, or when --show-backtest is used
        if disk_retrain_targets and not disk_retrained_nodes:
            # Retrain targets specified but nothing matched
            print("\n" + "="*80)
            print("DISK FULL PREDICTION — RETRAIN SUMMARY")
            print("="*80)
            print(f"\n⚠️  No nodes/mounts matched the retrain targets")
            print(f"  Requested targets: {', '.join(sorted(disk_retrain_targets))}")
            
            # Show available nodes
            unique_entities = df_disk['entity'].unique()
            if len(unique_entities) > 0:
                print(f"\n  Available nodes ({len(unique_entities)} total):")
                for entity in sorted(unique_entities):
                    # Get display name with IP if available
                    entity_rows = df_disk[df_disk['entity'] == entity]
                    if 'raw_instance' in entity_rows.columns and not entity_rows['raw_instance'].dropna().empty:
                        raw_label = entity_rows['raw_instance'].dropna().iloc[-1]
                        display_name = canonical_node_label(entity, with_ip=True, raw_label=raw_label)
                    else:
                        display_name = entity
                    # Get mountpoints for this entity
                    mounts = sorted(entity_rows['filesystem'].unique())
                    print(f"    • {display_name} (mounts: {', '.join(mounts)})")
            
            print(f"\n  Note: Using cached models (if available) for predictions.")
            print(f"  To retrain all disk models, use: --disk-retrain all")
            print(f"  To retrain all models (host, pod, disk, I/O, network), use: --training flag")
            print(f"  To retrain specific nodes, use: --disk-retrain host02,host03")
            print(f"  To retrain specific mounts, use: --disk-retrain host02:/,worker01:/home")
        elif (disk_retrained_nodes or show_backtest or (manifest_changed and disk_metrics)) and disk_metrics:
            # Distinguish between explicit retraining and first-time training
            is_first_training = disk_retrained_nodes and not disk_retrain_targets and manifest_changed
            
            # Use modular formatter for consistent output (same as I/O Network and Ensemble)
            # This eliminates code duplication and ensures all metrics use the same formatting
            if VISUALIZATION_AVAILABLE and format_backtest_metrics is not None:
                # Convert disk_metrics to format expected by formatter
                # Disk uses: mae_ensemble, mae_linear, mae_prophet (matching ensemble format)
                formatted_metrics = {
                    'mae_ensemble': disk_metrics.get('mae_ensemble'),
                    'rmse_ensemble': disk_metrics.get('rmse_ensemble'),
                    'mape_ensemble': disk_metrics.get('mape_ensemble'),
                    'confidence_ensemble': disk_metrics.get('confidence_ensemble'),
                    'mae_prophet': disk_metrics.get('mae_prophet'),
                    'rmse_prophet': disk_metrics.get('rmse_prophet'),
                    'mape_prophet': disk_metrics.get('mape_prophet'),
                    'confidence_prophet': disk_metrics.get('confidence_prophet'),
                    'mae_linear': disk_metrics.get('mae_linear'),
                    'rmse_linear': disk_metrics.get('rmse_linear'),
                    'mape_linear': disk_metrics.get('mape_linear'),
                    'confidence_linear': disk_metrics.get('confidence_linear'),
                    'split_info': disk_metrics.get('split_info', {})
                }
                
                # Use ensemble formatter (it handles Linear, Prophet, Ensemble models)
                format_backtest_metrics(
                    metrics=formatted_metrics,
                    context={'node': 'Aggregated', 'signal': 'DISK_FULL'},
                    format_type='ensemble',
                    log_func=None
                )
            else:
                # Fallback to manual formatting if formatter not available
                print(f"\n  Node: Aggregated | Signal: DISK_FULL")
                print(f"  {'─'*76}")
                print("  ⚠ Warning: Metrics formatter not available, using fallback formatting")
            
            # Show retrain summary
            if disk_retrain_targets:
                print(f"\nRetrain Summary:")
                # Show "all" if that was the target, otherwise show the actual targets
                if '__RETRAIN_ALL__' in disk_retrain_targets:
                    print(f"  Requested targets: all")
                    print(f"  ✓ Retrained all nodes/mounts: {len(disk_retrained_nodes)}")
                else:
                    print(f"  Requested targets: {', '.join(sorted(disk_retrain_targets))}")
                    print(f"  ✓ Retrained nodes/mounts: {len(disk_retrained_nodes)}")

        if not disk_alerts.empty:
            print("\nCRITICAL / WARNING DISKS:")
            critical = disk_alerts[disk_alerts['alert'].str.contains('CRITICAL')]
            warning = disk_alerts[disk_alerts['alert'].str.contains('WARNING')]
            if not critical.empty:
                print("CRITICAL (<3 days to 90%):")
                print(critical[['instance', 'mountpoint', 'current_%', 'days_to_90pct']].to_string(index=False))
            if not warning.empty:
                print("WARNING (3–7 days to 90%):")
                print(warning[['instance', 'mountpoint', 'current_%', 'days_to_90pct']].to_string(index=False))

            print("\nFULL ETA FOR ALL DISKS (90% threshold):")
            print(disk_alerts[['instance', 'mountpoint', 'current_%', 'days_to_90pct', 'ensemble_eta', 'linear_eta', 'prophet_eta', 'alert']].to_string(index=False))

            disk_csv_path = os.path.join(FORECAST_PLOTS_DIR, "disk_full_prediction.csv")
            disk_alerts.to_csv(disk_csv_path, index=False)
            print(f"\nFull report → {disk_csv_path}")
        else:
            print("No disk predictions generated")

    # ====================== ROOT-CAUSE ANOMALY ENGINE ======================
    print("\n" + "="*80)
    print("GOLDEN ANOMALY DETECTION — AUTONOMOUS ROOT-CAUSE ENGINE")
    print("Identifies current root-cause signals and failure patterns (last 1 hour)")
    print("Monitors: I/O wait, inodes, network drops/saturation, TCP retransmissions, OOM kills, fork bombs, FD leaks")
    print("="*80)

    anomalies_df = detect_golden_anomaly_signals(hours=1)

    if anomalies_df.empty:
        print("\nNo active root-cause signals — estate is clean and healthy")
    else:
        print(f"\n{len(anomalies_df)} FAILURE SIGNALS DETECTED:")
        print(anomalies_df.to_string(index=False))
        print("\nThese explain current or upcoming incidents")

    # ====================== I/O + NETWORK CRISIS PREDICTION ======================
    io_net_crisis_horizon_days = 7  # Default for I/O crisis detection
    
    print("Fetching DISK_IO_WAIT and NET_TX_BW...")
    
    with time_block("io_network_data_fetching", log_level=1):
        # Fetch I/O and Network data once for reuse in both sections
        io_net_data = _fetch_io_network_data(days_back=35)
    
    print("\n" + "="*80)
    print(f"7-DAY CRISIS FORECAST (threshold detection)")
    print("Predicts when metrics will exceed thresholds (7-day lookahead)")
    print("Monitors: I/O wait, network transmit/receive bandwidth")
    print("="*80)

    with time_block("io_network_crisis_processing", log_level=1):
        crisis_df, io_net_manifest, io_net_manifest_changed = predict_io_and_network_crisis_with_backtest(
            horizon_days=io_net_crisis_horizon_days,
            test_days=7,
            plot_dir=None,  # Uses FORECAST_PLOTS_DIR
            force_retrain=force_training,
            manifest=io_net_manifest,
            retrain_targets=io_net_retrain_targets,
            show_backtest=show_backtest,
            forecast_mode=False,  # Training mode, not forecast mode
            dump_csv_dir=csv_dump_dir,
            enable_plots=enable_plots,
            enable_forecast_plots=enable_forecast_plots,
            enable_backtest_plots=enable_backtest_plots,
            prefetched_data=io_net_data
        )
    if io_net_manifest_changed:
        save_io_net_manifest(IO_NET_MODEL_MANIFEST_PATH, io_net_manifest)

    if crisis_df.empty:
        print("\nNo I/O or network crises predicted in next 30 days — users will be happy")
        print("All models backtested with honest train/test split")
    else:
        print(f"\n{len(crisis_df)} CRISES IMMINENT — ACTION REQUIRED:")
        display_cols = ['node', 'signal', 'current', 'hybrid_eta_days', 'severity']
        # Add correlation_insights if available
        if 'correlation_insights' in crisis_df.columns:
            display_cols.append('correlation_insights')
        print(crisis_df.sort_values("hybrid_eta_days")[display_cols].to_string(index=False))
        
        # Display root cause insights separately for better readability
        if 'correlation_insights' in crisis_df.columns:
            print("\nROOT CAUSE ANALYSIS (Correlation with Forecast Error):")
            for idx, row in crisis_df.sort_values("hybrid_eta_days").iterrows():
                if row.get('correlation_insights') and len(row['correlation_insights']) > 0:
                    print(f"  {row['node']} | {row['signal']}:")
                    for insight in row['correlation_insights']:
                        print(f"    • {insight}")
                    if row.get('description'):
                        print(f"    → {row['description']}")

    log_verbose(f"\nPlots and models saved to: {FORECAST_PLOTS_DIR}/", level=2)
    print("="*80)

    # ====================== I/O + NETWORK — FULL ENSEMBLE (CPU/MEM GRADE) ======================
    print("\n" + "="*80)
    # Use horizon_override if set, otherwise use HORIZON_MIN
    effective_horizon_min = horizon_override if horizon_override is not None else HORIZON_MIN
    horizon_hours = effective_horizon_min // 60
    horizon_mins = effective_horizon_min % 60
    horizon_display = f"{horizon_hours}h {horizon_mins}m" if horizon_hours > 0 else f"{horizon_mins}m"
    print(f"ENSEMBLE FORECAST ({horizon_display})")
    print("Short-term ensemble forecasting and anomaly detection")
    print("Monitors: Host CPU, Host Memory, Pod CPU, Pod Memory, I/O wait, network transmit/receive bandwidth")
    print("="*80)
    
    # Convert horizon from minutes to days (as a float to support fractional days for short horizons)
    horizon_days = effective_horizon_min / 1440.0  # Convert minutes to days (1440 minutes = 1 day)

    with time_block("unified_ensemble_forecast", log_level=1):
        io_net_crisis_df, io_net_anomaly_df, io_net_manifest, io_net_manifest_changed = predict_io_and_network_ensemble(
            horizon_days=horizon_days,
            test_days=7,
            plot_dir=None,  # Uses FORECAST_PLOTS_DIR
            force_retrain=force_training,
            manifest=io_net_manifest,
            retrain_targets=io_net_retrain_targets,
            show_backtest=show_backtest,
            forecast_mode=False,  # Training mode, not forecast mode
            dump_csv_dir=csv_dump_dir,
            enable_plots=enable_plots,
            enable_forecast_plots=enable_forecast_plots,
            enable_backtest_plots=enable_backtest_plots,
            prefetched_data=io_net_data,
            df_host_cpu=df_hcpu,
            df_host_mem=df_hmem,
            df_pod_cpu=df_pcpu,
            df_pod_mem=df_pmem
        )
    if io_net_manifest_changed:
        save_io_net_manifest(IO_NET_MODEL_MANIFEST_PATH, io_net_manifest)

    if not io_net_crisis_df.empty:
        print(f"\n{len(io_net_crisis_df)} USER-VISIBLE I/O OR NETWORK CRISES IMMINENT — ACT NOW:")
        display_cols = ['node', 'signal', 'current', 'mae_ensemble', 'hybrid_eta_days', 'severity']
        # Add correlation_insights if available
        if 'correlation_insights' in io_net_crisis_df.columns:
            display_cols.append('correlation_insights')
        print(io_net_crisis_df[display_cols]
              .sort_values('hybrid_eta_days')
              .to_string(index=False))
        
        # Display root cause insights separately for better readability
        if 'correlation_insights' in io_net_crisis_df.columns:
            print("\nROOT CAUSE ANALYSIS (Correlation with Forecast Error):")
            for idx, row in io_net_crisis_df.sort_values('hybrid_eta_days').iterrows():
                if row.get('correlation_insights') and len(row['correlation_insights']) > 0:
                    print(f"  {row['node']} | {row['signal']}:")
                    for insight in row['correlation_insights']:
                        print(f"    • {insight}")
                    if row.get('description'):
                        print(f"    → {row['description']}")

    if not io_net_anomaly_df.empty:
        print(f"\n{len(io_net_anomaly_df)} I/O OR NETWORK ANOMALIES DETECTED:")
        print("\n" + "="*80)
        
        # Group by severity for better readability
        critical = io_net_anomaly_df[io_net_anomaly_df['severity'] == 'CRITICAL'] if 'severity' in io_net_anomaly_df.columns else pd.DataFrame()
        warning = io_net_anomaly_df[io_net_anomaly_df['severity'] == 'WARNING'] if 'severity' in io_net_anomaly_df.columns else pd.DataFrame()
        info = io_net_anomaly_df[io_net_anomaly_df['severity'] == 'INFO'] if 'severity' in io_net_anomaly_df.columns else pd.DataFrame()
        
        # Print human-readable descriptions if available
        if 'description' in io_net_anomaly_df.columns:
            for idx, row in io_net_anomaly_df.iterrows():
                print(f"\n{row['description']}")
                print("-" * 80)
        else:
            # Fallback to technical table if descriptions not available
            print(io_net_anomaly_df[['node', 'signal', 'current', 'severity', 'deviation_pct']].to_string(index=False))
        
        # Also show technical summary table for reference
        print("\n" + "="*80)
        print("TECHNICAL SUMMARY (for detailed analysis):")
        print("="*80)
        tech_cols = ['node', 'signal', 'current', 'severity', 'deviation_pct', 'score', 'mae_ensemble']
        tech_cols = [c for c in tech_cols if c in io_net_anomaly_df.columns]
        print(io_net_anomaly_df[tech_cols].to_string(index=False))

    if io_net_crisis_df.empty and io_net_anomaly_df.empty:
        print("\nI/O and Network layers are healthy, predictable, and anomaly-free")
        print("I/O and Network monitoring is operating within expected parameters.")

    log_verbose(f"\nPlots and models saved to: {FORECAST_PLOTS_DIR}/", level=2)
    print("Metrics AI — Unified forecasting and anomaly detection across CPU • Memory • Disk • I/O • Network")
    print("="*80)
    
    # Print performance summary if verbose mode enabled
    if VERBOSE_LEVEL > 0:
        try:
            from core.performance import print_perf_summary, _perf_data, _loop_iterations
            # Debug: Show what data we have before calling print_perf_summary
            if VERBOSE_LEVEL >= 2:
                print(f"\n[PERF DEBUG] Before print_perf_summary: VERBOSE_LEVEL={VERBOSE_LEVEL}")
                print(f"[PERF DEBUG] _perf_data has {len(_perf_data)} entries: {list(_perf_data.keys())}")
                print(f"[PERF DEBUG] _loop_iterations has {len(_loop_iterations)} entries: {list(_loop_iterations.keys())}")
                total_timings = sum(len(times) for times in _perf_data.values()) + sum(len(times) for times in _loop_iterations.values())
                print(f"[PERF DEBUG] Total timings collected: {total_timings}")
            print_perf_summary()
        except ImportError as e:
            if VERBOSE_LEVEL >= 2:
                print(f"[PERF DEBUG] Failed to import print_perf_summary: {e}")
        except Exception as e:
            if VERBOSE_LEVEL >= 2:
                print(f"[PERF DEBUG] Error calling print_perf_summary: {e}")
                import traceback
                traceback.print_exc()

    if args.anomaly_watch > 0:
        run_realtime_anomaly_watch(
            q_host_cpu, q_host_mem, q_pod_cpu, q_pod_mem,
            iterations=args.anomaly_watch
        )

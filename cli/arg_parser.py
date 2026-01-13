"""
CLI argument parsing functions.

This module handles all command-line argument parsing for the metrics-ai application.
"""

import argparse
from typing import Set, Tuple

# Import utilities needed for parsing retrain targets
from core.utils import canonical_identity, build_disk_key, build_io_net_key


def parse_cli_args():
    """
    Parse command-line arguments for the metrics-ai application.
    
    Returns:
        argparse.Namespace: Parsed command-line arguments
    """
    parser = argparse.ArgumentParser(description="Dual-layer AI forecasting and anomaly detection")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--training",
        dest="training_mode",
        action="store_true",
        help="Retrain ensemble models and overwrite saved artifacts"
    )
    mode.add_argument(
        "--pt-models",
        dest="training_mode",
        action="store_false",
        help="Use pre-trained ensemble artifacts if available (default behavior)"
    )
    parser.set_defaults(training_mode=False)
    parser.add_argument(
        "--anomaly-watch",
        type=int,
        default=0,
        help="Run realtime anomaly scoring loop N times (15s cadence)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="count",
        default=0,
        help="Increase console verbosity (repeatable)"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress verbose output regardless of environment settings"
    )
    parser.add_argument(
        "--disk-retrain",
        default="",
        help="Comma separated list of nodes or node:mount combos to retrain in disk forecast (use 'all' to retrain all disk models)"
    )
    parser.add_argument(
        "--io-net-retrain",
        default="",
        help="Comma separated list of nodes or node:signal combos to retrain in I/O and network models (use 'all' to retrain all I/O and network models, e.g., host02 or host02:DISK_IO_WAIT)"
    )
    parser.add_argument(
        "--show-backtest",
        action="store_true",
        help="Show backtest metrics even when using cached models (default: only show when training)"
    )
    parser.add_argument(
        "--forecast",
        action="store_true",
        help="Forecast mode: generate forecasts using latest Prometheus data and cached models, save forecast plots (optimized for frequent runs)"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=0,
        help="Run forecast mode continuously with specified interval in seconds (0 = run once and exit, default: 0)"
    )
    parser.add_argument(
        "--alert-webhook",
        type=str,
        default=None,
        help="HTTP webhook URL to send alerts to (e.g., http://localhost:8080/alert-test)"
    )
    parser.add_argument(
        "--pushgateway",
        type=str,
        default=None,
        help="Prometheus Pushgateway URL to push alert metrics to (e.g., http://localhost:9091)"
    )
    parser.add_argument(
        "--dump-csv",
        type=str,
        default=None,
        help="Directory to dump training datasets as CSV files (created if missing)"
    )
    parser.add_argument(
        "--sli-slo-config",
        type=str,
        default=None,
        help="Path to SLI/SLO configuration YAML file (default: sli_slo_config.yaml in current directory)"
    )
    parser.add_argument(
        "--plot",
        type=str,
        default=None,
        help="Generate and save plot files (PNG images). Accepts 'forecast', 'backtest', or 'both' (or comma-separated 'forecast,backtest'). If not specified, plots are skipped to save time."
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=None,
        metavar="N",
        help="Override automatic CPU detection and use N parallel workers (overrides 80%% rule and MAX_WORKER_THREADS env var). Example: --parallel 4"
    )
    parser.add_argument(
        "--forecast-horizon",
        type=str,
        choices=["realtime", "neartime", "future"],
        default=None,
        help="Override HORIZON_MIN for forecast length: realtime=15min, neartime=3h, future=7d (default: uses HORIZON_MIN env var or 15min)"
    )
    parser.add_argument(
        "--delta-training",
        action="store_true",
        help="Delta training mode: update models that are stale based on update frequency configuration. Run separately from --forecast for optimal performance."
    )
    parser.add_argument(
        "--model-type",
        nargs="+",
        choices=["cpu", "memory", "io", "disk", "ensemble"],
        default=None,
        help="Model types to update in delta-training mode (default: all types). Can specify multiple: --model-type cpu memory io"
    )
    parser.add_argument(
        "--force-update",
        action="store_true",
        help="Force update all models regardless of timestamp (for --delta-training mode)"
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=None,
        help="Path to model configuration YAML file (default: model_config.yaml in current directory). Controls training, updates, hyperparameters, and algorithm selection."
    )
    parser.add_argument(
        "--show-all-anomalies",
        action="store_true",
        help="Bypass anomaly detection thresholds and show all potential anomalies (for testing/debugging). Ignores min_abs_value_threshold and other filters."
    )
    return parser.parse_args()


def parse_plot_argument(plot_arg):
    """
    Parse the --plot argument value.
    
    Accepts: 'forecast', 'backtest', 'both', or comma-separated 'forecast,backtest'
    
    Args:
        plot_arg: The value of the --plot argument (can be None, str, or other)
    
    Returns:
        Tuple[bool, bool]: (enable_forecast_plots, enable_backtest_plots)
    """
    if plot_arg is None:
        return False, False
    
    # Normalize the input
    plot_arg = str(plot_arg).lower().strip()
    
    # Handle comma-separated values
    if ',' in plot_arg:
        parts = [p.strip() for p in plot_arg.split(',')]
        enable_forecast = 'forecast' in parts
        enable_backtest = 'backtest' in parts
        return enable_forecast, enable_backtest
    
    # Handle single values
    if plot_arg == 'forecast':
        return True, False
    elif plot_arg == 'backtest':
        return False, True
    elif plot_arg == 'both':
        return True, True
    else:
        # Default to both if unrecognized value
        return True, True


def parse_disk_retrain_targets(spec: str) -> Set[str]:
    """
    Parse disk retrain targets from a comma-separated specification.
    
    Supports formats:
    - "all" (retrains all disk models)
    - "host02" (retrains all mounts for that host)
    - "host02:/" (retrains specific mount for that host)
    - "host02|/" (alternative separator)
    
    Args:
        spec: Comma-separated list of targets (e.g., "host02:/,host03:/var")
    
    Returns:
        Set[str]: Set of canonical keys or {'__RETRAIN_ALL__'} if "all" is specified
    """
    targets = set()
    if not spec:
        return targets
    for token in spec.split(','):
        token = token.strip().lower()
        if not token:
            continue
        # Special case: "all" means retrain everything
        if token == 'all':
            return {'__RETRAIN_ALL__'}
        if ':' in token or '|' in token:
            sep = ':' if ':' in token else '|'
            node_part, mount_part = token.split(sep, 1)
            node_canon = canonical_identity(node_part)
            targets.add(build_disk_key(node_canon, mount_part.strip()))
        else:
            targets.add(canonical_identity(token))
    return targets


def parse_io_net_retrain_targets(spec: str) -> Set[str]:
    """
    Parse I/O and network retrain targets from a comma-separated specification.
    
    Supports formats:
    - "all" (retrains all nodes/signals)
    - "host02" (retrains all signals for that host)
    - "host02:DISK_IO_WAIT" (retrains specific signal for that host)
    - "host02|DISK_IO_WAIT" (alternative separator)
    
    Args:
        spec: Comma-separated list of targets (e.g., "host02:DISK_IO_WAIT,host03:NET_TX_BW")
    
    Returns:
        Set[str]: Set of canonical keys or {'__RETRAIN_ALL__'} if "all" is specified
    """
    targets = set()
    if not spec:
        return targets
    for token in spec.split(','):
        token = token.strip().lower()
        if not token:
            continue
        # Special case: "all" means retrain everything
        if token == 'all':
            return {'__RETRAIN_ALL__'}
        if ':' in token or '|' in token:
            sep = ':' if ':' in token else '|'
            node_part, signal_part = token.split(sep, 1)
            node_canon = canonical_identity(node_part)
            signal_upper = signal_part.strip().upper()
            # Add both backtest and ensemble keys
            targets.add(f"{build_io_net_key(node_canon, signal_upper)}_backtest")
            targets.add(f"{build_io_net_key(node_canon, signal_upper)}_ensemble")
            # Also add node-only target for broader matching
            targets.add(node_canon)
        else:
            node_canon = canonical_identity(token)
            targets.add(node_canon)
    return targets


"""
Core Utilities - Shared Utility Functions

Extracted from metrics.py to avoid duplication.
Functions used across multiple processors.
"""

from typing import Dict, Optional
import socket
import ipaddress
import os

# All identity cache access now goes through core.identity_cache.IdentityCache
# No more lazy imports needed - centralized cache handles everything


def canonical_identity(raw):
    """
    Get canonical identity using centralized cache.
    
    Single source of truth - no delegation to metrics.py.
    Uses IdentityCache singleton for all identity resolution.
    """
    from core.identity_cache import get_identity_cache
    cache = get_identity_cache()
    
    if raw is None:
        return "unknown"
    ident = str(raw)
    if "://" in ident:
        ident = ident.split("://", 1)[-1]
    if "@" in ident:
        ident = ident.split("@", 1)[-1]
    ident = ident.strip()
    base = ident.split(':')[0]
    cleaned = base.split('/')[0].lower()

    def track_source(alias, candidate):
        if not alias or not candidate:
            return
        cache.set_canon_source(alias, candidate)

    for key in (cleaned, base, ident):
        if cache.has_instance_alias(key):
            alias = cache.get_instance_alias(key)
            try:
                ipaddress.ip_address(cleaned)
                track_source(alias, cleaned)
            except ValueError:
                pass
            return alias
    
    # Forward DNS lookup for hostnames (before reverse DNS for IPs)
    try:
        ipaddress.ip_address(cleaned)
        is_ip = True
    except ValueError:
        is_ip = False
    
    if not is_ip:
        # It's a hostname, try forward DNS lookup
        if not cache.has_dns(cleaned):
            try:
                fqdn = socket.gethostbyname_ex(cleaned)[0]
                short = fqdn.split('.')[0].lower()
                cache.set_dns(cleaned, short)
                # Also cache the IP if we can get it
                try:
                    ip = socket.gethostbyname(cleaned)
                    track_source(short, ip)
                except OSError:
                    pass
                return short
            except (OSError, socket.gaierror):
                cache.set_dns(cleaned, cleaned)
        return cache.get_dns(cleaned) or cleaned or ident
    
    # reverse DNS fallback for bare IPs
    if cache.has_dns(cleaned):
        return cache.get_dns(cleaned)
    try:
        fqdn = socket.gethostbyaddr(cleaned)[0]
        short = fqdn.split('.')[0].lower()
        cache.set_dns(cleaned, short)
        track_source(short, cleaned)
        return short
    except OSError:
        cache.set_dns(cleaned, cleaned)
        return cleaned


def canonical_node_label(raw, with_ip=False, raw_label=None):
    """
    Get canonical node label using centralized cache.
    
    Single source of truth - no delegation to metrics.py.
    Uses IdentityCache singleton for all identity resolution.
    """
    from core.identity_cache import get_identity_cache
    cache = get_identity_cache()
    
    if raw is None and raw_label is None:
        return "unknown"
    base = str(raw) if raw is not None else str(raw_label)
    host = base.split(':')[0]
    name = canonical_identity(host)
    # Safety check: ensure name is never None
    if not name:
        name = host  # Fallback to original host if canonical_identity returns None/empty
    
    if with_ip:
        candidate_label = raw_label if raw_label is not None else raw
        source_ip = None
        if candidate_label is not None:
            candidate_host = str(candidate_label).split(':')[0]
            try:
                ipaddress.ip_address(candidate_host)
                source_ip = candidate_host
            except ValueError:
                pass
        if not source_ip:
            source_ip = cache.get_canon_source(name) or cache.get_source_registry(name)
        if not source_ip:
            cached = cache.get_forward_dns(name)
            if cached is None:
                try:
                    resolved = socket.gethostbyname(name)
                    ipaddress.ip_address(resolved)
                    cache.set_forward_dns(name, resolved)
                    source_ip = resolved
                except (socket.gaierror, ValueError):
                    cache.set_forward_dns(name, "")
            elif cached:
                source_ip = cached
        if source_ip and source_ip != name:
            return f"{name} ({source_ip})"
        if name != host:
            return f"{name} ({host})"
    # Final safety check: ensure we never return None
    return name if name else str(raw) if raw else "unknown"


def build_io_net_key(node: str, signal_name: str) -> str:
    """
    Build key for I/O and network model manifest: node|signal
    Extracted from metrics.py.
    """
    return f"{node}|{signal_name}"


def build_disk_key(node: str, mountpoint: str) -> str:
    """
    Build key for disk model manifest: node|mountpoint
    Extracted from metrics.py.
    """
    return f"{node}|{mountpoint}"


def sanitize_node_name(node: str) -> str:
    """
    Sanitize node name for use in filenames.
    Removes IP addresses in parentheses and replaces spaces/slashes with underscores.
    
    Args:
        node: Node name (e.g., "host02 (192.168.10.82)" or "worker02")
    
    Returns:
        Sanitized name (e.g., "host02" or "worker02")
    """
    return node.split('(')[0].strip().replace(' ', '_').replace('/', '_')


def sanitize_signal_name(signal: str) -> str:
    """
    Sanitize signal name for use in filenames.
    
    Args:
        signal: Signal name (e.g., "NET TX BW" or "DISK_IO_WAIT")
    
    Returns:
        Sanitized name (e.g., "NET_TX_BW" or "DISK_IO_WAIT")
    """
    return signal.replace(' ', '_').replace('/', '_')


def get_forecast_plots_dir(model_path: Optional[str] = None) -> str:
    """
    Get forecast plots directory with fallback logic.
    Unified function to avoid duplication of try/except pattern.
    
    Args:
        model_path: Optional model path to use its directory as fallback
    
    Returns:
        Directory path for plots
    """
    try:
        import metrics
        plot_dir = getattr(metrics, 'FORECAST_PLOTS_DIR', None)
        if plot_dir:
            return plot_dir
    except (ImportError, AttributeError):
        pass
    
    # Fallback to model_path directory or current directory
    if model_path:
        return os.path.dirname(model_path)
    return 'forecast_plots'


def build_plot_file_path(model_path: str, plot_type: str, plot_dir: Optional[str] = None) -> str:
    """
    Build plot file path from model path.
    Unified function to avoid duplication of replace/endswith logic.
    
    Args:
        model_path: Path to model file (e.g., "model.pkl" or "model_forecast.pkl")
        plot_type: Type of plot ("forecast" or "backtest")
        plot_dir: Optional directory for plots (uses get_forecast_plots_dir if not provided)
    
    Returns:
        Full path to plot file
    """
    # Build base filename
    if plot_type == 'forecast':
        plot_file = model_path.replace('.pkl', '_forecast.png')
    elif plot_type == 'backtest':
        plot_file = model_path.replace('.pkl', '_backtest.png')
    else:
        plot_file = f"{model_path}_{plot_type}.png"
    
    # Ensure it ends with .png
    if not plot_file.endswith('.png'):
        plot_file = f"{model_path}_{plot_type}.png"
    
    # Get plot directory
    if plot_dir is None:
        plot_dir = get_forecast_plots_dir(model_path)
    
    # Join and return
    return os.path.join(plot_dir, os.path.basename(plot_file))


def build_model_artifact_path(model_path: str, artifact_type: str) -> str:
    """
    Build path for model artifacts (prophet_params, arima, etc.).
    Unified function to avoid duplication of replace logic.
    
    Args:
        model_path: Path to main model file (e.g., "model.pkl" or "model_forecast.pkl")
        artifact_type: Type of artifact ("prophet_params", "arima", etc.)
    
    Returns:
        Path to artifact file
    """
    if model_path.endswith('_forecast.pkl'):
        return model_path.replace('_forecast.pkl', f'_{artifact_type}.pkl')
    else:
        return model_path.replace('.pkl', f'_{artifact_type}.pkl')


def combine_host_pod(host_df, pod_df, metric_name):
    """
    Combine host and pod data by averaging them per timestamp.
    
    Shared utility function to avoid duplication between training and forecast modes.
    
    Args:
        host_df: DataFrame with host metrics (must have 'timestamp' and 'value' columns)
        pod_df: DataFrame with pod metrics (must have 'timestamp' and 'value' columns)
        metric_name: Name of the metric (for logging/debugging, not used in calculation)
    
    Returns:
        DataFrame with combined metrics (columns: 'timestamp', 'value')
    """
    import pandas as pd
    
    if host_df.empty and pod_df.empty:
        return pd.DataFrame()
    
    host_agg = host_df.groupby('timestamp')['value'].mean().reset_index(name='host')
    pod_agg = pod_df.groupby('timestamp')['value'].mean().reset_index(name='pod')
    
    # Merge and average
    combined = pd.merge(host_agg, pod_agg, on='timestamp', how='outer')
    combined['value'] = (combined['host'].fillna(0) + combined['pod'].fillna(0)) / 2
    # If one is missing, use the available one
    combined.loc[combined['host'].isna(), 'value'] = combined.loc[combined['host'].isna(), 'pod']
    combined.loc[combined['pod'].isna(), 'value'] = combined.loc[combined['pod'].isna(), 'host']
    
    return combined[['timestamp', 'value']]

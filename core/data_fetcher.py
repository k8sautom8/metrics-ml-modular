"""
Data Fetcher Module - VictoriaMetrics/Prometheus Data Fetching

Handles all data fetching from VictoriaMetrics/Prometheus and preprocessing.
Extracted from metrics.py to follow single source of truth principle.

Functions:
- fetch_victoriametrics_metrics(): Fetch raw metrics from VictoriaMetrics API
- calculate_adaptive_step(): Calculate adaptive step size for large time ranges
- fetch_and_preprocess_data(): Fetch and preprocess metrics data with chunking support
"""

import pandas as pd
import requests
from typing import Optional
from core.config import VM_BASE_URL, STEP, START_HOURS_AGO
from core.utils import canonical_identity

# Lazy imports to avoid circular dependencies
def _get_log_verbose():
    """Get log_verbose function if available."""
    try:
        import metrics
        return getattr(metrics, 'log_verbose', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

def _get_log_debug():
    """Get log_debug function if available."""
    try:
        import metrics
        return getattr(metrics, 'log_debug', lambda msg, level=1: None)
    except (ImportError, AttributeError):
        return lambda msg, level=1: None

def _get_register_source_identity():
    """Get register_source_identity function if available."""
    try:
        import metrics
        return getattr(metrics, 'register_source_identity', lambda alias, raw_value: None)
    except (ImportError, AttributeError):
        return lambda alias, raw_value: None


def _extract_metric_name(query: str) -> str:
    """
    Extract a readable metric name from a PromQL query.
    
    Args:
        query: PromQL query string
    
    Returns:
        Human-readable metric name
    """
    # Common patterns to identify metrics
    if 'node_cpu_seconds_total' in query or 'cpu' in query.lower():
        if 'container_cpu' in query:
            return 'Pod CPU'
        return 'Host CPU'
    elif 'node_memory' in query or 'memory' in query.lower():
        if 'container_memory' in query:
            return 'Pod Memory'
        return 'Host Memory'
    elif 'disk_io_wait' in query.lower() or 'disk_io' in query.lower():
        return 'Disk I/O Wait'
    elif 'net_tx_bw' in query.lower() or 'network' in query.lower():
        return 'Network TX'
    elif 'filesystem' in query.lower() or 'disk' in query.lower():
        return 'Disk Usage'
    else:
        # Try to extract metric name from query
        import re
        match = re.search(r'(\w+)\s*\{', query)
        if match:
            metric = match.group(1)
            # Clean up common prefixes
            metric = metric.replace('node_', '').replace('container_', '')
            return metric.replace('_', ' ').title()
        return 'Metrics'


def fetch_victoriametrics_metrics(
    query: str,
    start: int,
    end: int,
    step: str = STEP,
    silent_422: bool = False,
    metric_name: Optional[str] = None
) -> pd.DataFrame:
    """
    Fetch metrics from VictoriaMetrics.
    
    Args:
        query: PromQL query string
        start: Start timestamp (Unix seconds)
        end: End timestamp (Unix seconds)
        step: Step size (e.g., "60s", "300s")
        silent_422: If True, don't print error message for 422 errors (used for retry logic)
        metric_name: Optional metric name for logging
    
    Returns:
        DataFrame with metrics data, or empty DataFrame on error
    """
    log_verbose = _get_log_verbose()
    
    params = {'query': query, 'start': start, 'end': end, 'step': step}
    try:
        r = requests.get(VM_BASE_URL, params=params, timeout=30, verify=False)
        r.raise_for_status()
        data = r.json()
        if data['status'] != 'success':
            raise ValueError(data.get('error'))
        result = data['data']['result']
        metric_label = f"{metric_name}: " if metric_name else ""
        log_verbose(f"{metric_label}Query returned {len(result)} series.", level=2)
        if not result:
            return pd.DataFrame()
        rows = []
        for s in result:
            df = pd.DataFrame(s['values'], columns=['ts', 'value'])
            df['ts'] = pd.to_datetime(df['ts'], unit='s')
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            for k, v in s['metric'].items():
                df[k] = v
            rows.append(df)
        return pd.concat(rows, ignore_index=True)
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 422:
            if not silent_422:
                # Query rejected - will be handled by chunking logic
                pass
        # Return empty DataFrame to signal failure (caller will retry)
        return pd.DataFrame()
    except Exception as e:
        if not silent_422:
            print(f"Query error: {e}")
        return pd.DataFrame()


def calculate_adaptive_step(hours_ago: int, base_step: str = STEP) -> str:
    """
    Calculate adaptive step size for large time ranges to avoid VictoriaMetrics query limits.
    
    VictoriaMetrics may reject queries with too many data points. This function increases
    step size for larger time ranges to keep queries manageable.
    
    IMPORTANT: Accounts for multiple series (instances/nodes) - queries often return
    data for many instances, so we need to be conservative with step sizing.
    
    Args:
        hours_ago: Number of hours to query
        base_step: Base step size (default: STEP from config)
    
    Returns:
        str: Step size string (e.g., "60s", "300s", "600s")
    """
    # Parse base step to seconds
    base_step_sec = int(base_step.rstrip('s'))
    
    # Calculate time range in seconds
    time_range_sec = hours_ago * 3600
    
    # Target: keep data points per series under ~15,000
    # We use a conservative target because queries often return multiple series
    # (one per instance/node). With 10 instances, 15k points each = 150k total points
    # VictoriaMetrics typically rejects queries with >100k-200k total points
    target_points_per_series = 15000
    calculated_step_sec = max(base_step_sec, int(time_range_sec / target_points_per_series))
    
    # Round UP to next common step size for safety (more conservative)
    # This ensures we stay well under limits even with many series
    if calculated_step_sec <= 60:
        return "60s"  # 1 minute
    elif calculated_step_sec <= 300:
        return "300s"  # 5 minutes (use this for 360-720 hours)
    elif calculated_step_sec <= 600:
        return "600s"  # 10 minutes
    elif calculated_step_sec <= 1800:
        return "1800s"  # 30 minutes
    elif calculated_step_sec <= 3600:
        return "3600s"  # 1 hour
    else:
        # For very large ranges, use 1 hour step (max reasonable)
        return "3600s"  # 1 hour


def fetch_and_preprocess_data(
    query: str,
    start_hours_ago: int = START_HOURS_AGO,
    step: str = STEP
) -> pd.DataFrame:
    """
    Fetch and preprocess metrics data from VictoriaMetrics.
    
    Handles:
    - Large time ranges via chunking (360h chunks)
    - Adaptive step sizing for failed queries
    - Data normalization (CPU clipping, memory normalization)
    - Entity canonicalization
    - Deduplication and aggregation
    
    Args:
        query: PromQL query string
        start_hours_ago: Number of hours to look back (default: START_HOURS_AGO from config)
        step: Step size for queries (default: STEP from config)
    
    Returns:
        Preprocessed DataFrame with columns: timestamp, value, entity, and metric labels
    """
    log_verbose = _get_log_verbose()
    log_debug = _get_log_debug()
    register_source_identity = _get_register_source_identity()
    
    # Extract metric name for better logging
    metric_name = _extract_metric_name(query)
    
    # Warn about very large time ranges that may cause performance issues
    if start_hours_ago > 8760:  # > 1 year
        print(f"  ⚠️  Warning: START_HOURS_AGO={start_hours_ago} ({start_hours_ago/24:.1f} days) is very large.")
        print(f"     This may cause slow queries and high memory usage. Consider using a smaller value.")
    elif start_hours_ago > 4380:  # > 6 months
        log_verbose(f"  → Large time range: {start_hours_ago}h ({start_hours_ago/24:.1f} days) - processing may take longer")
    
    start = int((pd.Timestamp.now() - pd.Timedelta(hours=start_hours_ago)).timestamp())
    end   = int(pd.Timestamp.now().timestamp())
    
    # MAXIMIZE DATA: Try with base step first (60s) to get maximum data points
    # For large time ranges (>360h), use chunking by default to avoid 422 errors
    # This saves time by not attempting the full query first
    chunk_hours = 360
    if start_hours_ago > chunk_hours:
        # Use chunking by default for large time ranges
        total_chunks = int((end - start) / (chunk_hours * 3600)) + 1
        log_verbose(f"  Fetching {metric_name}: splitting into {total_chunks} chunks ({chunk_hours}h each)...", level=2)
        all_chunks = []
        chunk_start = start
        chunk_num = 1
        
        while chunk_start < end:
            chunk_end = min(chunk_start + (chunk_hours * 3600), end)
            chunk_df = fetch_victoriametrics_metrics(query, chunk_start, chunk_end, step, silent_422=True, metric_name=metric_name)
            if not chunk_df.empty:
                all_chunks.append(chunk_df)
                log_debug(f"    Chunk {chunk_num}/{total_chunks}: {len(chunk_df):,} rows", level=2)
            else:
                # If chunk fails, try adaptive step for this chunk only
                chunk_hours_actual = (chunk_end - chunk_start) / 3600
                adaptive_step = calculate_adaptive_step(chunk_hours_actual, base_step=step)
                chunk_df = fetch_victoriametrics_metrics(query, chunk_start, chunk_end, adaptive_step, silent_422=True, metric_name=metric_name)
                if not chunk_df.empty:
                    all_chunks.append(chunk_df)
                    log_debug(f"    Chunk {chunk_num}/{total_chunks}: {len(chunk_df):,} rows (using {adaptive_step})", level=2)
            
            chunk_start = chunk_end
            chunk_num += 1
        
        if all_chunks:
            df = pd.concat(all_chunks, ignore_index=True)
            # Remove duplicates at chunk boundaries (same timestamp + instance)
            # Identify grouping columns
            group_cols = ['ts']
            for col in ['instance', 'entity', 'node', 'hostname', 'mountpoint', 'filesystem']:
                if col in df.columns:
                    group_cols.append(col)
            rows_before_dedup = len(df)
            df = df.drop_duplicates(subset=group_cols, keep='first')
            rows_after_dedup = len(df)
            df = df.sort_values('ts').reset_index(drop=True)
            print(f"  ✓ {metric_name}: {len(df):,} total rows from {len(all_chunks)} chunks")
            if rows_before_dedup != rows_after_dedup:
                log_verbose(f"  Deduplication: {rows_before_dedup:,} → {rows_after_dedup:,} rows (removed {rows_before_dedup - rows_after_dedup:,} duplicates)", level=2)
        else:
            print(f"  ✗ {metric_name}: Query failed - all chunks failed")
            df = pd.DataFrame()
    else:
        # Small range - try direct query first
        df = fetch_victoriametrics_metrics(query, start, end, step, metric_name=metric_name)
        
        # If query failed with 422, try adaptive step
        if df.empty:
            adaptive_step = calculate_adaptive_step(start_hours_ago, base_step=step)
            if adaptive_step != step:
                log_verbose(f"  {metric_name}: Retrying with adaptive step ({adaptive_step})...", level=2)
                df = fetch_victoriametrics_metrics(query, start, end, adaptive_step, silent_422=True, metric_name=metric_name)
                if not df.empty:
                    log_verbose(f"  ✓ Retry successful", level=2)
                else:
                    print(f"  ✗ {metric_name}: Query failed - retry with adaptive step also failed")
        else:
            # Print success message for direct queries (non-chunked)
            print(f"  ✓ {metric_name}: {len(df):,} total rows")
    if df.empty:
        return pd.DataFrame()

    if 'memory' in query.lower():
        mx = df['value'].max()
        df['value'] = df['value'] / mx if mx > 0 else df['value']
    elif 'cpu' in query.lower():
        df['value'] = df['value'].clip(0, 1)

    df['hour'] = df['ts'].dt.hour
    df['day_of_week'] = df['ts'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    id_source = None
    for candidate in ['node', 'hostname', 'instance', 'pod', 'device']:
        if candidate in df.columns:
            id_source = candidate
            break
    if id_source:
        df['entity'] = df[id_source].fillna(df.get('instance'))
    else:
        df['entity'] = df.get('instance', 'unknown')

    df['raw_entity'] = df['entity'].copy()
    if 'instance' in df.columns:
        df['raw_instance'] = df['instance'].copy()
    else:
        df['raw_instance'] = df['entity'].copy()

    df['entity'] = df['entity'].apply(canonical_identity)

    group_cols = ['ts']
    for col in ['instance', 'node', 'hostname', 'entity']:
        if col in df.columns:
            group_cols.append(col)
    # Preserve mountpoint/filesystem columns for disk data
    for col in ['mountpoint', 'filesystem']:
        if col in df.columns:
            group_cols.append(col)
    # Do not include cluster labels in group_cols - they can vary for the same entity
    # and would cause incorrect row reduction. Instead, preserve them via aggregation.
    cluster_label_cols = ['cluster', 'cluster_id', 'cluster_name', 'cluster_label', 
                         'kubernetes_cluster', 'k8s_cluster']
    
    agg_spec = {
        'value':'mean',
        'hour':'first',
        'day_of_week':'first',
        'is_weekend':'first'
    }
    if 'raw_entity' in df.columns:
        agg_spec['raw_entity'] = 'first'
    if 'raw_instance' in df.columns:
        agg_spec['raw_instance'] = 'first'
    # Preserve cluster labels via aggregation (not grouping) to avoid row reduction
    for col in cluster_label_cols:
        if col in df.columns:
            agg_spec[col] = 'first'  # Use 'first' to preserve cluster label without grouping by it
    
    # Diagnostic: Check row counts before and after groupby
    rows_before_groupby = len(df)
    if 'memory' in query.lower() or 'mem' in query.lower():
        log_debug(f"DEBUG fetch_and_preprocess_data (memory): Before groupby: {rows_before_groupby} rows, group_cols: {group_cols}", level=2)
        if len(df) > 0:
            log_debug(f"  Unique timestamps: {df['ts'].nunique()}, unique entities: {df['entity'].nunique() if 'entity' in df.columns else 'N/A'}", level=2)
    
    df = df.groupby(group_cols).agg(agg_spec).reset_index()
    
    rows_after_groupby = len(df)
    if 'memory' in query.lower() or 'mem' in query.lower():
        log_debug(f"DEBUG fetch_and_preprocess_data (memory): After groupby: {rows_after_groupby} rows (reduced by {rows_before_groupby - rows_after_groupby} rows)", level=2)
        if rows_before_groupby != rows_after_groupby:
            log_debug(f"  ⚠️ Groupby reduced rows from {rows_before_groupby} to {rows_after_groupby} (removed {rows_before_groupby - rows_after_groupby} rows)", level=2)

    # Pre-processing complete (row count already shown in combined chunks message)
    df = df.rename(columns={'ts':'timestamp'}).sort_values('timestamp')
    if 'entity' in df.columns:
        df['entity'] = df['entity'].map(canonical_identity)
        if 'raw_entity' in df.columns:
            for entity, raw_val in df[['entity','raw_entity']].dropna().itertuples(index=False, name=None):
                register_source_identity(entity, raw_val)
        if 'raw_instance' in df.columns:
            for entity, raw_inst in df[['entity','raw_instance']].dropna().itertuples(index=False, name=None):
                register_source_identity(entity, raw_inst)
    return df


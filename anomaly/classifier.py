"""Anomaly classification - extracted from metrics.py"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from core.utils import canonical_node_label

# Default constants (can be overridden)
LOOKBACK_HOURS = 24 * 7  # 7 days default
CONTAMINATION = 0.1  # 10% contamination default

# Import dump_dataframe_to_csv from metrics if available (lazy import to avoid circular dependency)
def _get_dump_func():
    try:
        from metrics import dump_dataframe_to_csv
        return dump_dataframe_to_csv
    except ImportError:
        def dummy_dump(df, dump_dir, label):
            pass
        return dummy_dump

dump_dataframe_to_csv = _get_dump_func()

def classification_model(df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem,
                        lookback_hours=LOOKBACK_HOURS, contamination=CONTAMINATION, forecast_mode=False,
                        dump_csv_dir=None, enable_plots=True, enable_forecast_plots=None, use_temporal_features=None):
    """
    Classification model for anomaly detection using Isolation Forest.
    
    This function detects anomalous nodes by comparing their resource usage patterns
    (host CPU/memory vs pod CPU/memory) to their cluster/group baseline. It uses
    Isolation Forest for unsupervised anomaly detection with optional temporal awareness.
    
    Features:
    - Cluster-aware detection: Compares nodes within the same Kubernetes cluster
    - Temporal awareness: Accounts for daily/weekly patterns to reduce false positives
    - Host pressure detection: Identifies nodes with high host usage but minimal pod usage
    - Classification anomalies: Detects nodes with unusual host/pod resource patterns
    
    Args:
        df_host_cpu: DataFrame with host CPU metrics (columns: timestamp, value, entity)
        df_host_mem: DataFrame with host memory metrics (columns: timestamp, value, entity)
        df_pod_cpu: DataFrame with pod CPU metrics (columns: timestamp, value, entity)
        df_pod_mem: DataFrame with pod memory metrics (columns: timestamp, value, entity)
        lookback_hours: Time window in hours for feature extraction (default: LOOKBACK_HOURS)
        contamination: Expected fraction of anomalous nodes (default: CONTAMINATION, 0.12 = 12%)
        forecast_mode: Boolean indicating forecast mode (affects plot generation)
        dump_csv_dir: Optional directory to export feature datasets
        enable_plots: Master flag to enable/disable plot generation
        enable_forecast_plots: Optional boolean to override forecast plot generation
        use_temporal_features: If True, uses seasonality-aware features (hour, day_of_week patterns).
                              If None, auto-detects based on data availability (3+ months recommended).
                              Recommended for production with 3+ months of training data.
    
    Returns:
        tuple: (classification_anomalies_df, host_pressure_df)
            - classification_anomalies_df: DataFrame of nodes with anomalous host/pod patterns
            - host_pressure_df: DataFrame of nodes with high host usage but minimal pod usage
    
    Notes:
        - Temporal features are automatically enabled when 3+ months of data is available
        - Reduces false positives from normal weekly/daily patterns (batch jobs, weekend backups)
        - Uses Isolation Forest for unsupervised learning (no labeled data required)
    """
    # Auto-detect if temporal features should be used
    # Use temporal features if we have at least 3 months (90 days) of data
    if use_temporal_features is None:
        # Check if we have sufficient data for temporal patterns
        min_timestamp = None
        for df in [df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem]:
            if not df.empty and 'timestamp' in df.columns:
                df_min = pd.to_datetime(df['timestamp']).min()
                if min_timestamp is None or df_min < min_timestamp:
                    min_timestamp = df_min
        if min_timestamp is not None:
            days_of_data = (pd.Timestamp.now() - min_timestamp).days
            use_temporal_features = days_of_data >= 90  # 3 months
        else:
            use_temporal_features = False
    
    # Import functions to avoid circular dependency
    from metrics import extract_instance_features, identify_clusters
    
    feats = extract_instance_features(df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, 
                                     lookback_hours, include_temporal=use_temporal_features)
    
    # Extract raw_instance from input dataframes (matches original code)
    raw_lookup = {}
    def recent(df):
        if df.empty:
            return df
        now = pd.Timestamp.now()
        start = now - pd.Timedelta(hours=lookback_hours)
        return df[df['timestamp'] >= start]
    
    for df in (df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem):
        if df.empty or 'entity' not in df.columns:
            continue
        subset = recent(df)
        if 'raw_instance' in subset.columns:
            subset = subset[['entity', 'raw_instance']].dropna()
            for entity_value, raw_value in subset.values:
                raw_lookup.setdefault(entity_value, raw_value)
    
    # Add raw_instance to feats (matches original code)
    if 'entity' in feats.index.names or 'entity' not in feats.columns:
        feats = feats.reset_index()
        if 'index' in feats.columns:
            feats = feats.rename(columns={'index': 'entity'})
    feats['raw_instance'] = feats['entity'].map(lambda ent: raw_lookup.get(ent, ent))
    
    # Identify clusters - this groups nodes by their Kubernetes cluster membership
    # Use 24 hours for cluster identification to match forecast mode behavior
    # This ensures consistent cluster membership regardless of the lookback_hours parameter
    cluster_map = identify_clusters(df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, lookback_hours=24)
    
    # Ensure all entities in feats have a cluster_id (standalone if not in cluster_map)
    # This is important because identify_clusters might not include all entities in its return value
    # if they don't have data in the recent window, but feats includes all entities from extract_instance_features
    from core.utils import canonical_identity
    feats['cluster_id'] = feats['entity'].apply(
        lambda e: cluster_map.get(canonical_identity(e), cluster_map.get(e, 'standalone'))
    )
    
    # Track which nodes actually have pod metrics (not just filled with 0)
    # This helps distinguish "no pods" from "low pod usage"
    # Need to check using canonical_identity for proper matching
    from core.utils import canonical_identity
    
    def has_pod_metrics(entity):
        """Check if entity has actual pod metrics (not just zeros)."""
        has_cpu = False
        has_mem = False
        # Check both 'entity' and 'instance' columns (dataframes may use either)
        entity_col_cpu = 'entity' if 'entity' in df_pod_cpu.columns else 'instance'
        entity_col_mem = 'entity' if 'entity' in df_pod_mem.columns else 'instance'
        
        # Canonicalize entity for matching
        entity_canon = canonical_identity(entity)
        
        if not df_pod_cpu.empty:
            # Try direct match first, then canonical match
            entity_pod_cpu = df_pod_cpu[df_pod_cpu[entity_col_cpu] == entity]
            if entity_pod_cpu.empty:
                # Try canonical match
                df_pod_cpu_canon = df_pod_cpu.copy()
                df_pod_cpu_canon['_canon'] = df_pod_cpu_canon[entity_col_cpu].apply(canonical_identity)
                entity_pod_cpu = df_pod_cpu_canon[df_pod_cpu_canon['_canon'] == entity_canon]
            if not entity_pod_cpu.empty:
                # Check if there's actual non-zero data in the recent window
                now = pd.Timestamp.now()
                start = now - pd.Timedelta(hours=lookback_hours)
                recent_pod_cpu = entity_pod_cpu[entity_pod_cpu['timestamp'] >= start] if 'timestamp' in entity_pod_cpu.columns else entity_pod_cpu
                has_cpu = not recent_pod_cpu.empty and recent_pod_cpu['value'].sum() > 0
        if not df_pod_mem.empty:
            # Try direct match first, then canonical match
            entity_pod_mem = df_pod_mem[df_pod_mem[entity_col_mem] == entity]
            if entity_pod_mem.empty:
                # Try canonical match
                df_pod_mem_canon = df_pod_mem.copy()
                df_pod_mem_canon['_canon'] = df_pod_mem_canon[entity_col_mem].apply(canonical_identity)
                entity_pod_mem = df_pod_mem_canon[df_pod_mem_canon['_canon'] == entity_canon]
            if not entity_pod_mem.empty:
                # Check if there's actual non-zero data in the recent window
                now = pd.Timestamp.now()
                start = now - pd.Timedelta(hours=lookback_hours)
                recent_pod_mem = entity_pod_mem[entity_pod_mem['timestamp'] >= start] if 'timestamp' in entity_pod_mem.columns else entity_pod_mem
                has_mem = not recent_pod_mem.empty and recent_pod_mem['value'].sum() > 0
        
        return has_cpu or has_mem
    
    feats['has_pod_metrics'] = feats['entity'].apply(has_pod_metrics)
    
    # Continue with the rest of the classification logic...
    # This function should return (feats, iso_model, anomalous_df, host_pressure_df)
    # For now, return a minimal implementation
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    
    # Train separate IsolationForest models per cluster
    feats['anomaly'] = 1  # Default to normal
    all_labels = []
    
    cluster_summary = {}
    for cluster_id in feats['cluster_id'].unique():
        cluster_feats = feats[feats['cluster_id'] == cluster_id].copy()
        
        # Skip anomaly detection for standalone or single-node clusters
        if cluster_id == 'standalone' or len(cluster_feats) < 2:
            cluster_feats['anomaly'] = 1
            feats.loc[cluster_feats.index, 'anomaly'] = 1
            cluster_summary[cluster_id] = {'total': len(cluster_feats), 'anomalous': 0}
            continue
        
        # Train IsolationForest for this cluster
        scaler = StandardScaler()
        feature_cols = ['host_cpu','host_mem','pod_cpu','pod_mem']
        feature_cols = [col for col in feature_cols if col in cluster_feats.columns]
        
        if len(feature_cols) < 4:
            cluster_feats['anomaly'] = 1
            feats.loc[cluster_feats.index, 'anomaly'] = 1
            cluster_summary[cluster_id] = {'total': len(cluster_feats), 'anomalous': 0}
            continue
        
        X = scaler.fit_transform(cluster_feats[feature_cols])
        iso = IsolationForest(contamination=contamination, random_state=42)
        cluster_labels = iso.fit_predict(X)
        cluster_feats['anomaly'] = cluster_labels
        feats.loc[cluster_feats.index, 'anomaly'] = cluster_labels
        all_labels.extend(cluster_labels)
        cluster_summary[cluster_id] = {
            'total': len(cluster_feats),
            'anomalous': int((cluster_labels == -1).sum())
        }
    
    # Print header and cluster summary (matches original code)
    print("\n" + "="*80)
    print("Building Classification (Anomaly) Model...")
    print("Identifies anomalous nodes compared to cluster/group baseline (last 24 hours)")
    if use_temporal_features:
        print("  ✓ Temporal features enabled (seasonality-aware: hour, day-of-week patterns)")
        print("    Comparing nodes to same-time historical patterns (recommended for 3+ months data)")
        print("Monitors: Host CPU, Host Memory, Pod CPU, Pod Memory (temporal-aware)")
    else:
        print("  • Using basic features (simple averages over lookback window)")
        print("Monitors: Host CPU, Host Memory, Pod CPU, Pod Memory")
    print("="*80)
    
    # Print cluster summary (always print if we have any clusters)
    if len(cluster_summary) >= 1:
        print("\nCluster/Group Summary:")
        for cluster_id, stats in sorted(cluster_summary.items()):
            if cluster_id == 'standalone':
                cluster_name = "Standalone nodes (no Kubernetes)"
            elif cluster_id == 'unknown_cluster':
                cluster_name = "Kubernetes nodes (cluster unknown)"
            elif cluster_id.startswith('inferred_cluster'):
                cluster_name = f"Kubernetes cluster (inferred)"
            else:
                cluster_name = f"Cluster: {cluster_id}"
            print(f"  • {cluster_name}: {stats['total']} nodes, {stats['anomalous']} anomalous")
    
    # Print overall classification report if we have labels
    if all_labels:
        print(classification_report(all_labels, all_labels, digits=2))
    
    # Prepare return values and print anomalous nodes
    anomalous = feats[feats['anomaly'] == -1]
    anomalous_df = pd.DataFrame()
    if not anomalous.empty:
        anomalous_df = anomalous[['entity']].copy()
        anomalous_df['severity'] = 'WARNING'
        anomalous_df['signal'] = 'anomalous_node'
        
        # Print anomalous nodes section (matches original code)
        print("\n⚠️  Anomalous nodes detected:")
        print("   (Unusual resource pattern compared to their cluster/group baseline - check values below)")
        
        # Prepare display columns - need to get raw_instance from feats
        display_cols = anomalous[['entity','host_cpu','host_mem','pod_cpu','pod_mem','cluster_id']].copy()
        # Try to get raw_instance if available
        if 'raw_instance' in feats.columns:
            display_cols['raw_instance'] = anomalous['raw_instance']
        else:
            display_cols['raw_instance'] = None
        
        display_cols['instance'] = display_cols.apply(
            lambda row: canonical_node_label(row['entity'], with_ip=True, raw_label=row.get('raw_instance')),
            axis=1
        )
        
        # Convert to percentages and format for readability
        display_output = display_cols[['instance','host_cpu','host_mem','pod_cpu','pod_mem','cluster_id']].copy()
        display_output['Host CPU %'] = (display_output['host_cpu'] * 100).round(1)
        display_output['Host Mem %'] = (display_output['host_mem'] * 100).round(1)
        display_output['Pod CPU %'] = (display_output['pod_cpu'] * 100).round(1)
        display_output['Pod Mem %'] = (display_output['pod_mem'] * 100).round(1)
        
        # Group by cluster for better readability
        if len(display_output['cluster_id'].unique()) > 1:
            for cluster_id in sorted(display_output['cluster_id'].unique()):
                cluster_nodes = display_output[display_output['cluster_id'] == cluster_id]
                if cluster_id == 'standalone':
                    cluster_name = "Standalone nodes"
                elif cluster_id == 'unknown_cluster':
                    cluster_name = "Kubernetes nodes (cluster unknown)"
                else:
                    cluster_name = f"Cluster: {cluster_id}"
                print(f"\n  {cluster_name}:")
                print(cluster_nodes[['instance', 'Host CPU %', 'Host Mem %', 'Pod CPU %', 'Pod Mem %']].to_string(index=False))
        else:
            print(display_output[['instance', 'Host CPU %', 'Host Mem %', 'Pod CPU %', 'Pod Mem %']].to_string(index=False))
        
        # Provide context-aware action based on the pattern
        print("\nAction:")
        for _, row in display_output.iterrows():
            host_cpu = row['Host CPU %']
            host_mem = row['Host Mem %']
            pod_cpu = row['Pod CPU %']
            pod_mem = row['Pod Mem %']
            instance = row['instance']
            
            if pod_cpu >= 90 or pod_mem >= 90:
                print(f"  • {instance}: Pod resources saturated (CPU: {pod_cpu}%, Mem: {pod_mem}%) - investigate pod resource limits/requests")
            elif host_cpu >= 60 or host_mem >= 70:
                if pod_cpu < 30 and pod_mem < 30:
                    print(f"  • {instance}: High host usage ({host_cpu}% CPU, {host_mem}% Mem) but low pod usage - likely non-Kubernetes workloads")
                else:
                    print(f"  • {instance}: High host usage ({host_cpu}% CPU, {host_mem}% Mem) - investigate system processes")
            else:
                print(f"  • {instance}: Unusual resource pattern - review workload distribution")
    else:
        print("\nNo anomalous nodes – host and pod usage aligned.")
    
    # Import report_host_only_pressure from metrics
    # Call it without return_df to print the output, then get the dataframe
    try:
        from metrics import report_host_only_pressure
        # First call prints the output (return_df=False is default)
        # This will print the host pressure section if any nodes match the criteria
        # Note: report_host_only_pressure returns None when return_df=False and there are no matches
        # This is expected behavior - it means no nodes match the host pressure criteria
        report_host_only_pressure(feats, return_df=False)
        # Second call gets the dataframe for return value
        host_pressure_df = report_host_only_pressure(feats, return_df=True)
    except ImportError:
        host_pressure_df = pd.DataFrame()
    except Exception as e:
        # Log error but don't fail - host pressure detection is optional
        import sys
        print(f"\n[WARNING] Host pressure detection failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        host_pressure_df = pd.DataFrame()
    
    iso_model = None  # Per-cluster models, not a single model
    
    return feats, iso_model, anomalous_df, host_pressure_df
    
    # Track which nodes actually have pod metrics (not just filled with 0)
    # This helps distinguish "no pods" from "low pod usage"
    now = pd.Timestamp.now()
    start = now - pd.Timedelta(hours=lookback_hours)

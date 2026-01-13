"""Forecast mode execution - extracted from m.py"""
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from joblib import Parallel, delayed

# Import metrics functions at module level but delay execution
# This avoids circular import since m.py imports this module
# We'll use lazy imports inside the function

def run_forecast_mode(alert_webhook=None, pushgateway_url=None, csv_dump_dir=None, sli_slo_config_path=None, enable_plots=False, enable_forecast_plots=False, enable_backtest_plots=False, horizon_min=None, show_backtest=False, show_all_anomalies=False):
    """Forecast mode: generate forecasts using latest Prometheus data and cached models.
    Runs all forecasting models (CPU, Memory, Disk, I/O, Network) and displays predictions and anomalies.
    Optimized for frequent runs (e.g., every 15 seconds via external scheduler).
    
    Args:
        enable_plots: If True, enables plot generation (deprecated, use enable_forecast_plots/enable_backtest_plots)
        enable_forecast_plots: If True, generates and saves forecast plot files (PNG images)
        enable_backtest_plots: If True, generates and saves backtest plot files (PNG images)
        horizon_min: Forecast horizon in minutes (overrides HORIZON_MIN if provided)
    
    In forecast mode, typically only backtest plots are generated (no forecast plots).
    """
    # Import metrics at function level to avoid circular dependency
    import metrics as m
    from core.config import SHOW_ALL_ANOMALIES
    from core.model_config import get_anomaly_setting, load_model_config
    
    # Check both CLI flag and config flag
    bypass_thresholds_config = get_anomaly_setting('bypass_thresholds', False)
    if show_all_anomalies or bypass_thresholds_config:
        # Set module-level flag for anomaly detection code to use
        import core.config as config_module
        config_module.SHOW_ALL_ANOMALIES = True
        # Always print if bypass is enabled (from CLI or config)
        print("\n" + "="*80)
        print("⚠️  TEST MODE: Bypassing all anomaly detection thresholds")
        print("   Showing ALL potential anomalies regardless of thresholds")
        if show_all_anomalies:
            print("   (Enabled via --show-all-anomalies CLI flag)")
        elif bypass_thresholds_config:
            print("   (Enabled via model_config.yaml: anomaly_detection.bypass_thresholds)")
        print("="*80 + "\n")
    print_cpu_info = m.print_cpu_info
    CLI_PARALLEL_OVERRIDE = getattr(m, 'CLI_PARALLEL_OVERRIDE', None)
    MAX_WORKER_THREADS = getattr(m, 'MAX_WORKER_THREADS', 1)
    fetch_and_preprocess_data = m.fetch_and_preprocess_data
    load_disk_manifest = m.load_disk_manifest
    load_io_net_manifest = m.load_io_net_manifest
    refresh_dynamic_aliases = m.refresh_dynamic_aliases
    augment_aliases_from_dns = m.augment_aliases_from_dns
    infer_aliases_from_timeseries = m.infer_aliases_from_timeseries
    recanonicalize_entities = m.recanonicalize_entities
    summarize_instance_roles = m.summarize_instance_roles
    identify_clusters = m.identify_clusters
    extract_instance_features = m.extract_instance_features
    # Import classification_model from modular anomaly.classifier (same as training mode)
    from anomaly.classifier import classification_model
    canonical_identity = m.canonical_identity
    canonical_node_label = m.canonical_node_label
    predict_disk_full_days = m.predict_disk_full_days
    predict_io_and_network_crisis_with_backtest = m.predict_io_and_network_crisis_with_backtest
    predict_io_and_network_ensemble = m.predict_io_and_network_ensemble
    detect_golden_anomaly_signals = m.detect_golden_anomaly_signals
    load_sli_slo_config = m.load_sli_slo_config
    track_sli_slo = m.track_sli_slo
    format_sli_slo_report = m.format_sli_slo_report
    dispatch_alerts = m.dispatch_alerts
    DISK_MODEL_MANIFEST_PATH = m.DISK_MODEL_MANIFEST_PATH
    IO_NET_MODEL_MANIFEST_PATH = m.IO_NET_MODEL_MANIFEST_PATH
    
    # Import format_backtest_metrics if available
    try:
        from visualization.metrics_formatter import format_backtest_metrics
        format_backtest_metrics_available = True
    except ImportError:
        format_backtest_metrics = None
        format_backtest_metrics_available = False
    
    effective_horizon = horizon_min if horizon_min is not None else m.HORIZON_MIN
    horizon_hours = effective_horizon // 60
    horizon_mins = effective_horizon % 60
    horizon_display = f"{horizon_hours}h {horizon_mins}m" if horizon_hours > 0 else f"{horizon_mins}m"
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting Forecast Mode\n")
    print("Execution mode: FORECAST (using cached models, latest Prometheus data)")
    print(f"Forecast horizon: {effective_horizon} minutes ({horizon_display})")
    print("Running all forecasting models and displaying predictions + anomalies")
    print()  # Add blank line before CPU info
    m.print_cpu_info(cli_override=getattr(m, 'CLI_PARALLEL_OVERRIDE', None))
    print()  # Add blank line after CPU info
    # Steps: fetch metrics, run models, print summaries, dispatch alerts.
    
    m.refresh_dynamic_aliases()
    
    # Load manifests
    disk_manifest = m.load_disk_manifest(m.DISK_MODEL_MANIFEST_PATH)
    io_net_manifest = m.load_io_net_manifest(m.IO_NET_MODEL_MANIFEST_PATH)
    
    # Initialize alert dataframes
    disk_alerts = pd.DataFrame()
    crisis_df = pd.DataFrame()
    anomaly_df = pd.DataFrame()
    anomalies_df = pd.DataFrame()
    classification_anomalies_df = pd.DataFrame()
    host_pressure_df = pd.DataFrame()
    
    # ====================== IDENTIFY KUBERNETES CLUSTERS VS STANDALONE NODES ======================
    # Optimized queries per ML/QA recommendations: use avg_over_time for smoothing/downsampling
    # Host CPU: avg_over_time to smooth data, matching m.STEP (300s/5m)
    # Include 'cluster' in by() clause to preserve cluster labels if they exist
    q_host_cpu = '1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) by (instance, cluster)'
    q_host_mem = '(node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes) / node_memory_MemTotal_bytes'
    # Pod CPU: rate window matches m.STEP (300s/5m), sum by instance to correlate with host metrics
    # Include 'cluster' in by() clause to preserve cluster labels if they exist
    q_pod_cpu = 'sum(rate(container_cpu_usage_seconds_total{container!="POD",container!=""}[5m])) by (instance, cluster)'
    q_pod_mem = 'sum(container_memory_working_set_bytes{container!="POD",container!=""}[5m]) by (instance, cluster)'

    # OPTIMIZATION: Use reduced lookback for forecast mode (14 days instead of 15)
    # Prophet needs 7 days, ARIMA needs 14 days max (after rolling window optimization)
    # This reduces data fetching time significantly
    FORECAST_LOOKBACK_HOURS = 14 * 24  # 14 days = 336 hours (vs default 360 hours)
    print("Fetching metrics data...")
    df_hcpu = m.fetch_and_preprocess_data(q_host_cpu, start_hours_ago=FORECAST_LOOKBACK_HOURS)
    df_hmem = m.fetch_and_preprocess_data(q_host_mem, start_hours_ago=FORECAST_LOOKBACK_HOURS)
    df_pcpu = m.fetch_and_preprocess_data(q_pod_cpu, start_hours_ago=FORECAST_LOOKBACK_HOURS)
    df_pmem = m.fetch_and_preprocess_data(q_pod_mem, start_hours_ago=FORECAST_LOOKBACK_HOURS)
    
    # OPTIMIZATION: Alias resolution - only run DNS inference (fast), skip expensive timeseries correlation
    # Timeseries correlation is expensive and not critical for forecast mode
    # DNS inference is fast and provides immediate value
    m.augment_aliases_from_dns(df_hcpu, df_pcpu)
    # Skip infer_aliases_from_timeseries - expensive and not critical for forecast mode
    # Skip recanonicalize_entities - entities should already be canonicalized from training
    # Skip summarize_instance_roles - informational only, not needed for forecasting
    
    # OPTIMIZATION: Use minimal lookback for cluster identification (24h is sufficient)
    # Cluster membership doesn't change frequently, so we don't need full history
    cluster_map = m.identify_clusters(df_hcpu, df_hmem, df_pcpu, df_pmem, lookback_hours=24)
    
    # Group entities by cluster using shared function to avoid duplication
    from core.cluster_identifier import group_entities_by_cluster
    k8s_clusters, standalone_entities, unknown_cluster_entities = group_entities_by_cluster(
        df_hcpu, df_pcpu, cluster_map
    )
    
    print(f"\nNode Classification:")
    print(f"  • Kubernetes clusters: {len(k8s_clusters)}")
    for cluster_id, entities in sorted(k8s_clusters.items()):
        cluster_display = "inferred" if cluster_id.startswith('inferred_cluster') else cluster_id
        print(f"    - Cluster '{cluster_display}': {len(entities)} nodes")
    if unknown_cluster_entities:
        print(f"  • Kubernetes nodes (cluster unknown): {len(unknown_cluster_entities)}")
    print(f"  • Standalone nodes (no pods): {len(standalone_entities)}")
    
    # Import additional functions needed
    train_or_load_ensemble = m.train_or_load_ensemble
    sanitize_label = m.sanitize_label
    MODEL_DIR = m.MODEL_DIR
    HOST_MODEL_PATH = m.HOST_MODEL_PATH
    STANDALONE_MODEL_PATH = m.STANDALONE_MODEL_PATH
    FORECAST_PLOTS_DIR = m.FORECAST_PLOTS_DIR
    LOOKBACK_HOURS = m.LOOKBACK_HOURS
    CONTAMINATION = m.CONTAMINATION
    save_disk_manifest = m.save_disk_manifest
    save_io_net_manifest = m.save_io_net_manifest
    fetch_victoriametrics_metrics = m.fetch_victoriametrics_metrics
    _fetch_io_network_data = getattr(m, '_fetch_io_network_data', None)
    
    # Import shared utility function to avoid duplication
    from core.utils import combine_host_pod
    
    # ====================== KUBERNETES CLUSTER MODELS (Host + Pod per cluster) — FORECAST ======================
    k8s_cluster_forecasts = {}
    k8s_host_fc = None
    
    if k8s_clusters:
        print("\n" + "="*80)
        print(f"KUBERNETES CLUSTER MODELS (Host + Pod data per cluster) — FORECAST")
        print(f"Forecasts CPU and memory usage per Kubernetes cluster ({horizon_display} lookahead)")
        print("Monitors: Host CPU, Host Memory, Pod CPU, Pod Memory (combined per cluster)")
        print("="*80)
        
        entity_col_h = 'entity' if 'entity' in df_hcpu.columns else 'instance'
        entity_col_p = 'entity' if 'entity' in df_pcpu.columns else 'instance'
        
        def _process_single_cluster_forecast(cluster_id, cluster_entities, df_hcpu_snapshot, df_hmem_snapshot,
                                             df_pcpu_snapshot, df_pmem_snapshot, entity_col_h, entity_col_p,
                                             effective_horizon, csv_dump_dir, enable_plots, enable_forecast_plots,
                                             enable_backtest_plots, show_backtest):
            """Process a single cluster for forecast mode."""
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
                df_hcpu_cluster = df_hcpu_snapshot[df_hcpu_snapshot[entity_col_h].isin(cluster_entities)].copy()
                df_hmem_cluster = df_hmem_snapshot[df_hmem_snapshot[entity_col_h].isin(cluster_entities)].copy()
                df_pcpu_cluster = df_pcpu_snapshot[df_pcpu_snapshot[entity_col_p].isin(cluster_entities)].copy()
                df_pmem_cluster = df_pmem_snapshot[df_pmem_snapshot[entity_col_p].isin(cluster_entities)].copy()
                
                df_combined_cpu = combine_host_pod(df_hcpu_cluster, df_pcpu_cluster, 'cpu')
                df_combined_mem = combine_host_pod(df_hmem_cluster, df_pmem_cluster, 'mem')
                
                if df_combined_cpu.empty or df_combined_mem.empty:
                    return {'cluster_id': cluster_id, 'forecast': None, 'error': 'insufficient_data'}
                
                cluster_model_path = os.path.join(MODEL_DIR, f"k8s_cluster_{sanitize_label(cluster_id)}_forecast.pkl")
                # train_or_load_ensemble will automatically create the model if it doesn't exist
                _, cluster_fc, _, _ = train_or_load_ensemble(
                    df_combined_cpu,
                    df_combined_mem,
                    horizon_min=effective_horizon,
                    model_path=cluster_model_path,
                    force_retrain=False,
                    generate_fresh_forecast=True,
                    show_backtest=show_backtest,
                    dump_csv_dir=csv_dump_dir,
                    context={'node': 'k8s_cluster', 'cluster_id': cluster_id},
                    enable_plots=enable_plots,
                    enable_forecast_plots=enable_forecast_plots,
                    enable_backtest_plots=enable_backtest_plots
                )
                
                return {'cluster_id': cluster_id, 'forecast': cluster_fc, 'error': None}
            except Exception as e:
                return {'cluster_id': cluster_id, 'forecast': None, 'error': str(e)}
        
        # Determine number of workers (always use Parallel, n_workers=1 for sequential)
        n_workers = MAX_WORKER_THREADS if len(k8s_clusters) > 1 else 1
        use_parallel = n_workers > 1 and len(k8s_clusters) > 1
        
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
            delayed(_process_single_cluster_forecast)(
                cluster_id, cluster_entities, df_hcpu_snapshot, df_hmem_snapshot,
                df_pcpu_snapshot, df_pmem_snapshot, entity_col_h, entity_col_p,
                effective_horizon, csv_dump_dir, enable_plots, enable_forecast_plots,
                enable_backtest_plots, show_backtest
            )
            for cluster_id, cluster_entities in sorted(k8s_clusters.items())
        )
        
        # Process results
        successful = []
        warnings = []
        errors = []
        
        for result in processed_results:
            cluster_id = result['cluster_id']
            if result['error'] == 'insufficient_data':
                warnings.append(f"  ⚠ {cluster_id}: Insufficient data")
            elif result['error']:
                errors.append(f"  ✗ {cluster_id}: {result['error']}")
            elif result['forecast'] is not None:
                k8s_cluster_forecasts[cluster_id] = result['forecast']
                successful.append(f"  ✓ {cluster_id}")
        
        # Print results
        if successful:
            print(f"\n  Processed {len(successful)} cluster(s) successfully:")
            for msg in successful:
                print(msg)
        if warnings:
            print(f"\n  Warnings ({len(warnings)}):")
            for msg in warnings:
                print(msg)
        if errors:
            print(f"\n  Errors ({len(errors)}):")
            for msg in errors:
                print(msg)
        
        # Also create combined host forecast for all K8s nodes
        all_k8s_entities = set()
        for entities in k8s_clusters.values():
            all_k8s_entities.update(entities)
        
        if all_k8s_entities:
            df_hcpu_all_k8s = df_hcpu[df_hcpu[entity_col_h].isin(all_k8s_entities)].copy()
            df_hmem_all_k8s = df_hmem[df_hmem[entity_col_h].isin(all_k8s_entities)].copy()
            
            # train_or_load_ensemble will automatically create the model if it doesn't exist
            _, k8s_host_fc, _, _ = train_or_load_ensemble(
                df_hcpu_all_k8s,
                df_hmem_all_k8s,
                horizon_min=effective_horizon,
                model_path=HOST_MODEL_PATH,
                force_retrain=False,
                generate_fresh_forecast=True,
                show_backtest=show_backtest,
                dump_csv_dir=None,
                context={'node': 'k8s_host_all'},
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
    
    # ====================== STANDALONE MODELS — FORECAST ======================
    standalone_fc = None
    
    if standalone_entities:
        print("\n" + "="*80)
        print("STANDALONE MODEL (Host data only - no Kubernetes) — FORECAST")
        print(f"Forecasts CPU and memory usage for standalone nodes ({horizon_display} lookahead)")
        print("Monitors: Host CPU, Host Memory (no Kubernetes workloads)")
        print("="*80)
        
        entity_col = 'entity' if 'entity' in df_hcpu.columns else 'instance'
        df_hcpu_standalone = df_hcpu[df_hcpu[entity_col].isin(standalone_entities)].copy()
        df_hmem_standalone = df_hmem[df_hmem[entity_col].isin(standalone_entities)].copy()
        
        if not df_hcpu_standalone.empty and not df_hmem_standalone.empty:
            # train_or_load_ensemble will automatically create the model if it doesn't exist
            _, standalone_fc, _, _ = train_or_load_ensemble(
                df_hcpu_standalone,
                df_hmem_standalone,
                horizon_min=effective_horizon,
                model_path=STANDALONE_MODEL_PATH,
                force_retrain=False,
                generate_fresh_forecast=True,
                show_backtest=show_backtest,
                dump_csv_dir=csv_dump_dir,
                context={'node': 'standalone'},
                enable_plots=enable_plots,
                enable_forecast_plots=enable_forecast_plots,
                enable_backtest_plots=enable_backtest_plots
            )
    
    # ====================== ANOMALY DETECTION ======================
    # Classification model for anomaly detection (always run in forecast mode)
    # Identifies anomalous nodes compared to cluster/group baseline
    LOOKBACK_HOURS = getattr(m, 'LOOKBACK_HOURS', 24)
    CONTAMINATION = getattr(m, 'CONTAMINATION', 0.12)
    _, _, classification_anomalies_df, host_pressure_df = classification_model(
        df_hcpu,
        df_hmem,
        df_pcpu,
        df_pmem,
        lookback_hours=LOOKBACK_HOURS,
        contamination=CONTAMINATION,
        forecast_mode=True,
        dump_csv_dir=csv_dump_dir,
        enable_plots=enable_plots,
        enable_forecast_plots=enable_forecast_plots
    )
    
    # ====================== DISK FULL PREDICTION ======================
    disk_horizon_days = 7
    print("\n" + "="*80)
    print(f"DISK FULL PREDICTION ({disk_horizon_days}-day horizon) — FORECAST")
    print(f"Forecasts when disk usage will reach 90% threshold ({disk_horizon_days}-day lookahead)")
    print("Monitors: Disk usage percentage per node/mountpoint")
    print("="*80)
    
    q_disk = '''
    1 - (
      node_filesystem_avail_bytes{mountpoint=~"/$|/var$|/data$|/home$|/opt$"}
      /
      node_filesystem_size_bytes{mountpoint=~"/$|/var$|/data$|/home$|/opt$"}
    )
    '''
    
    # OPTIMIZATION: Use reduced lookback for disk data (14 days instead of 30)
    # Disk models only need recent data for minimal updates
    df_disk_raw = fetch_victoriametrics_metrics(
        query=q_disk,
        start=int((pd.Timestamp.now() - pd.Timedelta(hours=FORECAST_LOOKBACK_HOURS)).timestamp()),
        end=int(pd.Timestamp.now().timestamp()),
        step="1h"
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
        if 'entity' not in df_disk.columns:
            df_disk['entity'] = df_disk['instance'].map(lambda x: canonical_identity(str(x)))
        
        print(f"Analyzing {df_disk['instance'].nunique()} nodes, {df_disk['filesystem'].nunique()} mountpoints")
        
        disk_alerts, disk_manifest, manifest_changed, disk_metrics, disk_retrained_nodes = predict_disk_full_days(
            df_disk,
            horizon_days=disk_horizon_days,
            manifest=disk_manifest,
            retrain_targets=None,
            show_backtest=show_backtest,
            forecast_mode=True,
            dump_csv_dir=csv_dump_dir,
            enable_plots=enable_plots,
            enable_forecast_plots=enable_forecast_plots,
            enable_backtest_plots=enable_backtest_plots
        )
        if manifest_changed:
            save_disk_manifest(DISK_MODEL_MANIFEST_PATH, disk_manifest)
        
        # Print backtest metrics if show_backtest is True and disk_metrics exist
        # Check if disk_metrics has any keys (not just truthy check, since {} is falsy)
        if show_backtest and disk_metrics and len(disk_metrics) > 0:
            print("\n" + "="*80)
            print("DISK FULL PREDICTION — BACKTEST METRICS")
            print("="*80)
            # Use modular formatter if available
            if format_backtest_metrics_available and format_backtest_metrics:
                # Convert disk_metrics to format expected by formatter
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
                format_backtest_metrics(
                    metrics=formatted_metrics,
                    context={'node': 'Aggregated', 'signal': 'DISK_FULL'},
                    format_type='ensemble',
                    log_func=None
                )
            else:
                # Fallback: simple print
                if 'mae_ensemble' in disk_metrics:
                    print(f"Ensemble MAE: {disk_metrics.get('mae_ensemble', 'N/A'):.4f}")
                if 'mae_linear' in disk_metrics:
                    print(f"Linear MAE: {disk_metrics.get('mae_linear', 'N/A'):.4f}")
                if 'mae_prophet' in disk_metrics:
                    print(f"Prophet MAE: {disk_metrics.get('mae_prophet', 'N/A'):.4f}")
                if 'split_info' in disk_metrics:
                    split_info = disk_metrics['split_info']
                    train_frac = split_info.get('train_fraction', 0.8)
                    print(f"Train/Test Split: {train_frac*100:.0f}% / {(1-train_frac)*100:.0f}%")
                    print(f"Train: {split_info.get('train_points', 0)} points")
                    print(f"Test: {split_info.get('test_points', 0)} points")
        
        if not disk_alerts.empty:
            print("\nCRITICAL / WARNING DISKS:")
            critical = disk_alerts[disk_alerts['alert'].str.contains('CRITICAL', case=False, na=False)]
            warning = disk_alerts[disk_alerts['alert'].str.contains('WARNING', case=False, na=False)]
            soon = disk_alerts[disk_alerts['alert'].str.contains('SOON', case=False, na=False)]
            if not critical.empty:
                print("CRITICAL (<3 days to 90%):")
                print(critical[['instance', 'mountpoint', 'current_%', 'days_to_90pct']].to_string(index=False))
            if not warning.empty:
                print("WARNING (3–7 days to 90%):")
                print(warning[['instance', 'mountpoint', 'current_%', 'days_to_90pct']].to_string(index=False))
            if not soon.empty:
                print("SOON (7–30 days to 90%):")
                print(soon[['instance', 'mountpoint', 'current_%', 'days_to_90pct']].to_string(index=False))
            
            print("\nFULL ETA FOR ALL DISKS (90% threshold):")
            print(disk_alerts[['instance', 'mountpoint', 'current_%', 'days_to_90pct', 'ensemble_eta', 'linear_eta', 'prophet_eta', 'alert']].to_string(index=False))
            
            disk_csv_path = os.path.join(FORECAST_PLOTS_DIR, "disk_full_prediction.csv")
            disk_alerts.to_csv(disk_csv_path, index=False)
            print(f"\nFull report → {disk_csv_path}")
        else:
            print("No disk predictions generated")
    
    # ====================== I/O + NETWORK CRISIS PREDICTION ======================
    print("\n" + "="*80)
    io_net_crisis_horizon_days = 7
    
    # OPTIMIZATION: Use reduced lookback for I/O network data (14 days instead of 35)
    # I/O network models only need recent data for minimal updates
    if _fetch_io_network_data:
        io_net_data = _fetch_io_network_data(days_back=FORECAST_LOOKBACK_HOURS // 24)  # Convert hours to days
    else:
        io_net_data = None
    
    print("DISK I/O + NETWORK — CRISIS PREDICTION (FORECAST)")
    print(f"Predicts when I/O and network metrics will exceed thresholds ({io_net_crisis_horizon_days}-day lookahead)")
    print("Monitors: Disk I/O wait time, Network transmit bandwidth")
    print("="*80)
    
    crisis_df, io_net_manifest, io_net_manifest_changed = predict_io_and_network_crisis_with_backtest(
        horizon_days=io_net_crisis_horizon_days,
        test_days=7,
        plot_dir=None,
        force_retrain=False,
        manifest=io_net_manifest,
        retrain_targets=None,
        show_backtest=show_backtest,
        forecast_mode=True,
        dump_csv_dir=csv_dump_dir,
        enable_plots=enable_plots,
        enable_forecast_plots=enable_forecast_plots,
        enable_backtest_plots=enable_backtest_plots,
        prefetched_data=io_net_data
    )
    if io_net_manifest_changed:
        save_io_net_manifest(IO_NET_MODEL_MANIFEST_PATH, io_net_manifest)
    
    # ====================== I/O + NETWORK ENSEMBLE FORECAST ======================
    print("\n" + "="*80)
    print("UNIFIED CORRELATED ENSEMBLE MODEL — FORECAST")
    print(f"Forecasts I/O and network metrics per node ({horizon_display} lookahead)")
    print("Monitors: DISK_IO_WAIT, NET_TX_BW (correlated ensemble)")
    print("="*80)
    
    # Convert horizon from minutes to days (1440 minutes = 1 day)
    # Unified ensemble models use 7 days horizon (not effective_horizon which is for short-term forecasts)
    # effective_horizon (15 minutes) is for CPU/Memory short-term forecasts
    # Unified ensemble models need longer horizon for crisis prediction (7 days)
    unified_ensemble_horizon_days = 7
    
    io_net_crisis_df, io_net_anomaly_df, io_net_manifest, io_net_manifest_changed = predict_io_and_network_ensemble(
        horizon_days=unified_ensemble_horizon_days,
        manifest=io_net_manifest,
        retrain_targets=None,
        show_backtest=show_backtest,
        forecast_mode=True,
        dump_csv_dir=csv_dump_dir,
        enable_plots=enable_plots,
        enable_forecast_plots=enable_forecast_plots,
        enable_backtest_plots=enable_backtest_plots,
        prefetched_data=io_net_data
    )
    if io_net_manifest_changed:
        save_io_net_manifest(IO_NET_MODEL_MANIFEST_PATH, io_net_manifest)
    
    # Display I/O and Network anomalies if any (same format as training mode)
    # Filter out unified correlated model anomalies (they're displayed separately below)
    if not io_net_anomaly_df.empty and 'signal' in io_net_anomaly_df.columns:
        io_only_anomalies = io_net_anomaly_df[
            ~io_net_anomaly_df['signal'].str.contains('Multi-Metric|Anomaly.*Multi', case=False, na=False)
        ]
    else:
        io_only_anomalies = io_net_anomaly_df
    
    if not io_only_anomalies.empty:
        print(f"\n{len(io_only_anomalies)} I/O OR NETWORK ANOMALIES DETECTED:")
        print("\n" + "="*80)
        
        # Group by severity for better readability
        critical = io_only_anomalies[io_only_anomalies['severity'] == 'CRITICAL'] if 'severity' in io_only_anomalies.columns else pd.DataFrame()
        warning = io_only_anomalies[io_only_anomalies['severity'] == 'WARNING'] if 'severity' in io_only_anomalies.columns else pd.DataFrame()
        info = io_only_anomalies[io_only_anomalies['severity'] == 'INFO'] if 'severity' in io_only_anomalies.columns else pd.DataFrame()
        
        # Print human-readable descriptions if available
        if 'description' in io_only_anomalies.columns:
            for idx, row in io_only_anomalies.iterrows():
                print(f"\n{row['description']}")
                print("-" * 80)
        else:
            # Fallback to technical table if descriptions not available
            print(io_only_anomalies[['node', 'signal', 'current', 'severity', 'deviation_pct']].to_string(index=False))
        
        # Also show technical summary table for reference
        print("\n" + "="*80)
        print("TECHNICAL SUMMARY (for detailed analysis):")
        print("="*80)
        tech_cols = ['node', 'signal', 'current', 'severity', 'deviation_pct', 'score', 'mae_ensemble']
        tech_cols = [c for c in tech_cols if c in io_only_anomalies.columns]
        print(io_only_anomalies[tech_cols].to_string(index=False))
    
    # Display forecast summary if no crises/anomalies (forecast mode should show what was forecasted)
    # Check both I/O anomalies and unified anomalies
    unified_anomalies_check = anomaly_df[
        anomaly_df['signal'].str.contains('Multi-Metric|Anomaly.*Multi', case=False, na=False)
    ] if not anomaly_df.empty and 'signal' in anomaly_df.columns else pd.DataFrame()
    if io_net_crisis_df.empty and io_only_anomalies.empty and unified_anomalies_check.empty:
        # Count successful forecasts from manifest
        successful_forecasts = len([k for k, v in io_net_manifest.items() 
                                   if v.get('forecast') is not None or v.get('model') is not None])
        if successful_forecasts > 0:
            print(f"\n✓ Successfully generated forecasts for {successful_forecasts} node(s)")
            print("  All forecasts indicate healthy system performance within normal parameters.")
    
    # Update anomaly_df with unified ensemble anomaly results
    # Note: io_net_anomaly_df contains both I/O anomalies AND unified correlated model anomalies
    anomaly_df = io_net_anomaly_df
    
    # Display unified correlated model anomalies if any (separate from I/O anomalies)
    # These are multi-metric anomalies detected by the unified correlated ensemble model
    # Unified anomalies have signal names containing "Multi-Metric" or "Anomaly (Multi-Metric)"
    if not anomaly_df.empty and 'signal' in anomaly_df.columns:
        unified_anomalies = anomaly_df[
            anomaly_df['signal'].str.contains('Multi-Metric|Anomaly.*Multi', case=False, na=False)
        ]
    else:
        unified_anomalies = pd.DataFrame()
    
    if not unified_anomalies.empty:
        print(f"\n{len(unified_anomalies)} UNIFIED CORRELATED MODEL ANOMALIES DETECTED:")
        print("="*80)
        print("System performance showing unusual patterns (multi-metric analysis)")
        print("="*80)
        
        # Print detailed descriptions with specific metrics
        for idx, row in unified_anomalies.iterrows():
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
                
                if 'mae_ensemble' in row:
                    print(f"  Model confidence: MAE {row['mae_ensemble']:.6f} | Anomaly score: {row.get('score', 0):.3f}")
                print("-" * 80)
    
    # ====================== GOLDEN ANOMALY DETECTION ======================
    anomalies_df = detect_golden_anomaly_signals(hours=1)
    
    # ====================== SLI/SLO TRACKING ======================
    sli_slo_results = None
    if sli_slo_config_path and os.path.exists(sli_slo_config_path):
        sli_slo_config = load_sli_slo_config(config_path=sli_slo_config_path)
        if sli_slo_config:
            sli_slo_results = track_sli_slo(
                config=sli_slo_config,
                df_hcpu=df_hcpu,
                df_hmem=df_hmem,
                df_pcpu=df_pcpu,
                df_pmem=df_pmem
            )
            if sli_slo_results:
                print("\n" + format_sli_slo_report(sli_slo_results))
    
    # ====================== DISPATCH ALERTS ======================
    dispatch_alerts(
        disk_alerts=disk_alerts,
        crisis_df=crisis_df,
        anomaly_df=anomaly_df,
        anomalies_df=anomalies_df,
        classification_anomalies_df=classification_anomalies_df,
        host_pressure_df=host_pressure_df,
        alert_webhook=alert_webhook,
        pushgateway_url=pushgateway_url,
        sli_slo_results=sli_slo_results
    )
    
    print("\n" + "="*80)
    print("Forecast mode complete")
    print("="*80)

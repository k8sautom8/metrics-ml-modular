"""Cluster identification - extracted from metrics.py"""
import pandas as pd
import ipaddress
import socket
from core.utils import canonical_identity

# Default lookback hours (can be overridden)
LOOKBACK_HOURS = 24 * 7  # 7 days default
local_verbose_level = 0  # Default verbose level (0=quiet, 1=normal, 2=debug)

# Dummy logging functions (can be overridden by importing from metrics if needed)
def log_verbose(msg, level=1):
    """Dummy verbose logging - can be replaced by metrics.log_verbose if available"""
    if local_verbose_level >= level:
        print(msg)

def log_debug(msg, level=1):
    """Dummy debug logging - can be replaced by metrics.log_debug if available"""
    if local_verbose_level >= level:
        print(f"[DEBUG] {msg}")

# Dummy variables (will be imported from metrics at runtime if available)
INSTANCE_ALIAS_MAP = {}
SOURCE_REGISTRY = {}
CANON_SOURCE_MAP = {}
VERBOSE_LEVEL = 0  # Default verbose level

def identify_clusters(df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem, lookback_hours=LOOKBACK_HOURS):
    """
    Identify which nodes belong to which Kubernetes cluster.
    
    Strategy:
    1. Try to extract explicit cluster labels from Prometheus data (if available)
    2. If no explicit labels, infer clusters by grouping nodes that share pod instance patterns
    3. Nodes with no pod metrics are considered standalone (not part of any cluster)
    
    Returns:
        dict: Maps entity -> cluster_id (or 'standalone' for non-cluster nodes)
    """
    # Import variables from metrics if available (lazy import to avoid circular dependency)
    # Use local copies to avoid modifying module-level globals
    local_verbose_level = VERBOSE_LEVEL
    local_instance_alias_map = INSTANCE_ALIAS_MAP.copy()
    local_source_registry = SOURCE_REGISTRY.copy()
    local_canon_source_map = CANON_SOURCE_MAP.copy()
    
    try:
        import metrics
        local_verbose_level = getattr(metrics, 'VERBOSE_LEVEL', local_verbose_level)
        local_instance_alias_map = getattr(metrics, 'INSTANCE_ALIAS_MAP', local_instance_alias_map)
        local_source_registry = getattr(metrics, 'SOURCE_REGISTRY', local_source_registry)
        local_canon_source_map = getattr(metrics, 'CANON_SOURCE_MAP', local_canon_source_map)
    except (ImportError, AttributeError):
        pass  # Use defaults defined at module level
    
    now = pd.Timestamp.now()
    start = now - pd.Timedelta(hours=lookback_hours)
    
    cluster_map = {}
    
    # Step 1: Try to extract explicit cluster labels from Prometheus data
    # Check if cluster labels exist in any of the dataframes
    # IMPORTANT: Only assign nodes WITH PODS to clusters - nodes without pods are standalone
    cluster_labels_found = False
    
    # First, identify which nodes have pods (these are the only ones that should be in clusters)
    # IMPORTANT: Pod metrics have an 'instance' label that directly tells us which host the pod is on
    # Use that directly instead of trying to match via IPs/DNS
    nodes_with_pods = set()
    nodes_with_pods_raw = {}  # Track raw -> canonical mapping for alias resolution
    pod_instance_to_host = {}  # Map pod entity -> host instance (from instance label)
    if not df_pod_cpu.empty or not df_pod_mem.empty:
        for df in [df_pod_cpu, df_pod_mem]:
            if df.empty:
                continue
            recent_df = df[df['timestamp'] >= start] if 'timestamp' in df.columns else df
            entity_col = 'entity' if 'entity' in recent_df.columns else 'instance'
            
            # Pod metrics 'instance' column contains the hostname where the pod is running
            if 'instance' in recent_df.columns:
                for _, row in recent_df.iterrows():
                    pod_entity = row.get(entity_col)
                    host_instance = row.get('instance')
                    if pod_entity and host_instance:
                        pod_canonical = canonical_identity(pod_entity)
                        host_canonical = canonical_identity(host_instance)
                        nodes_with_pods.add(host_canonical)
                        nodes_with_pods_raw[host_canonical] = host_instance
                        pod_instance_to_host[pod_canonical] = host_canonical
            else:
                # Fallback: if no instance column, use entity (old behavior)
                for entity in recent_df[entity_col].unique():
                    canonical = canonical_identity(entity)
                    nodes_with_pods.add(canonical)
                    nodes_with_pods_raw[canonical] = entity
    
    # Verbose logging: cluster identification details
    if local_verbose_level >= 1:
        print(f"\n[DEBUG] Nodes with pods (from pod metrics instance label): {sorted(nodes_with_pods)}")
        print(f"[DEBUG] Raw pod instance -> canonical mapping: {nodes_with_pods_raw}")
        if pod_instance_to_host:
            print(f"[DEBUG] Pod entity -> host instance mapping: {pod_instance_to_host}")
        print(f"[DEBUG] local_instance_alias_map: {dict(list(local_instance_alias_map.items())[:20])}")  # Show first 20 entries
    
    # Now check for cluster labels, but only assign nodes that have pods
    for df in [df_host_cpu, df_host_mem, df_pod_cpu, df_pod_mem]:
        if df.empty:
            continue
        recent_df = df[df['timestamp'] >= start] if 'timestamp' in df.columns else df
        if recent_df.empty:
            continue
        
        # Check for common cluster label names
        cluster_label_candidates = ['cluster', 'cluster_id', 'cluster_name', 'cluster_label', 
                                   'kubernetes_cluster', 'k8s_cluster']
        for label in cluster_label_candidates:
            if label in recent_df.columns:
                cluster_labels_found = True
                # Map entities to their cluster, but ONLY if they have pods
                # Use 'entity' column first (already canonicalized by recanonicalize_entities)
                # Fall back to 'instance' only if 'entity' is not available
                # Process unique entities only (not all rows with timestamps)
                found_entities = set()
                missed_entities = set()
                processed_entities = set()  # Track which entities we've already processed
                
                for _, row in recent_df.iterrows():
                    entity = row.get('entity')
                    if not entity:
                        entity = row.get('instance')
                    cluster_id = row.get(label)
                    if entity and cluster_id:
                        entity_normalized = canonical_identity(entity)
                        # Only process each entity once
                        if entity_normalized in processed_entities:
                            continue
                        processed_entities.add(entity_normalized)
                        
                        # Only assign to cluster if node has pods
                        # Check canonicalized identity, and also check alias mapping and IP matching
                        has_pods = False
                        if entity_normalized in nodes_with_pods:
                            has_pods = True
                        else:
                            # Check if this entity maps to a pod entity via alias mapping
                            # e.g., 'pi' might map to 'host01' via local_instance_alias_map
                            if entity_normalized in local_instance_alias_map:
                                alias_target = canonical_identity(local_instance_alias_map[entity_normalized])
                                if alias_target in nodes_with_pods:
                                    has_pods = True
                                    # Update nodes_with_pods to include this entity too
                                    nodes_with_pods.add(entity_normalized)
                            
                            # Also check reverse: if any pod entity maps to this entity
                            if not has_pods:
                                for pod_entity in list(nodes_with_pods):  # Use list to avoid modification during iteration
                                    if pod_entity in local_instance_alias_map:
                                        if canonical_identity(local_instance_alias_map[pod_entity]) == entity_normalized:
                                            has_pods = True
                                            nodes_with_pods.add(entity_normalized)
                                            break
                            
                            # Also check IP matching via local_source_registry and local_canon_source_map
                            if not has_pods:
                                # Get IP for this entity
                                entity_ip = local_source_registry.get(entity_normalized) or local_canon_source_map.get(entity_normalized)
                                if entity_ip:
                                    # Check if any pod entity has the same IP
                                    for pod_entity in nodes_with_pods:
                                        pod_ip = local_source_registry.get(pod_entity) or local_canon_source_map.get(pod_entity)
                                        if pod_ip and pod_ip == entity_ip:
                                            has_pods = True
                                            nodes_with_pods.add(entity_normalized)
                                            break
                        
                        if has_pods:
                            cluster_map[entity_normalized] = str(cluster_id)
                            found_entities.add((entity, entity_normalized, cluster_id))
                        else:
                            missed_entities.add((entity, entity_normalized, cluster_id))
                
                # Debug output
                if local_verbose_level >= 1:
                    df_name = 'host_cpu' if df is df_host_cpu else 'host_mem' if df is df_host_mem else 'pod_cpu' if df is df_pod_cpu else 'pod_mem' if df is df_pod_mem else 'unknown'
                    print(f"\n[DEBUG] Cluster label '{label}' found in {df_name}")
                    print(f"[DEBUG] Unique entities assigned to cluster: {sorted(found_entities)}")
                    if missed_entities:
                        print(f"[DEBUG] Unique entities NOT assigned (no pods or mismatch): {sorted(missed_entities)}")
                        # Show why they're not matching
                        for raw, canonical, cluster_id in sorted(missed_entities):
                            in_pods = canonical in nodes_with_pods
                            print(f"  - {raw} -> {canonical}: in nodes_with_pods={in_pods}")
                    print(f"[DEBUG] All unique entities in this dataframe: {sorted(processed_entities)}")
                    print(f"[DEBUG] Missing from nodes_with_pods: {sorted(processed_entities - nodes_with_pods)}")
                
                # Assign all nodes with pods to this cluster (including pod-only nodes)
                cluster_id_value = None
                for _, row in recent_df.iterrows():
                    if row.get(label):
                        cluster_id_value = str(row.get(label))
                        break
                
                if cluster_id_value:
                    # Assign all nodes with pods to this cluster (even if they weren't in this dataframe)
                    # These are the authoritative hostnames from pod metrics instance labels
                    nodes_missing_from_df = nodes_with_pods - processed_entities
                    if nodes_missing_from_df:
                        if local_verbose_level >= 1:
                            print(f"[DEBUG] Assigning {len(nodes_missing_from_df)} pod-only nodes to cluster '{cluster_id_value}': {sorted(nodes_missing_from_df)}")
                        for node in nodes_missing_from_df:
                            cluster_map[node] = cluster_id_value
                    
                    # Now match host entities to pod hostnames (from instance labels)
                    # The pod instance labels are authoritative - match host entities to them
                    host_only_entities = processed_entities - nodes_with_pods
                    if host_only_entities:
                        if local_verbose_level >= 1:
                            print(f"[DEBUG] Matching host entities to pod hostnames (from instance labels): {sorted(host_only_entities)}")
                        
                        for host_entity in host_only_entities:
                            matched = False
                            
                            # First, try reverse DNS on ALL IPs to get the actual hostname
                            host_ips_to_try = set()
                            host_ip_reg = local_source_registry.get(host_entity) or local_canon_source_map.get(host_entity)
                            if host_ip_reg:
                                host_ips_to_try.add(host_ip_reg)
                            # Also get IPs from raw_instance
                            for df_check in [df_host_cpu, df_host_mem]:
                                if df_check.empty:
                                    continue
                                if 'timestamp' in df_check.columns:
                                    check_df = df_check.loc[df_check['timestamp'] >= start].copy()
                                else:
                                    check_df = df_check.copy()
                                if check_df.empty:
                                    continue
                                entity_col = 'entity' if 'entity' in check_df.columns else 'instance'
                                matching_rows = check_df[check_df[entity_col].apply(canonical_identity) == host_entity]
                                if not matching_rows.empty:
                                    for col in ['raw_instance', 'raw_entity', 'instance']:
                                        if col in matching_rows.columns:
                                            for val in matching_rows[col].dropna().unique():
                                                try:
                                                    ip = str(val).split(':')[0]
                                                    ipaddress.ip_address(ip)
                                                    host_ips_to_try.add(ip)
                                                except (ValueError, AttributeError):
                                                    pass
                            
                            # Try reverse DNS on each IP
                            for host_ip in host_ips_to_try:
                                try:
                                    reverse_hostname = socket.gethostbyaddr(host_ip)[0]
                                    reverse_short = reverse_hostname.split('.')[0].lower()
                                    reverse_canonical = canonical_identity(reverse_short)
                                    if reverse_canonical in nodes_with_pods:
                                        cluster_map[host_entity] = cluster_id_value
                                        nodes_with_pods.add(host_entity)
                                        matched = True
                                        if local_verbose_level >= 1:
                                            print(f"[DEBUG] Reverse DNS matched: {host_entity} (IP {host_ip}) -> {reverse_short} -> {reverse_canonical}")
                                        break
                                except (OSError, socket.herror):
                                    pass
                            
                            if matched:
                                break
                            
                            if matched:
                                continue
                            
                            # Try forward DNS resolution to get the actual hostname
                            try:
                                resolved_info = socket.gethostbyname_ex(host_entity)  # Returns (hostname, aliaslist, ipaddrlist)
                                resolved_hostname = resolved_info[0]
                                resolved_short = resolved_hostname.split('.')[0].lower()
                                resolved_canonical = canonical_identity(resolved_short)
                                if resolved_canonical in nodes_with_pods:
                                    cluster_map[host_entity] = cluster_id_value
                                    nodes_with_pods.add(host_entity)
                                    matched = True
                                    if local_verbose_level >= 1:
                                        print(f"[DEBUG] DNS resolved: {host_entity} -> {resolved_short} -> {resolved_canonical}")
                                    break
                            except (OSError, socket.gaierror):
                                pass
                            
                            if matched:
                                continue
                            
                            # Try alias matching - check if host_entity or its aliases match any pod hostname
                            host_aliases = set([host_entity])
                            if host_entity in local_instance_alias_map:
                                host_aliases.add(local_instance_alias_map[host_entity])
                            # Also check reverse: if any pod hostname maps to this host entity
                            for pod_hostname, alias_target in local_instance_alias_map.items():
                                if alias_target == host_entity or canonical_identity(alias_target) == host_entity:
                                    host_aliases.add(pod_hostname)
                            
                            # Check if any alias matches a pod hostname
                            for alias in host_aliases:
                                alias_canonical = canonical_identity(alias)
                                if alias_canonical in nodes_with_pods:
                                    cluster_map[host_entity] = cluster_id_value
                                    nodes_with_pods.add(host_entity)
                                    matched = True
                                    if local_verbose_level >= 1:
                                        print(f"[DEBUG] Alias matched: {host_entity} (via alias {alias}) -> {alias_canonical}")
                                    break
                            
                            if matched:
                                continue
                            
                            # Pattern matching removed: If metrics don't return worker01/02/03 names,
                            # we shouldn't create them via DNS and then try to match them.
                            # Instead, we rely on IP-based matching and pod instance labels below.
                            
                            # If not matched, try IP-based matching
                            # Extract ALL IPs from raw_instance for both host and pod entities
                            if not matched:
                                # Get host IPs from multiple sources
                                host_ips = set()
                                host_ip_reg = local_source_registry.get(host_entity) or local_canon_source_map.get(host_entity)
                                if host_ip_reg:
                                    host_ips.add(host_ip_reg)
                                
                                # Extract IPs from raw_instance in host dataframes
                                for df_check in [df_host_cpu, df_host_mem]:
                                    if df_check.empty:
                                        continue
                                    if 'timestamp' in df_check.columns:
                                        check_df = df_check.loc[df_check['timestamp'] >= start].copy()
                                    else:
                                        check_df = df_check.copy()
                                    if check_df.empty:
                                        continue
                                    entity_col = 'entity' if 'entity' in check_df.columns else 'instance'
                                    matching_rows = check_df[check_df[entity_col].apply(canonical_identity) == host_entity]
                                    if not matching_rows.empty:
                                        # Extract from raw_instance column - get ALL unique values
                                        if 'raw_instance' in matching_rows.columns:
                                            raw_instances = matching_rows['raw_instance'].dropna().unique()
                                            if local_verbose_level >= 1 and host_entity == 'pi':
                                                print(f"[DEBUG] Found {len(raw_instances)} raw_instance values for {host_entity}: {list(raw_instances)}")
                                            for raw_inst in raw_instances:
                                                try:
                                                    raw_ip = str(raw_inst).split(':')[0]
                                                    ipaddress.ip_address(raw_ip)  # Validate it's an IP
                                                    host_ips.add(raw_ip)
                                                except (ValueError, AttributeError):
                                                    pass
                                        # Also try raw_entity column
                                        if 'raw_entity' in matching_rows.columns:
                                            for raw_ent in matching_rows['raw_entity'].dropna().unique():
                                                try:
                                                    raw_ip = str(raw_ent).split(':')[0]
                                                    ipaddress.ip_address(raw_ip)
                                                    host_ips.add(raw_ip)
                                                except (ValueError, AttributeError):
                                                    pass
                                        # Also check if instance column has IPs
                                        if 'instance' in matching_rows.columns:
                                            for inst in matching_rows['instance'].dropna().unique():
                                                try:
                                                    inst_ip = str(inst).split(':')[0]
                                                    ipaddress.ip_address(inst_ip)
                                                    host_ips.add(inst_ip)
                                                except (ValueError, AttributeError):
                                                    pass
                                
                                if local_verbose_level >= 1:
                                    print(f"[DEBUG] Checking IPs for {host_entity}: {sorted(host_ips)}")
                                
                                if host_ips:
                                    for pod_entity in nodes_with_pods:
                                        # Get pod IPs from multiple sources
                                        pod_ips = set()
                                        pod_ip_reg = local_source_registry.get(pod_entity) or local_canon_source_map.get(pod_entity)
                                        if pod_ip_reg:
                                            pod_ips.add(pod_ip_reg)
                                        
                                        # Extract IP from raw_instance
                                        pod_raw = nodes_with_pods_raw.get(pod_entity)
                                        if pod_raw:
                                            try:
                                                pod_raw_str = str(pod_raw)
                                                if ':' in pod_raw_str:
                                                    pod_ip_candidate = pod_raw_str.split(':')[0]
                                                    ipaddress.ip_address(pod_ip_candidate)
                                                    pod_ips.add(pod_ip_candidate)
                                            except (ValueError, AttributeError):
                                                pass
                                        
                                        # Also extract from pod dataframes
                                        # For pod entities, the 'instance' column contains the hostname
                                        # We need to find that hostname in host dataframes to get its IP
                                        pod_hostname = nodes_with_pods_raw.get(pod_entity)
                                        if pod_hostname:
                                            # Try to find this hostname in host dataframes to get its IP
                                            for df_check in [df_host_cpu, df_host_mem]:
                                                if df_check.empty:
                                                    continue
                                                if 'timestamp' in df_check.columns:
                                                    check_df = df_check.loc[df_check['timestamp'] >= start].copy()
                                                else:
                                                    check_df = df_check.copy()
                                                if check_df.empty:
                                                    continue
                                                entity_col = 'entity' if 'entity' in check_df.columns else 'instance'
                                                # Match by canonical identity
                                                pod_hostname_canonical = canonical_identity(pod_hostname)
                                                matching_rows = check_df[check_df[entity_col].apply(canonical_identity) == pod_hostname_canonical]
                                                if not matching_rows.empty:
                                                    # Extract IPs from this host's raw_instance
                                                    if 'raw_instance' in matching_rows.columns:
                                                        for raw_inst in matching_rows['raw_instance'].dropna().unique():
                                                            try:
                                                                raw_ip = str(raw_inst).split(':')[0]
                                                                ipaddress.ip_address(raw_ip)
                                                                pod_ips.add(raw_ip)
                                                            except (ValueError, AttributeError):
                                                                pass
                                                    if 'raw_entity' in matching_rows.columns:
                                                        for raw_ent in matching_rows['raw_entity'].dropna().unique():
                                                            try:
                                                                raw_ip = str(raw_ent).split(':')[0]
                                                                ipaddress.ip_address(raw_ip)
                                                                pod_ips.add(raw_ip)
                                                            except (ValueError, AttributeError):
                                                                pass
                                                    if 'instance' in matching_rows.columns:
                                                        for inst in matching_rows['instance'].dropna().unique():
                                                            try:
                                                                inst_ip = str(inst).split(':')[0]
                                                                ipaddress.ip_address(inst_ip)
                                                                pod_ips.add(inst_ip)
                                                            except (ValueError, AttributeError):
                                                                pass
                                        
                                        if local_verbose_level >= 1:
                                            print(f"[DEBUG]   Comparing with {pod_entity}: {sorted(pod_ips)}")
                                        
                                        # Match if ANY IP overlaps - if there's any common IP, they're the same node
                                        matching_ips = host_ips.intersection(pod_ips)
                                        if matching_ips:
                                            cluster_map[host_entity] = cluster_id_value
                                            nodes_with_pods.add(host_entity)
                                            matched = True
                                            if local_verbose_level >= 1:
                                                print(f"[DEBUG] IP matched: {host_entity} ({sorted(matching_ips)}) -> {pod_entity} ({sorted(pod_ips)})")
                                            break
                                
                                # If still not matched and we have raw_instance, try to extract IP from it
                                if not matched:
                                    # Try to find the raw instance value for this entity
                                    for df_check in [df_host_cpu, df_host_mem]:
                                        if df_check.empty:
                                            continue
                                        if 'timestamp' in df_check.columns:
                                            check_df = df_check.loc[df_check['timestamp'] >= start].copy()
                                        else:
                                            check_df = df_check.copy()
                                        if check_df.empty:
                                            continue
                                        # Find rows with this entity
                                        entity_col = 'entity' if 'entity' in check_df.columns else 'instance'
                                        matching_rows = check_df[check_df[entity_col].apply(canonical_identity) == host_entity]
                                        if not matching_rows.empty and 'raw_instance' in matching_rows.columns:
                                            raw_inst = matching_rows['raw_instance'].iloc[0]
                                            if raw_inst:
                                                # Extract IP from raw_instance (format: "IP:PORT", e.g., "192.168.1.100:9100")
                                                try:
                                                    raw_ip = str(raw_inst).split(':')[0]
                                                    ipaddress.ip_address(raw_ip)  # Validate it's an IP
                                                    # Now check if any pod entity has this IP
                                                    for pod_entity in nodes_with_pods:
                                                        pod_raw = nodes_with_pods_raw.get(pod_entity)
                                                        if pod_raw:
                                                            pod_raw_ip = str(pod_raw).split(':')[0] if ':' in str(pod_raw) else str(pod_raw)
                                                            try:
                                                                ipaddress.ip_address(pod_raw_ip)
                                                                if pod_raw_ip == raw_ip:
                                                                    cluster_map[host_entity] = cluster_id_value
                                                                    nodes_with_pods.add(host_entity)
                                                                    matched = True
                                                                    if local_verbose_level >= 1:
                                                                        print(f"[DEBUG] Raw IP matched: {host_entity} ({raw_ip}) -> {pod_entity} ({pod_raw_ip})")
                                                                    break
                                                            except ValueError:
                                                                pass
                                                    if matched:
                                                        break
                                                except (ValueError, AttributeError):
                                                    pass
                    
                    # Final fallback: if we have unmatched host entities, try to match them to pod entities
                    # that are already assigned to the cluster (pod-only nodes)
                    if host_only_entities:
                        unmatched_host = [e for e in host_only_entities if e not in cluster_map or cluster_map.get(e) == 'standalone']
                        # Get pod entities that are assigned to this cluster but not in host dataframes
                        pod_only_in_cluster = [e for e in nodes_with_pods if e not in processed_entities and cluster_map.get(e) == cluster_id_value]
                        if len(unmatched_host) > 0 and len(pod_only_in_cluster) > 0:
                            if local_verbose_level >= 1:
                                print(f"[DEBUG] Fallback: Attempting to match {len(unmatched_host)} unmatched host entities to {len(pod_only_in_cluster)} pod-only entities")
                            
                            # For each pod-only node, try to get its IP by looking it up in host dataframes
                            # Then match unmatched hosts to pod-only nodes by IP or DNS
                            for pod_hostname in pod_only_in_cluster:
                                pod_ips = set()
                                # Try to find this pod hostname in host dataframes to get its IP
                                for df_check in [df_host_cpu, df_host_mem]:
                                    if df_check.empty:
                                        continue
                                    if 'timestamp' in df_check.columns:
                                        check_df = df_check.loc[df_check['timestamp'] >= start].copy()
                                    else:
                                        check_df = df_check.copy()
                                    if check_df.empty:
                                        continue
                                    entity_col = 'entity' if 'entity' in check_df.columns else 'instance'
                                    pod_canonical = canonical_identity(pod_hostname)
                                    matching_rows = check_df[check_df[entity_col].apply(canonical_identity) == pod_canonical]
                                    if not matching_rows.empty:
                                        # Extract IPs
                                        for col in ['raw_instance', 'raw_entity', 'instance']:
                                            if col in matching_rows.columns:
                                                for val in matching_rows[col].dropna().unique():
                                                    try:
                                                        ip = str(val).split(':')[0]
                                                        ipaddress.ip_address(ip)
                                                        pod_ips.add(ip)
                                                    except (ValueError, AttributeError):
                                                        pass
                                
                                # Also try DNS lookup for pod hostname to get ALL its IPs
                                try:
                                    pod_dns_info = socket.gethostbyname_ex(pod_hostname)
                                    # pod_dns_info[2] is the list of IP addresses
                                    for ip in pod_dns_info[2]:
                                        try:
                                            ipaddress.ip_address(ip)
                                            pod_ips.add(ip)
                                        except ValueError:
                                            pass
                                    # Also try reverse DNS on each IP to see if it matches any unmatched host
                                    for ip in pod_dns_info[2]:
                                        try:
                                            reverse_hostname = socket.gethostbyaddr(ip)[0]
                                            reverse_short = reverse_hostname.split('.')[0].lower()
                                            reverse_canonical = canonical_identity(reverse_short)
                                            # Check if this reverse DNS matches any unmatched host
                                            for host_e_check in unmatched_host:
                                                if reverse_canonical == canonical_identity(host_e_check):
                                                    cluster_map[host_e_check] = cluster_id_value
                                                    nodes_with_pods.add(host_e_check)
                                                    if local_verbose_level >= 1:
                                                        print(f"[DEBUG] Fallback reverse DNS matched: {host_e_check} <-> {pod_hostname} (via IP {ip} -> {reverse_short})")
                                                    break
                                        except (OSError, socket.herror):
                                            pass
                                except (OSError, socket.gaierror):
                                    pass
                                
                                # Now try to match unmatched hosts to this pod hostname
                                for host_e in unmatched_host:
                                    if host_e in cluster_map and cluster_map.get(host_e) != 'standalone':
                                        continue
                                    
                                    # Get host IPs
                                    host_ips = set()
                                    host_ip_reg = local_source_registry.get(host_e) or local_canon_source_map.get(host_e)
                                    if host_ip_reg:
                                        host_ips.add(host_ip_reg)
                                    # Extract from host dataframes
                                    for df_check in [df_host_cpu, df_host_mem]:
                                        if df_check.empty:
                                            continue
                                        if 'timestamp' in df_check.columns:
                                            check_df = df_check.loc[df_check['timestamp'] >= start].copy()
                                        else:
                                            check_df = df_check.copy()
                                        if check_df.empty:
                                            continue
                                        entity_col = 'entity' if 'entity' in check_df.columns else 'instance'
                                        matching_rows = check_df[check_df[entity_col].apply(canonical_identity) == host_e]
                                        if not matching_rows.empty:
                                            for col in ['raw_instance', 'raw_entity', 'instance']:
                                                if col in matching_rows.columns:
                                                    for val in matching_rows[col].dropna().unique():
                                                        try:
                                                            ip = str(val).split(':')[0]
                                                            ipaddress.ip_address(ip)
                                                            host_ips.add(ip)
                                                        except (ValueError, AttributeError):
                                                            pass
                                    
                                    # Match if any IP overlaps (excluding LB IPs if we have other IPs)
                                    matching_ips = host_ips.intersection(pod_ips)
                                    if matching_ips:
                                        cluster_map[host_e] = cluster_id_value
                                        nodes_with_pods.add(host_e)
                                        if local_verbose_level >= 1:
                                            print(f"[DEBUG] Fallback IP matched: {host_e} ({sorted(matching_ips)}) -> {pod_hostname} ({sorted(pod_ips)})")
                                        break
                                
                            # Final fallback: try reverse DNS on host IPs to match pod hostnames
                            for host_e in unmatched_host:
                                if host_e in cluster_map and cluster_map.get(host_e) != 'standalone':
                                    continue
                                
                                # Get all IPs for this host
                                host_ips_to_check = set()
                                host_ip_reg = local_source_registry.get(host_e) or local_canon_source_map.get(host_e)
                                if host_ip_reg:
                                    host_ips_to_check.add(host_ip_reg)
                                # Extract from host dataframes
                                for df_check in [df_host_cpu, df_host_mem]:
                                    if df_check.empty:
                                        continue
                                    if 'timestamp' in df_check.columns:
                                        check_df = df_check.loc[df_check['timestamp'] >= start].copy()
                                    else:
                                        check_df = df_check.copy()
                                    if check_df.empty:
                                        continue
                                    entity_col = 'entity' if 'entity' in check_df.columns else 'instance'
                                    matching_rows = check_df[check_df[entity_col].apply(canonical_identity) == host_e]
                                    if not matching_rows.empty:
                                        for col in ['raw_instance', 'raw_entity', 'instance']:
                                            if col in matching_rows.columns:
                                                for val in matching_rows[col].dropna().unique():
                                                    try:
                                                        ip = str(val).split(':')[0]
                                                        ipaddress.ip_address(ip)
                                                        host_ips_to_check.add(ip)
                                                    except (ValueError, AttributeError):
                                                        pass
                                
                                # Try reverse DNS on each IP to see if it resolves to any pod hostname
                                for host_ip in host_ips_to_check:
                                    try:
                                        reverse_hostname = socket.gethostbyaddr(host_ip)[0]
                                        reverse_short = reverse_hostname.split('.')[0].lower()
                                        reverse_canonical = canonical_identity(reverse_short)
                                        # Check if this matches any pod-only node
                                        if reverse_canonical in pod_only_in_cluster:
                                            cluster_map[host_e] = cluster_id_value
                                            nodes_with_pods.add(host_e)
                                            if local_verbose_level >= 1:
                                                print(f"[DEBUG] Fallback reverse DNS matched: {host_e} (IP {host_ip}) -> {reverse_short} -> {reverse_canonical}")
                                            break
                                    except (OSError, socket.herror):
                                        pass
                                
                                if host_e in cluster_map and cluster_map.get(host_e) == cluster_id_value:
                                    break
                            
                            # Final fallback: if exactly 1 unmatched host and 1 pod-only node, match them
                            unmatched_after_dns = [e for e in unmatched_host if e not in cluster_map or cluster_map.get(e) == 'standalone']
                            pod_only_remaining = [e for e in pod_only_in_cluster if e not in [cluster_map.get(h) for h in unmatched_host if h in cluster_map]]
                            
                            if len(unmatched_after_dns) == 1 and len(pod_only_remaining) == 1:
                                host_e = unmatched_after_dns[0]
                                pod_e = pod_only_remaining[0]
                                # Only match if host has cluster label (meaning it's supposed to be in cluster)
                                if host_e not in cluster_map or cluster_map.get(host_e) == 'standalone':
                                    cluster_map[host_e] = cluster_id_value
                                    nodes_with_pods.add(host_e)
                                    if local_verbose_level >= 1:
                                        print(f"[DEBUG] Fallback 1:1 matched: {host_e} -> {pod_e} (both have cluster label)")
                                    break
                            
                            # Ultimate fallback: if host has cluster label and there are pod-only nodes, match it
                            # This handles cases where all other matching methods fail but the host is definitely in the cluster
                            unmatched_final = [e for e in unmatched_host if e not in cluster_map or cluster_map.get(e) == 'standalone']
                            # Recalculate pod_only_in_cluster to exclude nodes that were just matched
                            # A pod-only node should only be in this list if:
                            # 1. It's in nodes_with_pods (has pods)
                            # 2. It's not in processed_entities (no host metrics) - this is the key: pod-only nodes
                            # 3. It's assigned to this cluster
                            # 4. It's NOT already matched to a HOST entity (i.e., no host entity from processed_entities that matches it)
                            pod_only_candidates = [e for e in nodes_with_pods if e not in processed_entities and cluster_map.get(e) == cluster_id_value]
                            # Filter out pod-only nodes that are already matched to HOST entities (not pod-only nodes)
                            pod_only_remaining_final = []
                            for pod_candidate in pod_only_candidates:
                                pod_canonical = canonical_identity(pod_candidate)
                                is_matched = False
                                # Check if any HOST entity (from processed_entities, not pod-only) in cluster_map matches this pod node
                                for host_entity in cluster_map:
                                    # Only check host entities (those in processed_entities), not pod-only nodes
                                    if (cluster_map.get(host_entity) == cluster_id_value and 
                                        host_entity != pod_candidate and 
                                        host_entity in processed_entities):
                                        host_canonical = canonical_identity(host_entity)
                                        # Direct match
                                        if host_canonical == pod_canonical:
                                            is_matched = True
                                            break
                                if not is_matched:
                                    pod_only_remaining_final.append(pod_candidate)
                            
                            if local_verbose_level >= 1:
                                print(f"[DEBUG] Ultimate fallback check: {len(unmatched_final)} unmatched hosts, {len(pod_only_remaining_final)} pod-only nodes remaining")
                                if unmatched_final:
                                    print(f"[DEBUG]   Unmatched hosts: {unmatched_final}")
                                if pod_only_remaining_final:
                                    print(f"[DEBUG]   Pod-only nodes remaining: {pod_only_remaining_final}")
                            
                            if unmatched_final and pod_only_remaining_final:
                                # Find which pod-only nodes are already matched to host entities (to avoid double-matching)
                                # A pod-only node is "matched" if a host entity with the same canonical identity exists in cluster_map
                                matched_pod_nodes = set()
                                # Only check HOST entities (from processed_entities), not pod-only nodes
                                for host_entity in cluster_map:
                                    if (cluster_map.get(host_entity) == cluster_id_value and 
                                        host_entity in processed_entities):  # Only host entities, not pod-only
                                        host_canonical = canonical_identity(host_entity)
                                        for pod_node in pod_only_remaining_final:
                                            pod_canonical = canonical_identity(pod_node)
                                            # Direct canonical match
                                            if host_canonical == pod_canonical:
                                                matched_pod_nodes.add(pod_node)
                                                if local_verbose_level >= 1:
                                                    print(f"[DEBUG]   Direct match: {host_entity} ({host_canonical}) == {pod_node} ({pod_canonical})")
                                            # Pattern matching removed: We match based on what metrics actually return,
                                            # not on DNS-derived names that may not exist in the metrics.
                                
                                # Only match to pod-only nodes that aren't already matched
                                remaining_pod_only = [p for p in pod_only_remaining_final if p not in matched_pod_nodes]
                                
                                if local_verbose_level >= 1:
                                    print(f"[DEBUG]   Already matched pod nodes: {matched_pod_nodes}")
                                    print(f"[DEBUG]   Remaining pod-only nodes for matching: {remaining_pod_only}")
                                
                                # Match unmatched hosts to remaining pod-only nodes
                                for host_e in unmatched_final:
                                    if remaining_pod_only:
                                        # Match to the first remaining pod-only node
                                        pod_match = remaining_pod_only[0]
                                        # Use the pod_match as the canonical identity to avoid double-counting
                                        # Create alias to prevent double-counting
                                        pod_match_canonical = canonical_identity(pod_match)
                                        cluster_map[host_e] = cluster_id_value
                                        # Also map host_e to pod_match_canonical in alias map for deduplication
                                        local_instance_alias_map[canonical_identity(host_e)] = pod_match_canonical
                                        nodes_with_pods.add(host_e)
                                        matched_pod_nodes.add(pod_match)
                                        remaining_pod_only.remove(pod_match)
                                        if local_verbose_level >= 1:
                                            print(f"[DEBUG] Ultimate fallback matched: {host_e} -> {pod_match} (host has cluster label, alias created)")
                                    else:
                                        # No remaining pod-only nodes, can't match
                                        if local_verbose_level >= 1:
                                            print(f"[DEBUG] Ultimate fallback: No remaining pod-only nodes to match {host_e}")
                                        break
                
                break
        if cluster_labels_found:
            break
    
    # Step 2: If no explicit cluster labels, try to query kube_pod_info and kube_node_info for cluster identification
    if not cluster_labels_found:
        try:
            now_ts = int(pd.Timestamp.now().timestamp())
            start_ts = int((pd.Timestamp.now() - pd.Timedelta(hours=lookback_hours)).timestamp())
            
            # First try kube_pod_info - it has pod-to-node mapping and may have cluster labels
            kube_pod_query = 'kube_pod_info'
            kube_pod_df = fetch_victoriametrics_metrics(
                query=kube_pod_query,
                start=start_ts,
                end=now_ts,
                step="60s"
            )
            
            if not kube_pod_df.empty:
                # Check for cluster labels in kube_pod_info
                cluster_label_candidates = ['cluster', 'cluster_id', 'cluster_name', 'cluster_label',
                                           'kubernetes_cluster', 'k8s_cluster', 'label_cluster']
                for label in cluster_label_candidates:
                    if label in kube_pod_df.columns:
                        cluster_labels_found = True
                        # Map nodes to their cluster via pod-to-node mapping
                        # Only assign nodes that have pods (nodes_with_pods set)
                        for _, row in kube_pod_df.iterrows():
                            node_entity = row.get('node') or row.get('instance')
                            cluster_id = row.get(label)
                            if node_entity and cluster_id:
                                node_entity = canonical_identity(node_entity)
                                # Only assign to cluster if node has pods (check canonicalized identity)
                                if node_entity in nodes_with_pods:
                                    cluster_map[node_entity] = str(cluster_id)
                        if cluster_labels_found:
                            break
                
                # If no cluster label but we have pod info, infer clusters by grouping nodes that share pods
                # Nodes in the same cluster typically share system pods (kube-system namespace)
                if not cluster_labels_found and 'node' in kube_pod_df.columns:
                    # Build node-to-pods mapping
                    node_to_pods = {}
                    for _, row in kube_pod_df.iterrows():
                        node = row.get('node')
                        pod = row.get('pod') or row.get('name')
                        namespace = row.get('namespace', '')
                        if node and pod:
                            node_normalized = canonical_identity(node)
                            if node_normalized not in node_to_pods:
                                node_to_pods[node_normalized] = {'pods': set(), 'namespaces': set()}
                            node_to_pods[node_normalized]['pods'].add(str(pod))
                            if namespace:
                                node_to_pods[node_normalized]['namespaces'].add(str(namespace))
                    
                    if len(node_to_pods) > 0:
                        # Group nodes into clusters based on pod sharing
                        # Strategy: Nodes that share pods (especially kube-system namespace pods) are in the same cluster
                        cluster_groups = {}  # cluster_id -> set of nodes
                        cluster_counter = 0
                        
                        # First, identify nodes with kube-system namespace - strongest indicator of cluster membership
                        # Nodes in the same cluster will have pods in kube-system namespace
                        nodes_with_kube_system = {}
                        for node, data in node_to_pods.items():
                            if 'kube-system' in data['namespaces']:
                                nodes_with_kube_system[node] = data
                        
                        # Group nodes by shared kube-system namespace (strongest signal)
                        # If nodes both have kube-system pods, they're in the same cluster
                        for node, data in nodes_with_kube_system.items():
                            assigned = False
                            for cluster_id, cluster_nodes in cluster_groups.items():
                                # Check if any node in this cluster also has kube-system namespace
                                for cluster_node in cluster_nodes:
                                    if cluster_node in nodes_with_kube_system:
                                        # Both have kube-system namespace - same cluster
                                        cluster_groups[cluster_id].add(node)
                                        cluster_map[node] = cluster_id
                                        assigned = True
                                        break
                                if assigned:
                                    break
                            
                            if not assigned:
                                # Create new cluster
                                cluster_id = f"inferred_cluster_{cluster_counter}"
                                cluster_counter += 1
                                cluster_groups[cluster_id] = {node}
                                cluster_map[node] = cluster_id
                        
                        # Now handle nodes without system pods - group by general pod sharing
                        for node, data in node_to_pods.items():
                            if node in cluster_map:  # Already assigned
                                continue
                            
                            assigned = False
                            # Try to find a cluster where nodes share at least some pods
                            for cluster_id, cluster_nodes in cluster_groups.items():
                                for cluster_node in cluster_nodes:
                                    if cluster_node in node_to_pods:
                                        shared = data['pods'] & node_to_pods[cluster_node]['pods']
                                        # If they share at least 2 pods or 10% of pods, likely same cluster
                                        min_shared = max(2, min(len(data['pods']), len(node_to_pods[cluster_node]['pods'])) * 0.1)
                                        if len(shared) >= min_shared:
                                            cluster_groups[cluster_id].add(node)
                                            cluster_map[node] = cluster_id
                                            assigned = True
                                            break
                                if assigned:
                                    break
                            
                            if not assigned:
                                # Create new cluster for isolated nodes
                                cluster_id = f"inferred_cluster_{cluster_counter}"
                                cluster_counter += 1
                                cluster_groups[cluster_id] = {node}
                                cluster_map[node] = cluster_id
                        
                        if cluster_map:
                            cluster_labels_found = True  # Mark as found so we don't override
            
            # If still no cluster found, try kube_node_info
            if not cluster_labels_found:
                kube_node_query = 'kube_node_info'
                kube_node_df = fetch_victoriametrics_metrics(
                    query=kube_node_query,
                    start=start_ts,
                    end=now_ts,
                    step="60s"
                )
                if not kube_node_df.empty:
                    cluster_label_candidates = ['cluster', 'cluster_id', 'cluster_name', 'cluster_label',
                                               'kubernetes_cluster', 'k8s_cluster', 'label_cluster']
                    for label in cluster_label_candidates:
                        if label in kube_node_df.columns:
                            cluster_labels_found = True
                            for _, row in kube_node_df.iterrows():
                                node_entity = row.get('node') or row.get('instance')
                                cluster_id = row.get(label)
                                if node_entity and cluster_id:
                                    node_entity = canonical_identity(node_entity)
                                    # Only assign to cluster if node has pods (check canonicalized identity)
                                    if node_entity in nodes_with_pods:
                                        cluster_map[node_entity] = str(cluster_id)
                            if cluster_labels_found:
                                break
        except Exception as e:
            log_verbose(f"Failed to query kube_pod_info/kube_node_info for cluster identification: {e}", level=2)
    
    # Step 3: If still no cluster labels found, group all nodes with pods into a single inferred cluster
    # This is the safest default: if we can't determine clusters explicitly, assume all K8s nodes are in one cluster
    # Only split into multiple clusters if we have explicit evidence (labels) that they're different
    if not cluster_labels_found:
        # Get all nodes that have pod metrics (these are Kubernetes nodes)
        # Use canonical_identity to normalize both hostnames and IPs for proper matching
        nodes_with_pods = set()
        if not df_pod_cpu.empty or not df_pod_mem.empty:
            for df in [df_pod_cpu, df_pod_mem]:
                if df.empty:
                    continue
                recent_df = df[df['timestamp'] >= start] if 'timestamp' in df.columns else df
                entity_col = 'entity' if 'entity' in recent_df.columns else 'instance'
                # Canonicalize all pod entities to ensure proper matching with host entities
                for entity in recent_df[entity_col].unique():
                    nodes_with_pods.add(canonical_identity(entity))
        
        # If we have nodes with pods but no explicit cluster labels, put them all in one inferred cluster
        # This is better than creating separate clusters per node - we assume they're all in the same cluster
        # until we have explicit evidence (labels) that they're different
        if nodes_with_pods:
            for node in nodes_with_pods:
                node_normalized = canonical_identity(node)
                if node_normalized not in cluster_map:
                    # All nodes with pods go into a single inferred cluster when we can't determine clusters
                    # Use 'inferred_cluster_0' to indicate this is an inferred cluster (not unknown)
                    cluster_map[node_normalized] = 'inferred_cluster_0'
    
    # Step 4: Mark nodes without pod metrics as standalone (not in any Kubernetes cluster)
    all_host_entities = set()
    for df in [df_host_cpu, df_host_mem]:
        if df.empty:
            continue
        recent_df = df[df['timestamp'] >= start] if 'timestamp' in df.columns else df
        entity_col = 'entity' if 'entity' in recent_df.columns else 'instance'
        all_host_entities.update(recent_df[entity_col].unique())
    
    standalone_nodes = []
    cluster_nodes = []
    for entity in all_host_entities:
        entity_normalized = canonical_identity(entity)
        if entity_normalized not in cluster_map:
            # No pods = standalone (not a Kubernetes cluster node)
            cluster_map[entity_normalized] = 'standalone'
            standalone_nodes.append((entity, entity_normalized))
        else:
            cluster_nodes.append((entity, entity_normalized, cluster_map[entity_normalized]))
    
    # Verbose logging: cluster identification details
    if local_verbose_level >= 1:
        print(f"\n[DEBUG] Final cluster_map: {dict(sorted(cluster_map.items()))}")
        print(f"[DEBUG] Nodes assigned to clusters: {cluster_nodes}")
        print(f"[DEBUG] Standalone nodes (no pods or not matched): {standalone_nodes}")
        print(f"[DEBUG] Total nodes in cluster_map: {len(cluster_map)}")
    
    return cluster_map


def group_entities_by_cluster(df_host_cpu, df_pod_cpu, cluster_map):
    """
    Group entities by cluster ID, handling aliases and deduplication.
    
    Shared utility function to avoid duplication between training and forecast modes.
    
    Args:
        df_host_cpu: DataFrame with host CPU metrics (must have 'entity' or 'instance' column)
        df_pod_cpu: DataFrame with pod CPU metrics (must have 'entity' or 'instance' column)
        cluster_map: Dictionary mapping entity -> cluster_id (from identify_clusters)
    
    Returns:
        Tuple of (k8s_clusters, standalone_entities, unknown_cluster_entities)
        - k8s_clusters: dict of cluster_id -> set of entities
        - standalone_entities: set of standalone entity names
        - unknown_cluster_entities: set of unknown cluster entity names
    """
    from core.identity_cache import get_identity_cache
    from core.utils import canonical_identity
    
    cache = get_identity_cache()
    
    def get_entity_set(df):
        if df.empty:
            return set()
        entity_col = 'entity' if 'entity' in df.columns else 'instance'
        return set(df[entity_col].unique())
    
    host_entities = get_entity_set(df_host_cpu)
    pod_entities = get_entity_set(df_pod_cpu)
    all_entities = host_entities | pod_entities
    
    entities_by_cluster = {}
    added_canonical = set()
    
    for entity in all_entities:
        entity_normalized = canonical_identity(entity)
        alias_target = cache.get_instance_alias(entity_normalized)
        
        if alias_target:
            alias_target_canonical = canonical_identity(alias_target)
            if alias_target_canonical in added_canonical:
                continue
            entity_normalized = alias_target_canonical
        
        if entity_normalized in added_canonical:
            continue
        
        cluster_id = cluster_map.get(entity_normalized, 'standalone')
        if entity_normalized not in cluster_map:
            # Check aliases
            alias_map = cache.get_instance_alias_map()
            for alias_key, alias_val in alias_map.items():
                if canonical_identity(alias_val) == entity_normalized:
                    if alias_key in cluster_map:
                        cluster_id = cluster_map[alias_key]
                        break
                    alias_key_canon = canonical_identity(alias_key)
                    if alias_key_canon in cluster_map:
                        cluster_id = cluster_map[alias_key_canon]
                        break
        
        if cluster_id not in entities_by_cluster:
            entities_by_cluster[cluster_id] = set()
        entities_by_cluster[cluster_id].add(entity_normalized)
        added_canonical.add(entity_normalized)
    
    # Separate Kubernetes clusters from standalone
    k8s_clusters = {cid: ents for cid, ents in entities_by_cluster.items() 
                    if cid != 'standalone' and not cid.startswith('unknown_cluster')}
    standalone_entities = entities_by_cluster.get('standalone', set())
    unknown_cluster_entities = entities_by_cluster.get('unknown_cluster', set())
    
    return k8s_clusters, standalone_entities, unknown_cluster_entities


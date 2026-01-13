# Metrics.py Modularization Plan
## Comprehensive Analysis & Extraction Strategy

**Current State**: `metrics.py` = **7,205 lines**, **72 functions/classes**  
**Target**: Reduce to **~2,000-3,000 lines** (orchestration only)  
**Goal**: Extract **~4,000-5,000 lines** into modular components

**Last Updated**: 2025-01-05

---

## 📊 Current State Analysis

### Function Categories (by line count estimate)

1. **CONFIG** (~200 lines): Environment variables, paths, CPU detection
2. **DATA_FETCHING** (~500 lines): VictoriaMetrics queries, data preprocessing
3. **IDENTITY** (~400 lines): Canonical identity, DNS aliases, entity resolution
4. **OUTPUT** (~300 lines): Formatting, logging, printing helpers
5. **CLI** (~200 lines): Argument parsing, plot argument parsing
6. **STORAGE** (~150 lines): Manifest loading/saving, model persistence
7. **MODELS** (~3,500 lines): **LARGEST** - All model processing functions
8. **SLI_SLO** (~400 lines): SLI/SLO calculations and tracking
9. **ALERTS** (~200 lines): Webhook dispatch, Pushgateway, alert summarization
10. **ANOMALY** (~200 lines): Golden anomaly detection
11. **ANALYSIS** (~300 lines): Feature extraction, instance role summarization
12. **OTHER** (~1,655 lines): Main execution flow, training mode orchestration

---

## 🎯 Extraction Plan by Priority

### **PRIORITY 1: High-Impact, Low-Risk** (Extract First)
*These are self-contained, well-defined modules with clear boundaries*

#### 1.1 **`core/config.py`** - Configuration Management
**Lines**: ~200  
**Functions to Extract**:
- `get_env_value()`
- `get_model_dir()`
- `get_forecast_plots_dir()`
- `get_model_path()`
- `get_cpu_limit_from_cgroups()`
- `get_effective_cpu_count()`
- `print_cpu_info()`
- All `*_PATH`, `*_DIR`, `*_MIN`, `*_FRACTION` constants

**Benefits**:
- ✅ Single source of truth for all configuration
- ✅ Easy to test and mock
- ✅ No dependencies on other metrics.py functions
- ✅ Can be imported by all modules

**Risk**: ⚠️ **LOW** - Pure configuration, no side effects

---

#### 1.2 **`core/data_fetcher.py`** - Data Fetching & Preprocessing
**Lines**: ~500  
**Functions to Extract**:
- `fetch_victoriametrics_metrics()`
- `calculate_adaptive_step()`
- `_extract_metric_name()`
- `fetch_and_preprocess_data()`

**Benefits**:
- ✅ Isolates all Prometheus/VictoriaMetrics interaction
- ✅ Can be tested independently
- ✅ Reduces coupling between metrics.py and data sources

**Risk**: ⚠️ **LOW** - Well-defined interface (query → DataFrame)

---

#### 1.3 **`core/identity_manager.py`** - Identity & Canonicalization
**Lines**: ~400  
**Functions to Extract**:
- `canonical_identity()`
- `canonical_node_label()`
- `register_source_identity()`
- `refresh_dynamic_aliases()`
- `augment_aliases_from_dns()`
- `recanonicalize_entities()`
- `infer_aliases_from_timeseries()`
- `_alias_candidates_from_query()`

**Note**: Should use `IdentityCache` singleton from `core/identity_cache.py`

**Benefits**:
- ✅ Centralizes all identity resolution logic
- ✅ Uses existing `IdentityCache` singleton
- ✅ Reduces duplication across processors

**Risk**: ⚠️ **LOW-MEDIUM** - Some functions may have dependencies, but mostly self-contained

---

#### 1.4 **`cli/arg_parser.py`** - CLI Argument Parsing
**Lines**: ~200  
**Functions to Extract**:
- `parse_cli_args()`
- `parse_plot_argument()`
- `parse_disk_retrain_targets()`
- `parse_io_net_retrain_targets()`

**Benefits**:
- ✅ Separates CLI concerns from business logic
- ✅ Easier to test argument parsing
- ✅ Can be reused by other CLI tools

**Risk**: ⚠️ **LOW** - Pure argument parsing, no business logic

---

#### 1.5 **`core/storage.py`** - Model Storage & Manifests
**Lines**: ~150  
**Functions to Extract**:
- `load_disk_manifest()`
- `save_disk_manifest()`
- `load_io_net_manifest()`
- `save_io_net_manifest()`
- `persist_model_metadata()`
- `build_disk_key()` (move to `core/utils.py` if not already there)
- `build_io_net_key()` (move to `core/utils.py` if not already there)

**Benefits**:
- ✅ Centralizes all storage operations
- ✅ Consistent manifest handling
- ✅ Easier to change storage backend later

**Risk**: ⚠️ **LOW** - Simple file I/O operations

---

### **PRIORITY 2: Medium-Impact, Medium-Risk** (Extract After Priority 1)

#### 2.1 **`core/output_formatter.py`** - Output Formatting
**Lines**: ~300  
**Functions to Extract**:
- `format_section_header()`
- `format_subsection_header()`
- `format_parallel_info()`
- `format_cluster_result()`
- `format_model_metrics()`
- `print_config_summary()`
- `sanitize_label()`
- `_get_plot_filename()`

**Benefits**:
- ✅ Consistent formatting across all output
- ✅ Easier to change output style
- ✅ Can be used by all modules

**Risk**: ⚠️ **LOW** - Pure formatting functions

---

#### 2.2 **`core/logging_utils.py`** - Logging & Verbosity
**Lines**: ~50  
**Functions to Extract**:
- `should_verbose()`
- `log_verbose()`
- `log_debug()`

**Note**: These are already simple wrappers, but centralizing them ensures consistency

**Benefits**:
- ✅ Single source of truth for logging
- ✅ Consistent verbosity levels across modules

**Risk**: ⚠️ **LOW** - Simple wrappers

---

#### 2.3 **`sli_slo/tracker.py`** - SLI/SLO Tracking
**Lines**: ~400  
**Functions to Extract**:
- `load_sli_slo_config()`
- `calculate_sli_value()`
- `calculate_slo_compliance()`
- `calculate_error_budget()`
- `track_sli_slo()`
- `format_sli_slo_report()`

**Benefits**:
- ✅ Isolates SLI/SLO logic (separate concern)
- ✅ Can be extended independently
- ✅ Easier to test

**Risk**: ⚠️ **MEDIUM** - May have dependencies on alert dataframes

---

#### 2.4 **`alerts/dispatcher.py`** - Alert Dispatch
**Lines**: ~200  
**Functions to Extract**:
- `summarize_alert_counts()`
- `post_alert_webhook()`
- `push_to_pushgateway()`
- `dispatch_alerts()`

**Benefits**:
- ✅ Separates alerting from model logic
- ✅ Can add new alert channels easily
- ✅ Easier to test alert formatting

**Risk**: ⚠️ **LOW-MEDIUM** - Depends on alert dataframes, but clear interface

---

### **PRIORITY 3: High-Impact, Higher-Risk** (Requires Careful Planning)

#### 3.1 **`anomaly/golden_detector.py`** - Golden Anomaly Detection
**Lines**: ~200  
**Functions to Extract**:
- `detect_golden_anomaly_signals()`
- `_fetch_io_network_data()` (if only used by anomaly detection)

**Note**: Already partially modularized in `anomaly/classifier.py`, but `detect_golden_anomaly_signals()` is still in metrics.py

**Benefits**:
- ✅ Completes anomaly module
- ✅ All anomaly detection in one place

**Risk**: ⚠️ **MEDIUM** - May have dependencies on data fetching

---

#### 3.2 **`core/feature_extractor.py`** - Feature Extraction
**Lines**: ~300  
**Functions to Extract**:
- `extract_instance_features()`
- `summarize_instance_roles()`
- `report_host_only_pressure()`

**Note**: Some overlap with `core/feature_engineering.py`, but these are instance-level features

**Benefits**:
- ✅ Centralizes feature extraction
- ✅ Can be reused by all model types

**Risk**: ⚠️ **MEDIUM** - May have dependencies on data structures

---

#### 3.3 **`models/unified_processor.py`** - Unified Correlated Model Processor
**Lines**: ~800  
**Functions to Extract**:
- `_process_single_node_unified_correlated_model()`

**Note**: This is a large function that should become a `UnifiedCorrelatedProcessor` class inheriting from `BaseProcessor`

**Benefits**:
- ✅ Completes processor pattern for all model types
- ✅ Consistent with `DiskProcessor` and `IONetworkCrisisProcessor`
- ✅ Can use parallel execution via orchestrator

**Risk**: ⚠️ **HIGH** - Large function, complex dependencies, needs careful refactoring

---

#### 3.4 **`models/host_pod_processor.py`** - Host/Pod Ensemble Processor
**Lines**: ~600  
**Functions to Extract**:
- `train_or_load_ensemble()` (already delegates to `training/ensemble_wrapper.py`, but wrapper logic is still in metrics.py)
- `load_cached_ensemble()`
- `generate_forecast_from_cached_model()` (duplicate function - needs cleanup)

**Note**: Should create `HostPodProcessor` class for consistency

**Benefits**:
- ✅ Completes processor pattern
- ✅ Consistent architecture across all model types

**Risk**: ⚠️ **HIGH** - Core functionality, many dependencies

---

### **PRIORITY 4: Large Functions, High Complexity** (Requires Incremental Refactoring)

#### 4.1 **`models/io_network_processor.py`** - Complete I/O Network Processing
**Lines**: ~1,500  
**Functions to Extract**:
- `predict_io_and_network_crisis_with_backtest()` (already uses `IONetworkCrisisProcessor`, but orchestration is in metrics.py)
- `predict_io_and_network_ensemble()` (orchestration function)
- `_process_single_node_io_crisis()` (legacy, should be removed once `IONetworkCrisisProcessor` is complete)
- `_process_single_node_io_ensemble()` (should be part of `IONetworkCrisisProcessor`)
- `format_anomaly_description()` (move to `visualization/` or keep in processor)

**Note**: `IONetworkCrisisProcessor` already exists but orchestration is still in metrics.py

**Benefits**:
- ✅ Completes I/O Network module
- ✅ All I/O Network logic in one place

**Risk**: ⚠️ **HIGH** - Complex orchestration, many dependencies

---

#### 4.2 **`cli/training_runner.py`** - Training Mode Orchestration
**Lines**: ~2,000  
**Functions to Extract**:
- Main `__main__` block training mode logic (lines ~6200-7200)
- Cluster processing logic
- Standalone/unknown cluster processing
- All the orchestration between data fetching and model training

**Note**: Similar to `cli/forecast_runner.py` but for training mode

**Benefits**:
- ✅ Separates training orchestration from metrics.py
- ✅ Consistent with forecast mode structure
- ✅ Easier to test training flow

**Risk**: ⚠️ **VERY HIGH** - Core execution flow, many interdependencies

---

## 📋 Extraction Checklist

### Phase 1: Foundation (Priority 1) - **~1,450 lines**
- [ ] Extract `core/config.py` (~200 lines)
- [ ] Extract `core/data_fetcher.py` (~500 lines)
- [ ] Extract `core/identity_manager.py` (~400 lines)
- [ ] Extract `cli/arg_parser.py` (~200 lines)
- [ ] Extract `core/storage.py` (~150 lines)

**Target Reduction**: 7,205 → **~5,755 lines** (-20%)

---

### Phase 2: Utilities (Priority 2) - **~950 lines**
- [ ] Extract `core/output_formatter.py` (~300 lines)
- [ ] Extract `core/logging_utils.py` (~50 lines)
- [ ] Extract `sli_slo/tracker.py` (~400 lines)
- [ ] Extract `alerts/dispatcher.py` (~200 lines)

**Target Reduction**: 5,755 → **~4,805 lines** (-33% total)

---

### Phase 3: Model Processors (Priority 3) - **~1,300 lines**
- [ ] Extract `anomaly/golden_detector.py` (~200 lines)
- [ ] Extract `core/feature_extractor.py` (~300 lines)
- [ ] Create `models/unified_processor.py` (~800 lines)

**Target Reduction**: 4,805 → **~3,505 lines** (-51% total)

---

### Phase 4: Core Orchestration (Priority 4) - **~1,500 lines**
- [ ] Complete `models/io_network_processor.py` extraction (~1,500 lines)
- [ ] Create `models/host_pod_processor.py` (~600 lines, but some already extracted)
- [ ] Extract `cli/training_runner.py` (~2,000 lines)

**Target Reduction**: 3,505 → **~2,000 lines** (-72% total)

---

## 🎯 Final Target Structure

After extraction, `metrics.py` should contain **ONLY**:

1. **Imports** (~100 lines)
2. **Module-level constants** (if not moved to config) (~50 lines)
3. **Main entry point** (`__main__` block) (~200 lines)
   - Parse CLI args (delegates to `cli/arg_parser.py`)
   - Call appropriate runner (`cli/training_runner.py` or `cli/forecast_runner.py`)
4. **Legacy compatibility shims** (temporary, for backward compatibility) (~100 lines)

**Total Target**: **~450 lines** (93% reduction)

---

## ⚠️ Risk Mitigation Strategy

### For Each Extraction:

1. **Create new module** with extracted functions
2. **Add imports** to metrics.py (backward compatible)
3. **Test** that existing functionality still works
4. **Gradually replace** direct calls with module imports
5. **Remove** old functions from metrics.py only after all tests pass

### Testing Strategy:

After each extraction:
```bash
# Test all modes
python3 metrics.py --training --parallel 4
python3 metrics.py --training
python3 metrics.py --forecast --parallel 4
python3 metrics.py --forecast
python3 metrics.py --show-backtest
```

### Backward Compatibility:

- Keep function stubs in metrics.py that delegate to new modules
- Use `from new_module import function as function` to maintain API
- Remove stubs only after all dependent code is updated

---

## 📊 Expected Impact

| Phase | Lines Extracted | Remaining in metrics.py | Reduction |
|-------|----------------|------------------------|-----------|
| Current | 0 | 7,205 | 0% |
| Phase 1 | 1,450 | 5,755 | 20% |
| Phase 2 | 950 | 4,805 | 33% |
| Phase 3 | 1,300 | 3,505 | 51% |
| Phase 4 | 1,500 | 2,005 | 72% |
| **Target** | **5,200** | **~450** | **94%** |

---

## 🚀 Recommended Execution Order

1. **Start with Priority 1** (lowest risk, highest confidence)
2. **Test thoroughly** after each extraction
3. **Move to Priority 2** once Phase 1 is stable
4. **Plan carefully** for Priority 3 (may require design decisions)
5. **Incremental refactoring** for Priority 4 (break into smaller steps)

---

## 📝 Notes

- Some functions may need to be split (e.g., `predict_disk_full_days` has both orchestration and processing)
- Consider creating `cli/orchestrator.py` to coordinate between training_runner and forecast_runner
- Some utility functions may already exist in `core/utils.py` - check for duplicates
- Follow CODING_STANDARDS.md principles: Single Source of Truth, No Duplication, Modular Architecture

---

**End of Modularization Plan**


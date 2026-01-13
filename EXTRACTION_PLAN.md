# Extraction Plan to Reduce metrics.py Size

**Current**: 12,090 lines  
**Target**: <5,000 lines  
**Reduction needed**: ~7,000+ lines

## Priority Order (by size impact)

### Phase 1: Largest Functions (Highest Impact)
1. **`build_ensemble_forecast_model`** (2,229 lines)
   - **Target**: Already has modular version, but fallback code still exists
   - **Action**: Remove fallback implementation, use only modular version
   - **Impact**: -2,229 lines

2. **`run_forecast_mode`** (2,010 lines)
   - **Target**: `cli/forecast_runner.py` or `execution/forecast_mode.py`
   - **Action**: Extract to separate module, import in metrics.py
   - **Impact**: -2,010 lines

3. **`identify_clusters`** (921 lines)
   - **Target**: `core/cluster_identifier.py`
   - **Action**: Extract cluster identification logic
   - **Impact**: -921 lines

### Phase 2: Model Processors (Medium Impact)
4. **`_process_single_node_unified_correlated_model`** (740 lines)
   - **Target**: `models/unified_processor.py`
   - **Action**: Create UnifiedProcessor class (already planned)
   - **Impact**: -740 lines

5. **`predict_io_and_network_ensemble`** (725 lines)
   - **Target**: `models/io_network_ensemble_processor.py`
   - **Action**: Create IONetworkEnsembleProcessor class
   - **Impact**: -725 lines

6. **`_process_single_node_io_ensemble`** (597 lines)
   - **Target**: `models/io_network_ensemble_processor.py`
   - **Action**: Part of IONetworkEnsembleProcessor
   - **Impact**: -597 lines

### Phase 3: Supporting Functions (Lower Impact)
7. **`generate_forecast_from_cached_model`** (562 lines)
   - **Target**: `training/forecast_updater.py`
   - **Action**: Already partially modular, complete extraction
   - **Impact**: -562 lines

8. **`classification_model`** (306 lines)
   - **Target**: `anomaly/classifier.py`
   - **Action**: Extract anomaly classification logic
   - **Impact**: -306 lines

9. **`fetch_and_preprocess_data`** (167 lines)
   - **Target**: `core/data_fetcher.py`
   - **Action**: Extract data fetching logic
   - **Impact**: -167 lines

10. **`extract_instance_features`** (163 lines)
    - **Target**: `core/feature_engineering.py` or `anomaly/feature_extractor.py`
    - **Action**: Extract feature extraction
    - **Impact**: -163 lines

### Phase 4: Utilities & Configuration
11. **Configuration functions** (~400 lines)
    - `get_env_value`, `get_model_dir`, `get_forecast_plots_dir`, etc.
    - **Target**: `core/config.py`
    - **Impact**: -400 lines

12. **Utility functions** (~300 lines)
    - `canonical_identity`, `canonical_node_label`, `build_disk_key`, etc.
    - **Target**: `core/utils.py` (already exists, add more)
    - **Impact**: -300 lines

13. **Formatting functions** (~200 lines)
    - `format_section_header`, `format_subsection_header`, etc.
    - **Target**: `visualization/formatters.py`
    - **Impact**: -200 lines

14. **SLI/SLO functions** (~500 lines)
    - `load_sli_slo_config`, `calculate_sli_value`, etc.
    - **Target**: `monitoring/sli_slo.py`
    - **Impact**: -500 lines

## Total Estimated Reduction

**Phase 1**: -5,160 lines  
**Phase 2**: -2,062 lines  
**Phase 3**: -1,198 lines  
**Phase 4**: -1,400 lines  

**Total**: ~9,820 lines extractable  
**New size**: ~2,270 lines (target: <5,000 ✅)

## Implementation Strategy

1. Start with Phase 1 (highest impact)
2. Test after each extraction
3. Verify all modes still work
4. Update imports in metrics.py
5. Remove old code only after verification

## Notes

- `build_ensemble_forecast_model` already has modular version - just need to remove fallback
- Some functions are already partially modularized
- Keep backward compatibility during transition
- Test thoroughly after each phase



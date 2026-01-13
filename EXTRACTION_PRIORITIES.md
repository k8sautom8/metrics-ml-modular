# Metrics.py Extraction Priorities
## Quick Reference for Implementation Order

**Current**: 7,205 lines, 72 functions  
**Target**: ~450 lines (orchestration only)  
**Reduction Goal**: 94% (6,755 lines to extract)

---

## 🎯 Priority Matrix

| Priority | Module | Lines | Risk | Impact | Effort | Dependencies |
|----------|--------|-------|------|--------|--------|--------------|
| **P1** | `core/config.py` | ~200 | ⚠️ LOW | ⭐⭐⭐ | 🟢 Easy | None |
| **P1** | `core/data_fetcher.py` | ~500 | ⚠️ LOW | ⭐⭐⭐ | 🟢 Easy | config.py |
| **P1** | `core/identity_manager.py` | ~400 | ⚠️ LOW | ⭐⭐⭐ | 🟡 Medium | identity_cache.py |
| **P1** | `cli/arg_parser.py` | ~200 | ⚠️ LOW | ⭐⭐ | 🟢 Easy | None |
| **P1** | `core/storage.py` | ~150 | ⚠️ LOW | ⭐⭐ | 🟢 Easy | config.py |
| **P2** | `core/output_formatter.py` | ~300 | ⚠️ LOW | ⭐⭐ | 🟢 Easy | None |
| **P2** | `core/logging_utils.py` | ~50 | ⚠️ LOW | ⭐ | 🟢 Easy | None |
| **P2** | `sli_slo/tracker.py` | ~400 | ⚠️ MEDIUM | ⭐⭐ | 🟡 Medium | alerts |
| **P2** | `alerts/dispatcher.py` | ~200 | ⚠️ LOW | ⭐⭐ | 🟢 Easy | None |
| **P3** | `anomaly/golden_detector.py` | ~200 | ⚠️ MEDIUM | ⭐⭐ | 🟡 Medium | data_fetcher |
| **P3** | `core/feature_extractor.py` | ~300 | ⚠️ MEDIUM | ⭐⭐ | 🟡 Medium | None |
| **P3** | `models/unified_processor.py` | ~800 | ⚠️ HIGH | ⭐⭐⭐ | 🔴 Hard | BaseProcessor |
| **P4** | `models/io_network_processor.py` (complete) | ~1,500 | ⚠️ HIGH | ⭐⭐⭐ | 🔴 Hard | BaseProcessor |
| **P4** | `models/host_pod_processor.py` | ~600 | ⚠️ HIGH | ⭐⭐⭐ | 🔴 Hard | BaseProcessor |
| **P4** | `cli/training_runner.py` | ~2,000 | ⚠️ VERY HIGH | ⭐⭐⭐ | 🔴 Very Hard | All above |

---

## 📋 Recommended Execution Plan

### **Phase 1: Foundation (Week 1)** - **~1,450 lines, 20% reduction**
**Goal**: Extract low-risk, high-value utilities

1. ✅ **`core/config.py`** (200 lines)
   - All `get_*()` functions
   - All `*_PATH`, `*_DIR` constants
   - Environment variable reading
   - **Test**: Verify config values match before/after

2. ✅ **`core/data_fetcher.py`** (500 lines)
   - `fetch_victoriametrics_metrics()`
   - `fetch_and_preprocess_data()`
   - `calculate_adaptive_step()`
   - `_extract_metric_name()`
   - **Test**: Run `--training` and verify data fetching works

3. ✅ **`core/identity_manager.py`** (400 lines)
   - All `canonical_*()` functions
   - All `*_alias*()` functions
   - Identity resolution logic
   - **Test**: Verify node names display correctly

4. ✅ **`cli/arg_parser.py`** (200 lines)
   - `parse_cli_args()`
   - `parse_plot_argument()`
   - `parse_*_retrain_targets()`
   - **Test**: Verify all CLI flags work

5. ✅ **`core/storage.py`** (150 lines)
   - Manifest load/save functions
   - Model persistence helpers
   - **Test**: Verify models save/load correctly

**Expected Result**: metrics.py → **5,755 lines** (-20%)

---

### **Phase 2: Utilities (Week 1-2)** - **~950 lines, 33% total reduction**
**Goal**: Extract formatting and specialized modules

6. ✅ **`core/output_formatter.py`** (300 lines)
   - All `format_*()` functions
   - `print_config_summary()`
   - `sanitize_label()`
   - **Test**: Verify output formatting matches

7. ✅ **`core/logging_utils.py`** (50 lines)
   - `log_verbose()`, `log_debug()`, `should_verbose()`
   - **Test**: Verify verbosity levels work

8. ✅ **`sli_slo/tracker.py`** (400 lines)
   - All SLI/SLO calculation functions
   - **Test**: Verify SLI/SLO tracking works

9. ✅ **`alerts/dispatcher.py`** (200 lines)
   - Alert summarization and dispatch
   - **Test**: Verify alerts are sent correctly

**Expected Result**: metrics.py → **4,805 lines** (-33%)

---

### **Phase 3: Model Processors (Week 2-3)** - **~1,300 lines, 51% total reduction**
**Goal**: Complete processor pattern for all model types

10. ✅ **`anomaly/golden_detector.py`** (200 lines)
    - `detect_golden_anomaly_signals()`
    - **Test**: Verify anomaly detection works

11. ✅ **`core/feature_extractor.py`** (300 lines)
    - `extract_instance_features()`
    - `summarize_instance_roles()`
    - `report_host_only_pressure()`
    - **Test**: Verify features are extracted correctly

12. ✅ **`models/unified_processor.py`** (800 lines)
    - Create `UnifiedCorrelatedProcessor` class
    - Extract `_process_single_node_unified_correlated_model()`
    - **Test**: Verify unified models work in all modes

**Expected Result**: metrics.py → **3,505 lines** (-51%)

---

### **Phase 4: Core Orchestration (Week 3-4)** - **~1,500 lines, 72% total reduction**
**Goal**: Extract main execution flow

13. ✅ **Complete `models/io_network_processor.py`** (1,500 lines)
    - Move orchestration from `predict_io_and_network_ensemble()`
    - Remove legacy `_process_single_node_io_crisis()`
    - **Test**: Verify I/O Network models work

14. ✅ **`models/host_pod_processor.py`** (600 lines)
    - Create `HostPodProcessor` class
    - Extract `train_or_load_ensemble()` logic
    - **Test**: Verify host/pod models work

15. ✅ **`cli/training_runner.py`** (2,000 lines)
    - Extract main `__main__` block training logic
    - Cluster processing orchestration
    - **Test**: Verify all training modes work

**Expected Result**: metrics.py → **~2,005 lines** (-72%)

---

### **Phase 5: Final Cleanup (Week 4)** - **~1,555 lines, 94% total reduction**
**Goal**: Remove legacy code, optimize imports

16. ✅ Remove duplicate functions
17. ✅ Remove legacy compatibility shims
18. ✅ Optimize imports
19. ✅ Final testing

**Expected Result**: metrics.py → **~450 lines** (-94%)

---

## 🎯 Quick Wins (Do First)

These give the biggest impact with lowest risk:

1. **`core/config.py`** - 200 lines, zero dependencies, pure config
2. **`core/data_fetcher.py`** - 500 lines, well-defined interface
3. **`cli/arg_parser.py`** - 200 lines, isolated from business logic
4. **`core/storage.py`** - 150 lines, simple file I/O

**Total Quick Wins**: **1,050 lines** (15% reduction) in ~1-2 days

---

## ⚠️ High-Risk Items (Plan Carefully)

These require careful design and testing:

1. **`cli/training_runner.py`** (2,000 lines)
   - Core execution flow
   - Many interdependencies
   - **Strategy**: Extract incrementally, test after each section

2. **`models/unified_processor.py`** (800 lines)
   - Complex model logic
   - Many feature dependencies
   - **Strategy**: Create processor class, move function logic piece by piece

3. **`models/io_network_processor.py`** (1,500 lines)
   - Already partially modularized
   - **Strategy**: Complete the extraction, remove legacy code

---

## 📊 Progress Tracking

| Phase | Status | Lines Extracted | Remaining | % Complete |
|-------|--------|------------------|-----------|------------|
| Current | - | 0 | 7,205 | 0% |
| Phase 1 | ⏳ Pending | 0 | 7,205 | 0% |
| Phase 2 | ⏳ Pending | 0 | 7,205 | 0% |
| Phase 3 | ⏳ Pending | 0 | 7,205 | 0% |
| Phase 4 | ⏳ Pending | 0 | 7,205 | 0% |
| Phase 5 | ⏳ Pending | 0 | 7,205 | 0% |
| **Target** | 🎯 | **6,755** | **~450** | **94%** |

---

## 🚀 Recommended Starting Point

**Start with Phase 1, Item 1: `core/config.py`**

**Why?**
- ✅ Zero dependencies
- ✅ Pure configuration (no business logic)
- ✅ Easy to test
- ✅ Used by everything (high impact)
- ✅ Can be done in ~30 minutes

**Steps**:
1. Create `core/config.py`
2. Move all config functions and constants
3. Update imports in `metrics.py`
4. Test: `python3 metrics.py --help` (verify no import errors)
5. Test: Run one training/forecast command (verify config works)

**Next**: Move to `core/data_fetcher.py` (depends on config, but low risk)

---

## 📝 Notes

- **Test after each extraction** - Don't batch multiple extractions
- **Keep backward compatibility** - Use import aliases during transition
- **Follow CODING_STANDARDS.md** - Single source of truth, no duplication
- **Update this document** as you complete each phase

---

**Ready to start?** Begin with `core/config.py` - it's the foundation for everything else.


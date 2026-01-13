# Anomaly Detection Configuration Guide

This guide explains all the thresholds and controls in the `anomaly_detection` section of `model_config.yaml`.

## Overview

The anomaly detection system uses **multiple checks** to avoid false positives. An anomaly is only flagged if **ALL relevant checks pass**. This prevents alerts on:
- Tiny values with high percentage deviations (e.g., 0.81% with 98% deviation)
- Normal fluctuations in small baseline values
- Model uncertainty (high MAE)

---

## Configuration Structure

There are **3 main sections**:

1. **`unified`** - For multi-metric composite scores (normalized 0-1)
2. **`per_signal`** - For individual metrics
   - **`ratio`** - Normalized metrics (0-1)
   - **`absolute`** - Raw value metrics (bytes, MB/s, etc.)
3. **`severity`** - For classifying how severe an anomaly is

---

## Unified Mode Thresholds

**Used when:** Multiple metrics are combined into a single composite score (0-1 normalized)

### `min_abs_value_threshold: 0.02` ⭐ **MOST IMPORTANT FOR YOUR CASE**
- **What it does:** Ignores anomalies if the **current value** is below this threshold
- **Your case:** If value < 2%, don't alert even if deviation is 98%
- **Example:** Value = 0.81% → **NO ALERT** (below 2% threshold)
- **Recommendation:** Set to `0.01` (1%) to ignore values < 1%

### `min_abs_threshold: 0.05`
- **What it does:** Minimum absolute deviation from forecast to care about
- **Example:** If forecast = 0.5 and current = 0.54, deviation = 0.04 → **NO ALERT** (below 0.05)
- **Purpose:** Filters out tiny absolute differences

### `min_pct_deviation: 0.50`
- **What it does:** Minimum percentage deviation from forecast (50%)
- **Example:** If forecast = 0.5 and current = 0.6, deviation = 20% → **NO ALERT** (below 50%)
- **Purpose:** Requires significant relative change

### `min_mean_pct_deviation: 0.30`
- **What it does:** Minimum percentage deviation of recent mean from forecast (30%)
- **Purpose:** Checks if recent trend deviates, not just a single point

### `concerning_threshold: 0.70`
- **What it does:** Value must be ≥ 70% to be considered "concerning"
- **Example:** If current = 0.65 → not concerning (below 70%)
- **Purpose:** Only alert on high absolute values

### `mae_threshold: 0.10`
- **What it does:** Maximum acceptable Mean Absolute Error (10%)
- **If MAE > 0.10:** Model uncertainty is high, be more lenient
- **Purpose:** Accounts for model uncertainty

### `baseline_too_small_threshold: 0.05`
- **What it does:** If forecast < 5%, use simpler anomaly logic
- **Purpose:** Baseline is too small for percentage-based checks

---

## Per-Signal Mode: Ratio Metrics

**Used when:** Individual normalized metrics (0-1) are checked separately

### `min_abs_value_threshold: 0.01` ⭐
- **What it does:** Ignore anomalies if value < 1%
- **Same concept as unified mode**

### `min_abs_threshold: 0.01`
- **What it does:** Minimum absolute deviation (1%)

### `min_pct_deviation: 0.50`
- **What it does:** Minimum percentage deviation (50%)

### `min_mean_pct_deviation: 0.30`
- **What it does:** Minimum mean percentage deviation (30%)

### `concerning_threshold: 0.05`
- **What it does:** Value ≥ 5% is concerning (lower than unified because individual metrics are smaller)

### `mae_threshold: 0.05`
- **What it does:** Maximum acceptable MAE (5%)

### `baseline_too_small_threshold: 0.01`
- **What it does:** If forecast < 1%, use simpler logic

---

## Per-Signal Mode: Absolute Metrics

**Used when:** Raw value metrics (bytes, MB/s, etc.) are checked

### `min_abs_threshold_multiplier: 5000000`
- **What it does:** Minimum absolute deviation (5M units)
- **Note:** This is a fixed value, not multiplied

### `min_pct_deviation: 0.50`
- **What it does:** Minimum percentage deviation (50%)

### `min_mean_pct_deviation: 0.30`
- **What it does:** Minimum mean percentage deviation (30%)

### `concerning_threshold_multiplier: 0.30`
- **What it does:** Value ≥ 30% of signal's threshold is concerning
- **Example:** If signal threshold = 100MB/s, concerning = 30MB/s

### `mae_threshold_multiplier: 0.10`
- **What it does:** MAE threshold = 10% of signal's threshold

### `baseline_too_small_threshold: 5000000`
- **What it does:** If forecast < 5M units, use simpler logic

---

## Severity Classification

**Used after:** An anomaly is detected, to classify its severity

### `critical_threshold: 0.8`
- **What it does:** Anomaly score > 0.8 → **CRITICAL**
- **Score calculation:** Based on deviation percentages and MAE

### `warning_threshold: 0.5`
- **What it does:** Anomaly score > 0.5 → **WARNING**
- **What it does:** Anomaly score ≤ 0.5 → **INFO**

---

## How They Work Together

### Example: Your Case (0.81% value, 98% deviation)

**Step 1:** Check `min_abs_value_threshold` (unified mode)
- Current value = 0.81% = 0.0081
- Threshold = 0.02 (2%)
- **0.0081 < 0.02** → **NO ALERT** ✅

**If threshold was 0.01 (1%):**
- **0.0081 < 0.01** → **NO ALERT** ✅

**If threshold was 0.005 (0.5%):**
- **0.0081 > 0.005** → Continue to next checks...

**Step 2:** Check `min_abs_threshold`
- Deviation = |0.0081 - baseline| = ?
- If deviation < 0.05 → **NO ALERT**

**Step 3:** Check `min_pct_deviation`
- Deviation % = 98%
- **98% > 50%** → Pass ✅

**Step 4:** Check `concerning_threshold`
- Current = 0.0081 = 0.81%
- **0.81% < 70%** → **NO ALERT** (not concerning)

**Result:** With `min_abs_value_threshold: 0.01`, the anomaly is filtered out at Step 1.

---

## Quick Reference: What to Adjust

### To ignore small values (your case):
```yaml
unified:
  min_abs_value_threshold: 0.01  # Ignore if value < 1%
```

### To be more sensitive:
```yaml
unified:
  min_abs_threshold: 0.03  # Lower absolute deviation threshold
  min_pct_deviation: 0.30   # Lower percentage deviation (30%)
  concerning_threshold: 0.50  # Lower concerning threshold (50%)
```

### To be less sensitive (fewer alerts):
```yaml
unified:
  min_abs_value_threshold: 0.05  # Ignore if value < 5%
  min_pct_deviation: 0.70  # Require 70% deviation
  concerning_threshold: 0.80  # Only alert on very high values
```

---

## Summary

**Key Concept:** The system uses **multiple gates** - an anomaly must pass ALL relevant checks:

1. ✅ Value must be ≥ `min_abs_value_threshold` (filters tiny values)
2. ✅ Absolute deviation must be ≥ `min_abs_threshold` (filters tiny differences)
3. ✅ Percentage deviation must be ≥ `min_pct_deviation` (requires significant change)
4. ✅ Value must be ≥ `concerning_threshold` (requires high absolute value)
5. ✅ Model MAE must be reasonable (accounts for uncertainty)

**For your case:** Set `min_abs_value_threshold: 0.01` to ignore values < 1%, which will filter out your 0.81% case.

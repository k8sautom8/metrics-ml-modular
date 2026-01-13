"""
Performance Measurement Module

Provides timing utilities for measuring execution time of functions and loops.
Designed to work with VERBOSE_LEVEL to control output verbosity.

Usage:
    from core.performance import time_function, time_loop_iteration, print_perf_summary
    
    @time_function("ensemble_training")
    def train_ensemble(...):
        ...
    
    for item in items:
        with time_loop_iteration("process_item", loop_name="main_loop"):
            process(item)
    
    print_perf_summary()  # Print all collected timings
"""

import time
import functools
from typing import Dict, List, Optional, Callable, Any
from collections import defaultdict
import threading

# Thread-safe storage for performance metrics
_perf_data = defaultdict(list)
_perf_lock = threading.Lock()
_loop_iterations = defaultdict(list)  # Store individual iteration times
_loop_names = {}  # Map loop_id -> display name

# Get verbose level from metrics module or environment
def _get_verbose_level():
    """
    Get verbose level, checking metrics module first (where -vv sets it), then environment.
    
    Priority:
    1. metrics.VERBOSE_LEVEL (set by -vv flag) - checked in 'metrics' and '__main__' modules
    2. VERBOSE_LEVEL environment variable
    3. Default to 0
    """
    import sys
    
    # Check potential module names where VERBOSE_LEVEL might be set
    # '__main__' is crucial when running python3 metrics.py directly
    for module_name in ['metrics', '__main__']:
        try:
            if module_name in sys.modules:
                module = sys.modules[module_name]
                level = getattr(module, 'VERBOSE_LEVEL', None)
                if level is not None:
                    return int(level)
        except (AttributeError, KeyError, ValueError, TypeError):
            pass
    
    # Fallback to environment variable
    try:
        import os
        env_level = int(os.getenv("VERBOSE_LEVEL", "0"))
        return env_level
    except (ValueError, TypeError):
        pass
    
    return 0

def _should_log():
    """Check if performance logging should be enabled."""
    return _get_verbose_level() > 0

def time_function(name: str, log_level: int = 1):
    """
    Decorator to measure function execution time.
    
    Always collects timing data, but only prints if verbose level >= log_level.
    
    Args:
        name: Name identifier for this function (used in summary)
        log_level: Minimum verbose level to log this timing (default: 1)
    
    Usage:
        @time_function("train_prophet", log_level=1)
        def train_prophet(...):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Always collect timing data (for summary at end)
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                elapsed = time.perf_counter() - start
                with _perf_lock:
                    _perf_data[name].append(elapsed)
                    # Debug: Log when data is collected (only in very verbose mode)
                    verbose_level = _get_verbose_level()
                    if verbose_level >= 3:  # Extra verbose
                        print(f"[PERF TRACE] Collected timing for '{name}': {elapsed*1000:.1f}ms", flush=True)
        return wrapper
    return decorator

class time_loop_iteration:
    """
    Context manager to measure individual loop iteration times.
    Calculates average time over iterations (5-time average as requested).
    
    Always collects timing data, but only prints if verbose level >= log_level.
    
    Args:
        loop_id: Unique identifier for this loop
        loop_name: Display name for the loop (default: loop_id)
        log_level: Minimum verbose level to log (default: 1)
        min_iterations: Minimum iterations before showing average (default: 5)
    
    Usage:
        for item in items:
            with time_loop_iteration("process_item", loop_name="Processing items"):
                process(item)
    """
    
    def __init__(self, loop_id: str, loop_name: Optional[str] = None, 
                 log_level: int = 1, min_iterations: int = 5):
        self.loop_id = loop_id
        self.loop_name = loop_name or loop_id
        self.log_level = log_level
        self.min_iterations = min_iterations
        self.start = None
        
        # Register loop name
        if loop_id not in _loop_names:
            _loop_names[loop_id] = self.loop_name
    
    def __enter__(self):
        # Always collect timing data (for summary at end)
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.start is not None:
            elapsed = time.perf_counter() - self.start
            with _perf_lock:
                _loop_iterations[self.loop_id].append(elapsed)
                
                # Print average every min_iterations (only if verbose level is high enough)
                if (_should_log() and _get_verbose_level() >= self.log_level and 
                    len(_loop_iterations[self.loop_id]) % self.min_iterations == 0):
                    recent = _loop_iterations[self.loop_id][-self.min_iterations:]
                    avg_time = sum(recent) / len(recent)
                    total_iterations = len(_loop_iterations[self.loop_id])
                    print(f"  [PERF] {self.loop_name}: {total_iterations} iterations, "
                          f"avg (last {self.min_iterations}): {avg_time*1000:.1f}ms")
        return False

class time_block:
    """
    Context manager to measure execution time of a code block.
    
    Always collects timing data, but only prints immediately if verbose level >= log_level and print_immediate=True.
    
    Args:
        name: Name identifier for this block
        log_level: Minimum verbose level to log (default: 1)
        print_immediate: If True, print timing immediately (default: False)
    
    Usage:
        with time_block("data_preprocessing"):
            preprocess_data()
    """
    
    def __init__(self, name: str, log_level: int = 1, print_immediate: bool = False):
        self.name = name
        self.log_level = log_level
        self.print_immediate = print_immediate
        self.start = None
    
    def __enter__(self):
        # Always collect timing data (for summary at end)
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.start is not None:
            elapsed = time.perf_counter() - self.start
            with _perf_lock:
                _perf_data[self.name].append(elapsed)
            
            # Only print immediately if verbose level is high enough and print_immediate is True
            if self.print_immediate and _should_log() and _get_verbose_level() >= self.log_level:
                print(f"  [PERF] {self.name}: {elapsed*1000:.1f}ms")
        return False

def get_perf_summary() -> Dict[str, Dict[str, float]]:
    """
    Get performance summary statistics.
    
    Returns:
        dict: {
            'function_name': {
                'count': number of calls,
                'total': total time (seconds),
                'avg': average time (seconds),
                'min': minimum time (seconds),
                'max': maximum time (seconds)
            },
            ...
        }
    """
    summary = {}
    
    with _perf_lock:
        # Function timings
        for name, times in _perf_data.items():
            if times:
                summary[name] = {
                    'count': len(times),
                    'total': sum(times),
                    'avg': sum(times) / len(times),
                    'min': min(times),
                    'max': max(times)
                }
        
        # Loop timings
        for loop_id, times in _loop_iterations.items():
            if times:
                loop_name = _loop_names.get(loop_id, loop_id)
                summary[f"loop_{loop_id}"] = {
                    'count': len(times),
                    'total': sum(times),
                    'avg': sum(times) / len(times),
                    'min': min(times),
                    'max': max(times),
                    'name': loop_name
                }
    
    return summary

def print_perf_summary():
    """Print performance summary to console."""
    verbose_level = _get_verbose_level()
    should_log = _should_log()
    
    # Always check what data we have (for debugging)
    with _perf_lock:
        perf_data_count = len(_perf_data)
        loop_data_count = len(_loop_iterations)
        total_timings = sum(len(times) for times in _perf_data.values()) + sum(len(times) for times in _loop_iterations.values())
    
    # Debug output for -vv (verbose level 2) - print to stdout so user can see it
    if verbose_level >= 2:
        print(f"\n[PERF DEBUG] verbose_level={verbose_level}, should_log={should_log}")
        print(f"[PERF DEBUG] perf_data entries: {perf_data_count}, loop_iterations entries: {loop_data_count}, total timings: {total_timings}")
    
    # If we have data, print it!
    # The previous check 'if not should_log: return' was preventing output even when data was collected
    # We trust that if data was collected, the user probably wants to see it, 
    # especially if they asked for verbose output.
    if total_timings == 0 and not should_log:
        if verbose_level >= 2:
            print(f"[PERF DEBUG] Skipping summary: no data and should_log=False (verbose_level={verbose_level})")
        return
    
    summary = get_perf_summary()
    if not summary:
        # Debug: Show why summary is empty
        if verbose_level >= 2:
            print(f"[PERF DEBUG] No summary data: _perf_data has {perf_data_count} entries, _loop_iterations has {loop_data_count} entries")
            if perf_data_count > 0:
                print(f"[PERF DEBUG] _perf_data keys: {list(_perf_data.keys())}")
                for key, times in _perf_data.items():
                    print(f"[PERF DEBUG]   {key}: {len(times)} timings")
            if loop_data_count > 0:
                print(f"[PERF DEBUG] _loop_iterations keys: {list(_loop_iterations.keys())}")
                for key, times in _loop_iterations.items():
                    print(f"[PERF DEBUG]   {key}: {len(times)} timings")
        return
    
    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)
    
    # Sort by total time (descending)
    sorted_items = sorted(summary.items(), key=lambda x: x[1].get('total', 0), reverse=True)
    
    print(f"{'Function/Loop':<40} {'Count':<8} {'Total (s)':<12} {'Avg (ms)':<12} {'Min (ms)':<12} {'Max (ms)':<12}")
    print("-"*80)
    
    for name, stats in sorted_items:
        display_name = stats.get('name', name.replace('loop_', ''))
        count = stats['count']
        total = stats['total']
        avg_ms = stats['avg'] * 1000
        min_ms = stats['min'] * 1000
        max_ms = stats['max'] * 1000
        
        print(f"{display_name:<40} {count:<8} {total:<12.3f} {avg_ms:<12.1f} {min_ms:<12.1f} {max_ms:<12.1f}")
    
    print("="*80)
    
    # Calculate total time
    total_time = sum(s['total'] for s in summary.values())
    print(f"Total measured time: {total_time:.3f}s")
    print()

def reset_perf_data():
    """Reset all performance data (useful for testing)."""
    global _perf_data, _loop_iterations, _loop_names
    with _perf_lock:
        _perf_data.clear()
        _loop_iterations.clear()
        _loop_names.clear()

def get_loop_stats(loop_id: str) -> Optional[Dict[str, float]]:
    """
    Get statistics for a specific loop.
    
    Args:
        loop_id: Loop identifier
    
    Returns:
        dict with 'count', 'total', 'avg', 'min', 'max' or None if no data
    """
    with _perf_lock:
        times = _loop_iterations.get(loop_id, [])
        if not times:
            return None
        
        return {
            'count': len(times),
            'total': sum(times),
            'avg': sum(times) / len(times),
            'min': min(times),
            'max': max(times)
        }


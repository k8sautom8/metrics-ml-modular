"""
Execution Orchestrator - Simple Parallel Processing

Just one function: process items in parallel.
Sequential = parallel with 1 thread. That's it.
"""

from typing import List, Any, Dict, Optional, Callable
from joblib import Parallel, delayed

from execution.task_runner import TaskRunner


def process_items(
    items: List[Any],
    processor_func: Callable,
    max_workers: int = 1,
    *args,
    **kwargs
) -> List[Dict[str, Any]]:
    """
    Process items in parallel (or sequential if max_workers=1).
    
    Simple: Just pass max_workers=1 for sequential, max_workers=N for parallel.
    No need for separate sequential/parallel code paths.
    
    Args:
        items: List of items to process
        processor_func: Function to process each item (item, *args, **kwargs)
        max_workers: Number of parallel workers (1 = sequential, >1 = parallel)
        *args: Additional positional arguments for processor_func
        **kwargs: Additional keyword arguments for processor_func
    
    Returns:
        List of result dicts from TaskRunner.run()
    """
    if not items:
        return []
    
    # Clean kwargs (remove manifest if present - should be in processor init)
    kwargs_clean = kwargs.copy()
    kwargs_clean.pop('manifest_snapshot', None)
    kwargs_clean.pop('manifest', None)
    
    # Create tasks
    tasks = [
        delayed(TaskRunner.run)(
            processor_func,
            item,
            *args,
            **kwargs_clean
        )
        for item in items
    ]
    
    # Execute (Parallel handles n_jobs=1 as sequential automatically)
    results = Parallel(n_jobs=max_workers, verbose=0)(tasks)
    
    return results

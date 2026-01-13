"""
Execution Module - Simple Parallel Processing

Just one function: process_items(max_workers=1 for sequential, max_workers=N for parallel)
"""

from execution.orchestrator import process_items
from execution.task_runner import TaskRunner

__all__ = ['process_items', 'TaskRunner']


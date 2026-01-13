"""
Task Runner - Wrapper for Single Item Processing

Handles exceptions gracefully and returns standardized result format.
Extracted from working --training --parallel code patterns.
"""

from typing import Any, Dict, Optional, Callable
import traceback


class TaskRunner:
    """
    Wrapper for single item processing.
    Handles exceptions gracefully and returns standardized result format.
    """
    
    @staticmethod
    def run(
        processor_func: Callable,
        item: Any,
        *args,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run a processor function on a single item.
        
        Args:
            processor_func: Function to process the item
            item: Item to process
            *args: Additional positional arguments for processor_func
            **kwargs: Additional keyword arguments for processor_func
        
        Returns:
            dict with keys:
                - 'success': bool
                - 'result': result from processor_func (if successful)
                - 'error': error message (if failed)
                - 'traceback': traceback string (if failed)
        """
        try:
            result = processor_func(item, *args, **kwargs)
            return {
                'success': True,
                'result': result,
                'error': None,
                'traceback': None
            }
        except Exception as e:
            return {
                'success': False,
                'result': None,
                'error': str(e),
                'traceback': traceback.format_exc()
            }



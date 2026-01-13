"""
Storage and manifest management functions.

This module handles loading and saving of model manifests for disk and I/O network models.
"""

import os
import joblib
from typing import Dict, Any


def load_disk_manifest(path: str) -> Dict[str, Any]:
    """
    Load disk model manifest from disk.
    
    Args:
        path: Path to the manifest file
    
    Returns:
        Dict[str, Any]: Manifest dictionary, or empty dict if file doesn't exist or is invalid
    """
    if not os.path.exists(path):
        return {}
    try:
        data = joblib.load(path)
        if isinstance(data, dict):
            return data
        else:
            # File exists but contains invalid data - return empty dict silently
            return {}
    except Exception as exc:
        # Only print warning if there's an actual error message
        error_msg = str(exc).strip() if exc else "unknown error"
        if error_msg:
            print(f"Warning: failed to load disk manifest {path}: {error_msg}")
    return {}


def save_disk_manifest(path: str, manifest: Dict[str, Any]) -> None:
    """
    Save disk model manifest to disk.
    
    Args:
        path: Path to save the manifest file
        manifest: Manifest dictionary to save
    """
    try:
        joblib.dump(manifest, path)
    except Exception as exc:
        print(f"Warning: failed to save disk manifest {path}: {exc}")


def load_io_net_manifest(path: str) -> Dict[str, Any]:
    """
    Load I/O and network model manifest from disk.
    
    Args:
        path: Path to the manifest file
    
    Returns:
        Dict[str, Any]: Manifest dictionary, or empty dict if file doesn't exist or is invalid
    """
    if not os.path.exists(path):
        return {}
    try:
        data = joblib.load(path)
        if isinstance(data, dict):
            return data
        else:
            # File exists but contains invalid data - return empty dict silently
            return {}
    except Exception as exc:
        # Only print warning if there's an actual error message
        error_msg = str(exc).strip() if exc else "unknown error"
        if error_msg:
            print(f"Warning: failed to load I/O/network manifest {path}: {error_msg}")
    return {}


def save_io_net_manifest(path: str, manifest: Dict[str, Any]) -> None:
    """
    Save I/O and network model manifest to disk.
    
    Args:
        path: Path to save the manifest file
        manifest: Manifest dictionary to save
    """
    try:
        joblib.dump(manifest, path)
    except Exception as exc:
        print(f"Warning: failed to save I/O/network manifest {path}: {exc}")


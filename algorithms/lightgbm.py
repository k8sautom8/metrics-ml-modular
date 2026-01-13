"""
LightGBM Algorithm - Core Implementation Only

Contains ONLY LightGBM-specific algorithm logic.
No training/prediction/backtest orchestration - that's in training/ modules.
"""

from typing import Any, Optional, Tuple
import numpy as np

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except (ImportError, OSError):
    LIGHTGBM_AVAILABLE = False
    lgb = None


def get_lightgbm_params(n_samples: int) -> dict:
    """
    Get LightGBM parameters based on dataset size - SINGLE IMPLEMENTATION.
    Extracted from working code: adaptive parameters based on data size.
    """
    if n_samples > 50000:
        # Very large dataset: maximum capacity
        return {
            'n_estimators': 2000,
            'max_depth': 12,
            'num_leaves': 511,
            'min_data_in_leaf': 50
        }
    elif n_samples > 20000:
        # Large dataset: high capacity
        return {
            'n_estimators': 1500,
            'max_depth': 10,
            'num_leaves': 255,
            'min_data_in_leaf': 50
        }
    elif n_samples > 10000:
        # Medium-large dataset
        return {
            'n_estimators': 1000,
            'max_depth': 9,
            'num_leaves': 200,
            'min_data_in_leaf': 50
        }
    else:
        # Smaller dataset: conservative settings
        return {
            'n_estimators': 500,
            'max_depth': 7,
            'num_leaves': 127,
            'min_data_in_leaf': 50
        }


def create_lightgbm_model(
    n_samples: int,
    n_estimators: Optional[int] = None,
    max_depth: Optional[int] = None,
    learning_rate: float = 0.03,
    num_leaves: Optional[int] = None,
    min_data_in_leaf: Optional[int] = None,
    feature_fraction: float = 0.8,
    bagging_fraction: float = 0.8,
    bagging_freq: int = 5,
    lambda_l1: float = 0.1,
    lambda_l2: float = 1.0,
    n_jobs: int = -1,
    verbose: int = -1,
    random_state: int = 42
) -> Any:
    """
    Create LightGBM model instance - SINGLE IMPLEMENTATION.
    Extracted from working code: uses adaptive parameters based on dataset size.
    """
    if not LIGHTGBM_AVAILABLE:
        raise ImportError("LightGBM not available")
    
    # Get adaptive parameters if not provided
    if n_estimators is None or max_depth is None or num_leaves is None or min_data_in_leaf is None:
        params = get_lightgbm_params(n_samples)
        n_estimators = n_estimators or params['n_estimators']
        max_depth = max_depth or params['max_depth']
        num_leaves = num_leaves or params['num_leaves']
        min_data_in_leaf = min_data_in_leaf or params['min_data_in_leaf']
    
    return lgb.LGBMRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        feature_fraction=feature_fraction,
        bagging_fraction=bagging_fraction,
        bagging_freq=bagging_freq,
        lambda_l1=lambda_l1,
        lambda_l2=lambda_l2,
        n_jobs=n_jobs,
        verbose=verbose,
        random_state=random_state
    )


def fit_lightgbm(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    stopping_rounds: int = 50
) -> dict:
    """
    Fit LightGBM model - SINGLE IMPLEMENTATION.
    Extracted from working code: includes early stopping logic with retry on small validation sets.
    Returns: {'actual_trees': int, 'used_early_stopping': bool}
    """
    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=stopping_rounds, verbose=False)]
        )
        actual_trees = model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ is not None else model.n_estimators
        
        # Retry with more conservative early stopping if stopped too early (from working code)
        if actual_trees < 5:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)]
            )
            actual_trees = model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ is not None else model.n_estimators
        
        return {'actual_trees': actual_trees, 'used_early_stopping': True}
    else:
        model.fit(X_train, y_train)
        return {'actual_trees': model.n_estimators, 'used_early_stopping': False}


def predict_lightgbm(model: Any, X: np.ndarray) -> np.ndarray:
    """Generate LightGBM predictions - SINGLE IMPLEMENTATION."""
    return model.predict(X)


"""
LSTM Algorithm - Core Implementation Only

Contains ONLY LSTM-specific algorithm logic.
No training/prediction/backtest orchestration - that's in training/ modules.
"""

from typing import Any
import numpy as np

# Check availability silently - warnings printed only in __main__ block
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.preprocessing import MinMaxScaler
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    Sequential = None
    LSTM = None
    Dense = None
    EarlyStopping = None
    MinMaxScaler = None


def create_lstm_model(seq_len: int, horizon: int, units: int = 50) -> Any:
    """
    Create LSTM model instance - SINGLE IMPLEMENTATION.
    Extracted from working code: fixed architecture with 2 LSTM layers.
    """
    if not LSTM_AVAILABLE:
        raise ImportError("LSTM not available (TensorFlow missing)")
    
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=(seq_len, 1)),
        LSTM(units),
        Dense(horizon)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def create_scaler() -> Any:
    """Create MinMaxScaler - SINGLE IMPLEMENTATION."""
    if not LSTM_AVAILABLE:
        raise ImportError("LSTM not available")
    return MinMaxScaler()


def fit_lstm(model: Any, X: np.ndarray, y: np.ndarray, epochs: int = 10, batch_size: int = 32, verbose: int = 0) -> None:
    """
    Fit LSTM model - SINGLE IMPLEMENTATION.
    Extracted from working code: uses EarlyStopping with patience=3.
    """
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=verbose,
              callbacks=[EarlyStopping(patience=3)])


def predict_lstm(model: Any, last_sequence: np.ndarray, verbose: int = 0) -> np.ndarray:
    """Generate LSTM predictions - SINGLE IMPLEMENTATION."""
    return model.predict(last_sequence, verbose=verbose)


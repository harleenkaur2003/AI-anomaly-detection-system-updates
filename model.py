# model.py

"""
Hybrid Model for Energy Anomaly Detection
Handles LSTM and Isolation Forest model training, prediction, and anomaly detection
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings

warnings.filterwarnings('ignore')

MODEL_DIR = "models"
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.h5")
LSTM_SCALER_PATH = os.path.join(MODEL_DIR, "lstm_scaler.pkl")
ISO_FOREST_PATH = os.path.join(MODEL_DIR, "isolation_forest.pkl")


def ensure_model_dir():
    """Ensure the model directory exists."""
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)


def create_sequences(data, sequence_length):
    """Create sequences for LSTM training/prediction."""
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length])
        y.append(data[i + sequence_length])
    return np.array(X), np.array(y)


def train_lstm_model(historical_df: pd.DataFrame, sequence_length: int = 60, epochs: int = 50):
    """
    Train an LSTM model on historical energy data.
    
    Args:
        historical_df: DataFrame with 'energy' column
        sequence_length: Length of input sequences
        epochs: Number of training epochs
    
    Returns:
        tuple: (model, scaler, message) where model can be None if training fails
    """
    try:
        # Check if we have enough data
        if len(historical_df) < sequence_length + 10:
            return None, None, f"Not enough data. Need at least {sequence_length + 10} readings, got {len(historical_df)}"
        
        # Extract energy values
        energy_data = historical_df['energy'].values.reshape(-1, 1)
        
        # Scale the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(energy_data).flatten()
        
        # Create sequences
        X, y = create_sequences(scaled_data, sequence_length)
        
        if len(X) < 10:
            return None, None, f"Not enough sequences after processing. Need at least 10 sequences."
        
        # Reshape for LSTM: (samples, time_steps, features)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # Split into train/validation (80/20)
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Build LSTM model
        model = Sequential([
            LSTM(50, activation='relu', return_sequences=True, input_shape=(sequence_length, 1)),
            Dropout(0.2),
            LSTM(50, activation='relu', return_sequences=False),
            Dropout(0.2),
            Dense(25, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Early stopping callback
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        # Train the model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stop],
            verbose=0
        )
        
        # Save model and scaler
        ensure_model_dir()
        model.save(LSTM_MODEL_PATH)
        with open(LSTM_SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        final_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        
        message = f"Model trained successfully! Final loss: {final_loss:.4f}, Val loss: {final_val_loss:.4f}"
        return model, scaler, message
        
    except Exception as e:
        return None, None, f"Training failed: {str(e)}"


def load_lstm_model():
    """
    Load a saved LSTM model and scaler.
    
    Returns:
        tuple: (model, scaler) or (None, None) if not found
    """
    try:
        if not os.path.exists(LSTM_MODEL_PATH):
            return None, None
        if not os.path.exists(LSTM_SCALER_PATH):
            return None, None
        
        # Load model without compiling to avoid version compatibility issues
        # For predictions/inference, compilation is not required
        model = load_model(LSTM_MODEL_PATH, compile=False)
        
        with open(LSTM_SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        
        return model, scaler
    except Exception as e:
        import traceback
        error_msg = f"Error loading LSTM model: {e}\n{traceback.format_exc()}"
        print(error_msg)
        return None, None


def train_iso_forest_model(historical_df: pd.DataFrame, contamination: float = 0.03, random_state: int = 42):
    """
    Train an Isolation Forest model on historical energy data.
    
    Args:
        historical_df: DataFrame with 'energy' column
        contamination: Expected proportion of outliers (0.0 to 0.5)
        random_state: Random seed for reproducibility
    
    Returns:
        tuple: (model, message) where model can be None if training fails
    """
    try:
        # Check if we have enough data
        if len(historical_df) < 10:
            return None, f"Not enough data. Need at least 10 readings, got {len(historical_df)}"
        
        # Extract energy values
        energy_data = historical_df['energy'].values.reshape(-1, 1)
        
        # Train Isolation Forest
        iso_model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100
        )
        iso_model.fit(energy_data)
        
        # Save model
        ensure_model_dir()
        with open(ISO_FOREST_PATH, 'wb') as f:
            pickle.dump(iso_model, f)
        
        # Test the model to get some stats
        predictions = iso_model.predict(energy_data)
        n_anomalies = np.sum(predictions == -1)
        anomaly_rate = n_anomalies / len(predictions)
        
        message = f"Isolation Forest trained successfully! Found {n_anomalies} anomalies ({anomaly_rate*100:.2f}%) in training data."
        return iso_model, message
        
    except Exception as e:
        return None, f"Training failed: {str(e)}"


def load_iso_forest_model():
    """
    Load a saved Isolation Forest model.
    
    Returns:
        model or None if not found
    """
    try:
        if not os.path.exists(ISO_FOREST_PATH):
            return None
        
        with open(ISO_FOREST_PATH, 'rb') as f:
            model = pickle.load(f)
        
        return model
    except Exception as e:
        import traceback
        error_msg = f"Error loading Isolation Forest model: {e}\n{traceback.format_exc()}"
        print(error_msg)
        return None


def detect_pattern_deviations(lstm_model, lstm_scaler, energy_series, sequence_length=60, threshold_multiplier=2.0):
    """
    Detect pattern deviations in energy series using LSTM predictions.
    
    Args:
        lstm_model: Trained LSTM model
        lstm_scaler: Fitted StandardScaler
        energy_series: Series or array of energy values
        sequence_length: Length of input sequences
        threshold_multiplier: Multiplier for standard deviation threshold
    
    Returns:
        DataFrame with columns: index, is_anomaly, predicted, error
    """
    try:
        if len(energy_series) < sequence_length + 1:
            return pd.DataFrame(columns=['index', 'is_anomaly', 'predicted', 'error'])
        
        # Convert to numpy array and reshape
        energy_array = np.array(energy_series).reshape(-1, 1)
        
        # Scale the data
        scaled_data = lstm_scaler.transform(energy_array).flatten()
        
        # Create sequences
        X, y_true = create_sequences(scaled_data, sequence_length)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # Make predictions
        y_pred_scaled = lstm_model.predict(X, verbose=0).flatten()
        
        # Inverse transform predictions
        y_pred = lstm_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_true_inv = lstm_scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
        
        # Calculate errors
        errors = np.abs(y_true_inv - y_pred)
        
        # Calculate threshold (mean + threshold_multiplier * std)
        mean_error = np.mean(errors)
        std_error = np.std(errors)
        threshold = mean_error + threshold_multiplier * std_error
        
        # Identify anomalies
        is_anomaly = errors > threshold
        
        # Create results DataFrame
        results = pd.DataFrame({
            'index': range(sequence_length, len(energy_series)),
            'is_anomaly': is_anomaly,
            'predicted': y_pred,
            'error': errors
        })
        
        return results
        
    except Exception as e:
        print(f"Error in detect_pattern_deviations: {e}")
        return pd.DataFrame(columns=['index', 'is_anomaly', 'predicted', 'error'])


def predict_with_lstm(lstm_model, lstm_scaler, scaled_window, sequence_length=60, threshold_multiplier=2.0):
    """
    Make a single prediction with LSTM and detect if it's an anomaly.
    
    Args:
        lstm_model: Trained LSTM model
        lstm_scaler: Fitted StandardScaler
        scaled_window: Scaled input window (1D array of length sequence_length)
        sequence_length: Length of input sequences
        threshold_multiplier: Multiplier for standard deviation threshold
    
    Returns:
        tuple: (predicted_value, error, is_anomaly) where predicted_value can be None
    """
    try:
        if len(scaled_window) < sequence_length:
            return None, 0.0, False
        
        # Take the last sequence_length values
        window = scaled_window[-sequence_length:]
        
        # Reshape for LSTM: (1, sequence_length, 1)
        X = window.reshape((1, sequence_length, 1))
        
        # Make prediction
        y_pred_scaled = lstm_model.predict(X, verbose=0)[0, 0]
        
        # Inverse transform prediction
        y_pred = lstm_scaler.inverse_transform([[y_pred_scaled]])[0, 0]
        
        # Get the actual value (last value in window)
        actual_scaled = window[-1]
        actual = lstm_scaler.inverse_transform([[actual_scaled]])[0, 0]
        
        # Calculate error
        error = abs(actual - y_pred)
        
        # Simple threshold-based anomaly detection
        # In a real scenario, you'd want to track historical errors
        # For now, use a fixed threshold (e.g., 50W deviation)
        threshold = 50.0  # Adjust based on your data characteristics
        is_anomaly = error > threshold
        
        return y_pred, error, is_anomaly
        
    except Exception as e:
        print(f"Error in predict_with_lstm: {e}")
        return None, 0.0, False


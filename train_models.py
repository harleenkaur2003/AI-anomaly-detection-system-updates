# train_models.py

"""
Standalone script to train both LSTM and Isolation Forest models
Run this script once to train and save models, then use them in the Streamlit app
"""

import sys
import numpy as np
import pandas as pd
from datetime import datetime
from model import train_lstm_model, train_iso_forest_model


def generate_training_data(n_points=1000, seed=42):
    """
    Generate synthetic energy consumption data for training.
    Creates realistic patterns with daily cycles and some anomalies.
    """
    np.random.seed(seed)
    
    # Generate timestamps (15-minute intervals)
    start_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    time_stamps = pd.date_range(start_time, periods=n_points, freq="15min")
    
    # Base energy consumption with daily pattern
    hours = np.array([ts.hour for ts in time_stamps])
    # Lower consumption at night (0-6), higher during day (8-20)
    daily_pattern = 180 + 40 * np.sin((hours - 6) * np.pi / 12)
    daily_pattern = np.clip(daily_pattern, 150, 280)  # Keep within reasonable range
    
    # Add some randomness
    noise = np.random.normal(0, 20, n_points)
    
    # Combine base pattern with noise
    energy = daily_pattern + noise
    
    # Add some realistic anomalies (spikes and drops)
    n_anomalies = int(n_points * 0.03)  # ~3% anomalies
    anomaly_indices = np.random.choice(n_points, n_anomalies, replace=False)
    
    for idx in anomaly_indices:
        if np.random.random() > 0.5:
            # Spike anomaly
            energy[idx] += np.random.uniform(80, 150)
        else:
            # Drop anomaly
            energy[idx] -= np.random.uniform(60, 120)
            energy[idx] = max(energy[idx], 50)  # Don't go below 50W
    
    df = pd.DataFrame({
        "timestamp": time_stamps,
        "energy": energy
    })
    
    return df


def main():
    """Train both models using synthetic training data."""
    print("=" * 60)
    print("🤖 Hybrid Model Training: LSTM + Isolation Forest")
    print("=" * 60)
    
    # Generate synthetic training data
    print("\n📊 Generating synthetic training data...")
    n_points = 1000  # Generate 1000 data points for training
    training_df = generate_training_data(n_points=n_points)
    print(f"   Generated {len(training_df)} synthetic energy readings")
    print(f"   Energy range: {training_df['energy'].min():.1f}W - {training_df['energy'].max():.1f}W")
    print(f"   Mean energy: {training_df['energy'].mean():.1f}W")
    
    # Train Isolation Forest
    print("\n" + "=" * 60)
    print("🌲 Training Isolation Forest Model...")
    print("=" * 60)
    
    contamination = 0.03  # 3% expected outliers
    print(f"   Contamination rate: {contamination}")
    iso_model, message = train_iso_forest_model(
        training_df,
        contamination=contamination
    )
    
    if iso_model is not None:
        print(f"✅ {message}")
    else:
        print(f"❌ {message}")
        sys.exit(1)
    
    # Train LSTM Model
    print("\n" + "=" * 60)
    print("🧠 Training LSTM Model...")
    print("=" * 60)
    
    sequence_length = 60
    epochs = 50
    print(f"   Sequence length: {sequence_length}")
    print(f"   Training epochs: {epochs}")
    print("   This may take 30 seconds to 2 minutes...")
    
    lstm_model, lstm_scaler, message = train_lstm_model(
        training_df,
        sequence_length=sequence_length,
        epochs=epochs
    )
    
    if lstm_model is not None:
        print(f"✅ {message}")
    else:
        print(f"❌ {message}")
        sys.exit(1)
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 Training Summary")
    print("=" * 60)
    
    from model import load_lstm_model, load_iso_forest_model
    
    iso_model = load_iso_forest_model()
    lstm_model, lstm_scaler = load_lstm_model()
    
    print(f"   Isolation Forest: {'✅ Loaded' if iso_model is not None else '❌ Not found'}")
    print(f"   LSTM Model: {'✅ Loaded' if lstm_model is not None else '❌ Not found'}")
    
    print("\n" + "=" * 60)
    print("✨ Training complete! You can now run the Streamlit app.")
    print("   Run: streamlit run main.py")
    print("=" * 60)


if __name__ == "__main__":
    main()


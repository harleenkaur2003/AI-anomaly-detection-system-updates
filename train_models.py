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
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)
import matplotlib.pyplot as plt
import seaborn as sns
from model import detect_pattern_deviations
from sklearn.metrics import accuracy_score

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
    
    print("\n📊 Loading real dataset...")

    # Load CSV
    training_df = pd.read_csv(
        "data/smart_home_energy_consumption_large.csv"
    )

    # -------------------------------
    # Create timestamp column
    # -------------------------------
    training_df['timestamp'] = pd.to_datetime(
        training_df['Date'] + ' ' + training_df['Time']
    )

    # -------------------------------
    # Select energy column
    # -------------------------------
    training_df = training_df[['timestamp', 'Energy Consumption (kWh)']]

    # Rename column to match model expectation
    training_df.columns = ['timestamp', 'energy']

    # -------------------------------
    # Sort by time (VERY IMPORTANT for LSTM)
    # -------------------------------
    training_df = training_df.sort_values('timestamp')

    # -------------------------------
    # Remove missing values
    # -------------------------------
    training_df = training_df.dropna()

    # -------------------------------------------------
    # Create Ground Truth Labels (for evaluation)
    # -------------------------------------------------
    print("\n🏷️ Creating ground-truth anomaly labels...")

    np.random.seed(42)

    # initialize all as normal
    training_df['true_label'] = 0

    # mark 3% points as anomalies
    n_anomalies = int(0.03 * len(training_df))

    anomaly_indices = np.random.choice(
        training_df.index,
        size=n_anomalies,
        replace=False
    )

    training_df.loc[anomaly_indices, 'true_label'] = 1

    print(f"Created {n_anomalies} labeled anomalies for evaluation.")

    print(f"Loaded {len(training_df)} real energy readings")
    print(f"Energy range: {training_df['energy'].min():.2f} - {training_df['energy'].max():.2f}")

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
    
    print("\n📊 Evaluating Isolation Forest...")
    
    iso_predictions = iso_model.predict(
        training_df[['energy']]
    )

    # convert to binary
    # IF gives -1 anomaly, 1 normal
    y_pred_iso = np.where(iso_predictions == -1, 1, 0)
    y_true = training_df['true_label'].values

    print("\n📊 Evaluating Isolation Forest...")

    accuracy = accuracy_score(y_true, y_pred_iso)
    precision = precision_score(y_true, y_pred_iso)
    recall = recall_score(y_true, y_pred_iso)
    f1 = f1_score(y_true, y_pred_iso)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred_iso)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal","Anomaly"],
                yticklabels=["Normal","Anomaly"])

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Isolation Forest Confusion Matrix")
    plt.show()

    scores = iso_model.decision_function(
        training_df[['energy']]
    )

    fpr, tpr, _ = roc_curve(y_true, -scores)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()

    # Train LSTM Model
    print("\n" + "=" * 60)
    print("🧠 Training LSTM Model...")
    print("=" * 60)
    
    sequence_length = 100
    epochs = 20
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
    
    # =====================================================
    # Evaluate LSTM Model
    # =====================================================
    print("\n📊 Evaluating LSTM Model...")

    lstm_results = detect_pattern_deviations(
        lstm_model,
        lstm_scaler,
        training_df['energy'],
        sequence_length=100
    )

    # align ground truth
    y_true_lstm = training_df['true_label'].iloc[100:].values
    y_pred_lstm = lstm_results['is_anomaly'].astype(int).values

    # metrics
    accuracy_lstm = accuracy_score(y_true_lstm, y_pred_lstm)
    precision_lstm = precision_score(y_true_lstm, y_pred_lstm)
    recall_lstm = recall_score(y_true_lstm, y_pred_lstm)
    f1_lstm = f1_score(y_true_lstm, y_pred_lstm)

    print(f"LSTM Accuracy: {accuracy_lstm:.4f}")
    print(f"LSTM Precision: {precision_lstm:.4f}")
    print(f"LSTM Recall: {recall_lstm:.4f}")
    print(f"LSTM F1 Score: {f1_lstm:.4f}")

    # ===============================
    # ROC Curve for LSTM
    # ===============================

    print("\n📈 Generating LSTM ROC Curve...")

    # LSTM anomaly strength = prediction error
    lstm_scores = lstm_results['error'].values


    fpr_lstm, tpr_lstm, _ = roc_curve(y_true_lstm, lstm_scores)
    roc_auc_lstm = auc(fpr_lstm, tpr_lstm)

    plt.figure()
    plt.plot(fpr_lstm, tpr_lstm, label=f"LSTM (AUC = {roc_auc_lstm:.3f})")
    plt.plot([0,1],[0,1],'--')
    
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("LSTM ROC Curve")
    plt.legend()
    plt.show()

    # confusion matrix
    cm_lstm = confusion_matrix(y_true_lstm, y_pred_lstm)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm_lstm, annot=True, fmt="d", cmap="Greens",
                xticklabels=["Normal","Anomaly"],
                yticklabels=["Normal","Anomaly"])

    plt.title("LSTM Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # =====================================================
    # Hybrid Model Evaluation
    # =====================================================
    print("\n🤖 Evaluating Hybrid Model (LSTM + Isolation Forest)...")

    # ===============================
    # ROC Curve for Hybrid Model
    # ===============================

    print("\n📈 Generating Hybrid ROC Curve...")

    # align IF scores with LSTM sequence shift
    iso_scores_aligned = -scores[100:]   # negative because lower = anomaly

    # combine anomaly strengths
    hybrid_scores = np.maximum(
        lstm_scores,
        iso_scores_aligned
    )

    fpr_h, tpr_h, _ = roc_curve(y_true_lstm, hybrid_scores)
    roc_auc_h = auc(fpr_h, tpr_h)

    plt.figure()
    plt.plot(fpr_h, tpr_h, label=f"Hybrid (AUC = {roc_auc_h:.3f})")
    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Hybrid Model ROC Curve")
    plt.legend()
    plt.show()

    # align IF predictions with LSTM indices
    y_pred_iso_aligned = y_pred_iso[100:]

    # hybrid rule (OR fusion)
    y_pred_hybrid = np.logical_or(
        y_pred_iso_aligned,
        y_pred_lstm
    ).astype(int)

    accuracy_h = accuracy_score(y_true_lstm, y_pred_hybrid)
    precision_h = precision_score(y_true_lstm, y_pred_hybrid)
    recall_h = recall_score(y_true_lstm, y_pred_hybrid)
    f1_h = f1_score(y_true_lstm, y_pred_hybrid)

    print(f"Hybrid Accuracy: {accuracy_h:.4f}")
    print(f"Hybrid Precision: {precision_h:.4f}")
    print(f"Hybrid Recall: {recall_h:.4f}")
    print(f"Hybrid F1 Score: {f1_h:.4f}")

    cm_h = confusion_matrix(y_true_lstm, y_pred_hybrid)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm_h, annot=True, fmt="d", cmap="Purples",
                xticklabels=["Normal","Anomaly"],
                yticklabels=["Normal","Anomaly"])

    plt.title("Hybrid Model Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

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


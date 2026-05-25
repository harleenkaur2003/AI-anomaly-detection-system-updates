from model import train_iso_forest_model
from data_loader import load_training_data

print("Training Isolation Forest ONLY")

training_df = load_training_data()

# -------------------------------------------------
# Create Ground Truth Labels (for evaluation)
# -------------------------------------------------

np.random.seed(42)

# Create realistic anomalies
training_df['true_label'] = 0

for idx in anomaly_indices:
    if np.random.rand() > 0.5:
        training_df.loc[idx, 'energy'] += np.random.uniform(80, 150)  # spike
    else:
        training_df.loc[idx, 'energy'] -= np.random.uniform(60, 120)  # drop
    
    training_df.loc[idx, 'true_label'] = 1

model, message = train_iso_forest_model(
    training_df,
    contamination=0.03
)

print(message)
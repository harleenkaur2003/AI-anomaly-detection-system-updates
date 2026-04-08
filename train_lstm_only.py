from model import train_iso_forest_model
from data_loader import load_training_data

print("Training Isolation Forest ONLY")

training_df = load_training_data()

# -------------------------------------------------
# Create Ground Truth Labels (for evaluation)
# -------------------------------------------------

np.random.seed(42)

training_df['true_label'] = 0  # normal

# mark 3% anomalies
anomaly_indices = np.random.choice(
    training_df.index,
    size=int(0.03 * len(training_df)),
    replace=False
)

training_df.loc[anomaly_indices, 'true_label'] = 1

model, message = train_iso_forest_model(
    training_df,
    contamination=0.03
)

print(message)
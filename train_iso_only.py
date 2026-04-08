from model import train_iso_forest_model
from data_loader import load_training_data

print("Training Isolation Forest ONLY")

training_df = load_training_data()

model, message = train_iso_forest_model(
    training_df,
    contamination=0.03
)

print(message)
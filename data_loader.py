import pandas as pd

def load_training_data():
    print("📊 Loading dataset...")

    df = pd.read_csv(
        "data/smart_home_energy_consumption_large.csv"
    )

    # create timestamp
    df['timestamp'] = pd.to_datetime(
        df['Date'] + ' ' + df['Time']
    )

    # keep required columns
    df = df[['timestamp', 'Energy Consumption (kWh)']]
    df.columns = ['timestamp', 'energy']

    # sort for LSTM
    df = df.sort_values('timestamp')

    # remove nulls
    df = df.dropna()

    print(f"Dataset size: {len(df)}")

    return df
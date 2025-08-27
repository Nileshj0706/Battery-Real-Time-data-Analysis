import os
import time
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.losses import MeanSquaredError
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

# ========== PART 1: TRAINING ==========

def train_models():
    df = pd.read_csv('Battery_dataset.csv')
    features = ['cycle', 'chI', 'chV', 'chT', 'disI', 'disV', 'disT', 'BCt']
    targets = ['SOH', 'RUL']
    window_size = 5

    os.makedirs('models', exist_ok=True)

    for battery_id in df['battery_id'].unique():
        sub_df = df[df['battery_id'] == battery_id].sort_values('cycle')
        scaler_x = MinMaxScaler()
        scaler_y = MinMaxScaler()

        x_scaled = scaler_x.fit_transform(sub_df[features])
        y_scaled = scaler_y.fit_transform(sub_df[targets])

        X, y = [], []
        for i in range(len(sub_df) - window_size):
            X.append(x_scaled[i:i + window_size])
            y.append(y_scaled[i + window_size])

        X = np.array(X)
        y = np.array(y)

        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

        model = Sequential([
            LSTM(64, input_shape=(window_size, len(features))),
            Dense(32, activation='relu'),
            Dense(2)
        ])
        model.compile(optimizer='adam', loss=MeanSquaredError())
        model.fit(X_train, y_train, epochs=30, batch_size=16, verbose=0)

        model.save(f'models/model_{battery_id}.h5')
        joblib.dump(scaler_x, f'models/scaler_x_{battery_id}.save')
        joblib.dump(scaler_y, f'models/scaler_y_{battery_id}.save')


# ========== PART 2: PREDICTION LOOP ==========

def predict_and_append():
    input_df = pd.read_csv('new_input_battery.csv')
    output_file = 'battery_all_predictions_last_15.csv'
    features = ['cycle', 'chI', 'chV', 'chT', 'disI', 'disV', 'disT', 'BCt']
    window_size = 5

    # Create file if not present
    if not os.path.exists(output_file):
        pd.DataFrame(columns=features + ['battery_id', 'Predicted_SOH', 'Predicted_RUL', 'Actual_SOH', 'Actual_RUL']) \
            .to_csv(output_file, index=False)

    existing_df = pd.read_csv(output_file)
    all_predictions = []

    for battery_id in input_df['battery_id'].unique():
        sub_df = input_df[input_df['battery_id'] == battery_id].sort_values('cycle').reset_index(drop=True)

        if len(sub_df) < window_size + 1:
            continue

        # Find last predicted cycle
        if not existing_df.empty and battery_id in existing_df['battery_id'].values:
            last_cycle = existing_df[existing_df['battery_id'] == battery_id]['cycle'].max()
            next_cycle = last_cycle + 1
        else:
            next_cycle = 36  # start from 36 as requested

        # Ensure we have enough data for window
        index = sub_df[sub_df['cycle'] == next_cycle].index
        if len(index) == 0 or index[0] < window_size:
            continue  # Not enough data

        i = index[0]
        window_data = sub_df.iloc[i - window_size:i]
        actual_row = sub_df.iloc[i]

        model = load_model(f'models/model_{battery_id}.h5', custom_objects={'MeanSquaredError': MeanSquaredError()})
        scaler_x = joblib.load(f'models/scaler_x_{battery_id}.save')
        scaler_y = joblib.load(f'models/scaler_y_{battery_id}.save')

        x_scaled = scaler_x.transform(window_data[features])
        x_scaled = np.expand_dims(x_scaled, axis=0)

        y_pred_scaled = model.predict(x_scaled, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)[0]

        row = list(actual_row[features]) + [battery_id] + list(y_pred) + [actual_row['SOH'], actual_row['RUL']]
        all_predictions.append(row)

    if all_predictions:
        pred_df = pd.DataFrame(all_predictions, columns=features + ['battery_id', 'Predicted_SOH', 'Predicted_RUL', 'Actual_SOH', 'Actual_RUL'])
        pred_df.to_csv(output_file, mode='a', index=False, header=False)


# ========== MAIN LOOP ==========

if __name__ == "__main__":
    print("Training models...")
    train_models()
    print("Starting prediction loop (every 1 minutes)...")
    while True:
        try:
            predict_and_append()
            print("Prediction appended. Waiting for 1 minutes...")
        except Exception as e:
            print("Error during prediction:", e)
        time.sleep(60)  # 1 minutes

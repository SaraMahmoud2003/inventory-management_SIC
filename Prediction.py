import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('agg')  # Force non-interactive backend
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

def load_and_preprocess_data():
    try:
        data_path = 'data_set/noortech_timeseries_new.csv'
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found at {data_path}")

        df = pd.read_csv(data_path)
        print(f"Loaded data with columns: {list(df.columns)}")

        required_cols = ['product_id', 'date', 'quantity_sold']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' not in dataset")

        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['product_id', 'date'])

        # scale only target column
        scaler = MinMaxScaler()
        df['scaled_qty'] = scaler.fit_transform(df[['quantity_sold']])

        #remove outliers
        q = df['quantity_sold']
        upper = q.quantile(0.99)
        df['quantity_sold'] = np.clip(q, 0, upper)
        df['quantity_sold'] = np.log1p(df['quantity_sold'])


        print("Data preprocessing completed.")
        return df, scaler

    except Exception as e:
        print(f"Error loading and preprocessing data: {str(e)}")
        return None, None


def create_sequences(df, time_steps=21, output_steps=3):
    X, y = [], []

    for product_id, group in df.groupby("product_id"):
        series = group['scaled_qty'].values

        if len(series) < time_steps + output_steps:
            continue

        # produce sliding windows
        for i in range(len(series) - time_steps - output_steps + 1):
            X.append(series[i:i+time_steps])
            y.append(series[i+time_steps : i+time_steps+1])


    X = np.array(X).reshape(-1, time_steps, 1)
    y = np.array(y)

    return X, y


def build_lstm_model(time_steps, features):
    try:

        model = Sequential([
         LSTM(64, return_sequences=True, input_shape=(time_steps, 1), dropout=0.2, recurrent_dropout=0.2),
         LSTM(32, dropout=0.2, recurrent_dropout=0.2),
        Dense(32, activation='relu'),
        Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    except Exception as e:
        print(f"Error building LSTM model: {str(e)}")
        return None


def train_model(model, X_train, y_train, epochs=100, batch_size=2):
    """Train the LSTM model with reduced epochs for small datasets"""
    try:
        # For small datasets, use fewer epochs and smaller batch size
        if len(X_train) < 10:
            epochs = 10
            batch_size = 1

        early = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)

        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1
        )
        return history
    except Exception as e:
        print(f"Error training model: {str(e)}")
        return None

def evaluate_model(model, X_train, y_train, X_test, y_test, scaler):
    try:
        train_pred_scaled = model.predict(X_train)
        test_pred_scaled = model.predict(X_test)

        # inverse scaling per column
        train_pred = scaler.inverse_transform(train_pred_scaled)
        y_train_inv = scaler.inverse_transform(y_train)

        test_pred = scaler.inverse_transform(test_pred_scaled)
        y_test_inv = scaler.inverse_transform(y_test)

        print("\n--- ACCURACY METRICS ---")

        # metrics for prediction
        rmse = np.sqrt(mean_squared_error(y_test_inv[:, 0], test_pred[:, 0]))
        mae = mean_absolute_error(y_test_inv[:, 0], test_pred[:, 0])
        mape = np.mean(np.abs((y_test_inv[:, 0] - test_pred[:, 0]) / (y_test_inv[:, 0] + 1e-9))) * 100
        accuaricy = 100 - mape
        print(f"\n next Month Forecast:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE : {mae:.4f}")
        print(f"  MAPE: {mape:.2f}%")
        print(f"  Accuracy: {accuaricy:.2f}%")



        return train_pred, test_pred, y_train_inv, y_test_inv

    except Exception as e:
        print(f"Error evaluating model: {str(e)}")
        return None, None, None, None


def save_model(model, scaler, filepath='trained_model.pkl'):
    """Save the trained model and scaler"""
    try:
        model_data = {
            'model': model,
            'scaler': scaler
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved successfully to {filepath}")
        return True
    except Exception as e:
        print(f"Error saving model: {str(e)}")
        return False

def create_visualization(df, train_predict, test_predict, y_train_inv, y_test_inv):
    """Create and save visualization plots"""
    try:
        plt.figure(figsize=(12, 6))

        train_size = len(train_predict)

        # Plot only the first output timestep (next month)
        plt.plot(range(train_size), y_train_inv[:, 0], label='Actual (Train)', color='blue', marker='o')
        plt.plot(range(train_size), train_predict[:, 0], label='Predicted (Train)', color='red', marker='s')

        if test_predict is not None and y_test_inv is not None:
            test_size = len(test_predict)
            plt.plot(range(train_size, train_size + test_size), y_test_inv[:, 0],
                     label='Actual (Test)', color='green', marker='o')
            plt.plot(range(train_size, train_size + test_size), test_predict[:, 0],
                     label='Predicted (Test)', color='orange', marker='s')

        plt.title('LSTM Model: Actual vs Predicted (Next Month)', fontsize=16, fontweight='bold')
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Quantity Sold', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_path = 'static/sales_prediction_plot.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"Visualization saved to {plot_path}")
        return True

    except Exception as e:
        print(f"Error creating visualization: {str(e)}")
        return False

def predict_future_month(model, df, scaler, time_steps=24):
    results = []

    for product_id, group in df.groupby("product_id"):
        series = group['scaled_qty'].values

        if len(series) < time_steps:
            continue

        last_window = series[-time_steps:].reshape(1, time_steps, 1)
        pred_scaled = model.predict(last_window)[0]

        pred_real = scaler.inverse_transform(pred_scaled.reshape(-1,1)).flatten()
        pred_real = np.round(pred_real).astype(int)

        results.append([product_id, pred_real[0]])

    return pd.DataFrame(results, columns=["product_id", "next_month"])



def main():
    print("Loading and preprocessing data...")
    df, scaler = load_and_preprocess_data()
    if df is None:
        exit()

    time_steps = 21
    output_steps = 3

    print("Creating sequences...")
    X, y = create_sequences(df, time_steps=time_steps, output_steps=output_steps)

    print(f"Sequences generated: {len(X)}")
    if len(X) < 20:
        print("Not enough training sequences.")
        exit()

    # train-test split
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print("Building model...")
    model = build_lstm_model(time_steps, 1)

    print("Training model...")
    model.fit(X_train, y_train, epochs=60, batch_size=8, validation_split=0.2)

    print("Evaluating model...")
    train_pred, test_pred, y_train_inv, y_test_inv = evaluate_model(model, X_train, y_train, X_test, y_test, scaler)

    print("Predicting future month per product...")
    results = predict_future_month(model, df, scaler, time_steps=time_steps)
    results.to_csv("future_month_forecast.csv", index=False)

    print("Saved predictions to future_month_forecast.csv")
    print("Saving model...")
    save_model(model, scaler)
    create_visualization(df, train_pred, test_pred, y_train_inv, y_test_inv)

    return True



 

if __name__ == "__main__":
    success = main()
    if success:
        print("Model training process completed successfully!")
    else:
        print("Model training process failed!")




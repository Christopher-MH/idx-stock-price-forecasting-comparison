import sys
import hashlib
import json
from datetime import datetime, timedelta
from time import perf_counter
from tqdm.auto import tqdm
from pathlib import Path
utils_path = Path(__file__).parent.parent.parent / "utils"
sys.path.append(str(utils_path))

from data_splitting import split
from evaluation import evaluate

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import backend as K

def list_ticker_name(tickers, processed_dataset_path):
    for f in Path(processed_dataset_path).glob("*.csv"):
        tickers.append(f.name)

def load_data(ticker, processed_dataset_path):
    dataset = pd.read_csv(processed_dataset_path / ticker, parse_dates=["time"], index_col="time")
    training_data, validation_data, testing_data = split(dataset[["open", "high", "low", "close", "Volume"]])
    return dataset, training_data, validation_data, testing_data

def minmax_scaling(training_data, validation_data, testing_data):
    scaler = MinMaxScaler()
    training_scaled = scaler.fit_transform(training_data)
    validation_scaled = scaler.transform(validation_data)
    testing_scaled = scaler.transform(testing_data)
    return training_scaled, validation_scaled, testing_scaled, scaler

def create_windows(dataset, window_size):
    X, y = [], []
    for i in range(len(dataset) - window_size):
        X.append(dataset[i : i + window_size])
        y.append(dataset[i + window_size, 3])
    return np.array(X), np.array(y)

def build_model(window_size):
    model = Sequential()
    model.add(LSTM(128, return_sequences = True, input_shape = (window_size, 5)))
    model.add(Dropout(0.1))
    model.add(LSTM(128, return_sequences = False))
    model.add(Dropout(0.1))
    model.add(Dense(1))
    model.compile(optimizer = 'adam', loss = 'mse')
    return model

def plot_results(dataset, ticker_name, testing_data, real_predictions, window_size):
    context_days = 30
    prediction_dates = testing_data.index
    recent_history = dataset["close"].iloc[-(len(testing_data) + context_days):]

    plt.figure(figsize = (14, 6), constrained_layout = True)
    plt.plot(recent_history.index, recent_history.values, label = "Actual", color = "black", linewidth = 1)
    plt.plot(prediction_dates, real_predictions, label = "Predicted", color = "red", linewidth = 1.5, linestyle = "--")
    plt.axvline(x = testing_data.index[0], color = "blue", linestyle = ":", alpha = 0.5, label = "Training cutoff")

    plt.title(f"LSTM - {ticker_name} Daily Price Prediction")
    plt.xlabel("Date")
    plt.ylabel("Closing Price")
    plt.legend()

    plt.grid(True, alpha = 0.3)

    target_path = Path(__file__).parent.parent.parent / "results" / "plots" / "LSTM"
    target_path.mkdir(parents = True, exist_ok = True)
    plt.savefig(target_path / f"{ticker_name}.png", dpi = 150)
    plt.close()

def lstm():
    run_started = perf_counter()
    tickers = []
    results = []

    processed_dataset_path = Path(__file__).parent.parent.parent / "dataset" / "processed"
    list_ticker_name(tickers, processed_dataset_path)
    target_path = Path(__file__).parent.parent.parent / "results"
    target_path.mkdir(parents = True, exist_ok = True)
    checkpoint_path = target_path / "LSTM_checkpoint.json"
    # Only resume results produced by this script with the same input files.
    signature = hashlib.sha256(Path(__file__).read_bytes())
    for ticker in sorted(tickers):
        signature.update(ticker.encode())
        signature.update((processed_dataset_path / ticker).read_bytes())
    signature = signature.hexdigest()
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        if checkpoint["signature"] == signature:
            results = checkpoint["results"]
        else:
            tqdm.write("Script or data changed; starting a new LSTM run.")
    completed = {row["ticker"] for row in results}
    pending = [t for t in tickers if Path(t).stem not in completed]
    if results:
        save_results(results, target_path)
    tqdm.write(f"Resuming {len(completed)}/{len(tickers)} completed stocks. "
               "Completion estimates use this session's runtime (local timezone).")
    stocks = tqdm(total = len(tickers), initial = len(completed),
                  desc = "LSTM stocks", unit = "stock")
    for stock_index, ticker in enumerate(pending):
        stock_started = perf_counter()
        stocks.set_description(f"LSTM stocks | {Path(ticker).stem}")
        dataset, training_data, validation_data, testing_data = load_data(ticker, processed_dataset_path)

        training_scaled, validation_scaled, testing_scaled, scaler = minmax_scaling(training_data, validation_data, testing_data)

        window_size = 40
        retrain_every = 1

        full_scaled = np.concatenate([training_scaled, validation_scaled, testing_scaled])
        val_len = len(validation_scaled)
        test_start = len(training_scaled) + val_len

        # Window i predicts row i + window_size. Cache once, then slice by
        # target date; future windows are never passed to fit or validation.
        X_all, y_all = create_windows(full_scaled, window_size)

        predictions = []
        days = tqdm(range(test_start, len(full_scaled), retrain_every),
                    desc = f"{Path(ticker).stem} testing day", unit = "day", leave = False)
        for start in days:
            end = min(start + retrain_every, len(full_scaled))
            days.set_description(
                f"{Path(ticker).stem} day {start - test_start + 1}/{len(testing_data)} "
                f"({testing_data.index[start - test_start]:%Y-%m-%d})")

            train_stop = start - val_len - window_size
            validation_stop = start - window_size
            X_training, y_training = X_all[:train_stop], y_all[:train_stop]
            X_validation = X_all[train_stop:validation_stop]
            y_validation = y_all[train_stop:validation_stop]

            # Release Keras bookkeeping between independent daily models.
            K.clear_session()
            model = build_model(window_size)
            early_stop = EarlyStopping(monitor = 'val_loss', patience = 10, restore_best_weights = True)
            model.fit(
                X_training, y_training,
                validation_data = (X_validation, y_validation),
                epochs = 100,
                batch_size = 32,
                callbacks = [early_stop],
                verbose = 0
            )

            X_block = X_all[start - window_size:end - window_size]
            # A daily block is a single sample; avoid predict's data adapter
            # and per-model prediction graph. Dropout stays disabled.
            predictions.append(model(X_block, training = False).numpy())
            del early_stop, model
            elapsed = perf_counter() - run_started
            stock_fraction = (end - test_start) / len(testing_data)
            remaining = elapsed / (stock_index + stock_fraction) * (
                len(pending) - stock_index - stock_fraction)
            finish = datetime.now().astimezone() + timedelta(seconds = remaining)
            stocks.set_postfix(
                runtime = str(timedelta(seconds = int(elapsed))),
                remaining = str(timedelta(seconds = int(remaining))),
                finish = finish.strftime("%Y-%m-%d %H:%M %Z"))

        predictions = np.concatenate(predictions)
        y_testing = testing_scaled[:, 3]

        temp_prediction = np.zeros((len(predictions), 5))
        temp_prediction[:, 3] = predictions[:, 0]
        real_predictions = scaler.inverse_transform(temp_prediction)[:, 3]

        temp_actual = np.zeros((len(y_testing), 5))
        temp_actual[:, 3] = y_testing
        real_actuals = scaler.inverse_transform(temp_actual)[:, 3]

        mae, mse, rmse, mape = evaluate(real_predictions, real_actuals)

        ticker_name = ticker.replace(".csv", "")
        results.append({
            "ticker": ticker_name,
            "model": "LSTM",
            "MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE": mape,
            "parameter": f"window = {window_size}, units = 128, layers = 2, dropout = 0.1",
        })

        plot_results(dataset, ticker_name, testing_data, real_predictions, window_size)
        # Commit only fully evaluated and plotted stocks. Atomic replacement
        # keeps the previous checkpoint intact if a write is interrupted.
        temporary = checkpoint_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"signature": signature, "results": results}, indent = 2))
        temporary.replace(checkpoint_path)
        save_results(results, target_path)
        stocks.update(1)
        tqdm.write(f"{ticker_name} checkpoint saved | stock runtime "
                   f"{timedelta(seconds = int(perf_counter() - stock_started))}")

    stocks.close()
    tqdm.write(f"LSTM finished | session runtime {timedelta(seconds = int(perf_counter() - run_started))}")

def save_results(results, target_path):
    temporary = target_path / "LSTM_evaluation.csv.tmp"
    pd.DataFrame(results).to_csv(temporary, index = False)
    temporary.replace(target_path / "LSTM_evaluation.csv")

if __name__ == "__main__":
    lstm()

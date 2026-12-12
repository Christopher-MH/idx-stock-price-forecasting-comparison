"""Final Transformer testing: fresh-model daily retraining, matching LSTM/GRU at 76ad4b7."""
import argparse
import ast
import sys
import shutil
import hashlib
import json
from pathlib import Path
import random
import time
from datetime import datetime, timedelta
from tqdm.auto import tqdm

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

from data_splitting import split
from evaluation import evaluate

FEATURES = ["open", "high", "low", "close", "Volume"]
METRICS = ["MAE", "MSE", "RMSE", "MAPE"]
ROOT = Path(__file__).resolve().parents[2]
RUN_NAME = "lstm_gru_matched_v3_standalone"


class RunProgress:
    """Elapsed session time and ETA based on newly trained fits, excluding cache hits."""
    def __init__(self, total, description):
        self.started = time.perf_counter()
        self.fit_seconds = 0.0
        self.new_fits = 0
        self.bar = tqdm(total=total, desc=description, unit="fit")

    def update(self, description, seconds=None):
        self.bar.set_description(description, refresh=False)
        if seconds is not None:
            self.fit_seconds += seconds
            self.new_fits += 1
        self.bar.update(1)
        status = dict(runtime=str(timedelta(seconds=int(time.perf_counter() - self.started))))
        if self.new_fits:
            remaining = self.fit_seconds / self.new_fits * (self.bar.total - self.bar.n)
            status.update(remaining=str(timedelta(seconds=int(remaining))),
                          finish=(datetime.now().astimezone() + timedelta(seconds=remaining)).strftime(
                              "%Y-%m-%d %H:%M %Z"))
        else:
            status["remaining"] = "estimating (cached fits)"
        self.bar.set_postfix(status)

    def close(self):
        self.bar.close()
        tqdm.write(f"Session runtime: {timedelta(seconds=int(time.perf_counter() - self.started))}")


def write_csv(frame, path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, **kwargs)
    temporary.replace(path)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset/processed")
    default_root = (Path("/kaggle/working") / ("transformer_" + RUN_NAME)
                    if Path("/kaggle/working").is_dir()
                    else ROOT / "tuning/TRANSFORMER/results" / RUN_NAME)
    parser.add_argument("--output-root", type=Path, default=default_root)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=0,
                        help="Keras epoch output; fit-level progress always prints.")
    return parser.parse_args()


def tensorflow(seed=None):
    import tensorflow as tf
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    if seed is not None:
        # Match LSTM/GRU: set once at startup, not before every model.
        np.random.seed(seed)
        tf.random.set_seed(seed)
        random.seed(seed)
    print("TensorFlow:", tf.__version__, "GPU:", tf.config.list_physical_devices("GPU"), flush=True)
    return tf


def configurations():
    configs = []
    for window in [20, 40, 60]:
        for units in [32, 64, 128]:
            for layers in [1, 2, 3]:
                for dropout in [0.1, 0.2, 0.3, 0.4]:
                    configs.append(dict(name=f"W{window}_U{units}_L{layers}_D{dropout}",
                                        window=window, units=units, layers=layers, dropout=dropout))
    return configs


def load_data(path):
    dataset = pd.read_csv(path, parse_dates=["time"], index_col="time")[FEATURES].astype(float)
    if (not dataset.index.is_monotonic_increasing or dataset.index.has_duplicates
            or dataset.index.hasnans or not np.isfinite(dataset.to_numpy()).all()):
        raise ValueError(f"Expected chronological, unique, finite OHLCV data: {path}")
    training, validation, testing = split(dataset)
    return dataset, training, validation, testing


def minmax_scaling(training, validation, testing):
    scaler = MinMaxScaler()
    return (scaler.fit_transform(training), scaler.transform(validation),
            scaler.transform(testing), scaler)


def create_windows(dataset, window_size):
    X, y = [], []
    for i in range(len(dataset) - window_size):
        X.append(dataset[i:i + window_size])
        y.append(dataset[i + window_size, 3])
    return np.array(X), np.array(y)


def restore_close(predictions, scaler):
    values = np.zeros((len(predictions), len(FEATURES)))
    values[:, 3] = np.asarray(predictions).reshape(-1)
    return scaler.inverse_transform(values)[:, 3]


def scores(predictions, actuals):
    if (len(predictions) != len(actuals) or not len(actuals)
            or not np.isfinite(predictions).all() or not np.isfinite(actuals).all()
            or (np.asarray(actuals) <= 0).any()):
        raise ValueError("Invalid price predictions/targets.")
    return dict(zip(METRICS, map(float, evaluate(predictions, actuals))))


def build_model(window_size, units, layers, dropout, keras):
    @keras.utils.register_keras_serializable(package="IDXMatched")
    class LearnedPositionEmbedding(keras.layers.Layer):
        def __init__(self, window, width, **kwargs):
            super().__init__(**kwargs)
            self.window, self.width = window, width

        def build(self, input_shape):
            self.positions = self.add_weight(name="positions", shape=(self.window, self.width),
                                             initializer="random_normal", trainable=True)
            super().build(input_shape)

        def call(self, inputs):
            return inputs + self.positions[None, :, :]

        def get_config(self):
            return {**super().get_config(), "window": self.window, "width": self.width}

    inputs = keras.Input(shape=(window_size, 5))
    x = keras.layers.Dense(units)(inputs)
    x = LearnedPositionEmbedding(window_size, units)(x)
    for _ in range(layers):
        attention = keras.layers.MultiHeadAttention(num_heads=2, key_dim=units // 2,
                                                    dropout=dropout)(x, x)
        x = keras.layers.LayerNormalization(epsilon=1e-6)(x + keras.layers.Dropout(dropout)(attention))
        ff = keras.layers.Dense(2 * units, activation="relu")(x)
        ff = keras.layers.Dropout(dropout)(ff)
        ff = keras.layers.Dense(units)(ff)
        x = keras.layers.LayerNormalization(epsilon=1e-6)(x + ff)
    x = keras.layers.Dense(32, activation="relu")(x[:, -1, :])
    x = keras.layers.Dropout(dropout)(x)
    model = keras.Model(inputs, keras.layers.Dense(1)(x))
    model.compile(optimizer="adam", loss="mse", jit_compile=False)
    return model


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol_digest():
    # Compare the duplicated model/data/training implementation across both scripts.
    # Each runner is also hashed in full for its own checkpoint validation.
    names = {"configurations", "load_data", "minmax_scaling", "create_windows",
             "restore_close", "scores", "build_model", "train_model"}
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    nodes = sorted((node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name in names),
                   key=lambda node: node.name)
    if len(nodes) != len(names):
        raise ValueError("Missing protocol function.")
    payload = ast.dump(ast.Module(body=nodes, type_ignores=[]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def settings(data_dir, stage, tf_version, config=None):
    # Preserve glob order, as the recurrent scripts do; startup-only seeding is order-sensitive.
    frames = {p.stem: load_data(p)[0] for p in Path(data_dir).glob("*.csv")}
    if len(frames) != 10:
        raise ValueError(f"Expected ten stock datasets, found {len(frames)}.")
    hashes = {}
    for ticker, frame in frames.items():
        hashes[ticker] = hashlib.sha256(frame.index.to_numpy(dtype="datetime64[ns]").astype("<i8").tobytes()
                                       + frame.to_numpy(dtype="<f8").tobytes()).hexdigest()
    record = dict(protocol=RUN_NAME, reference_commit="76ad4b7", stage=stage,
                  tickers=list(frames), data_sha256=hashes, features=FEATURES, split=[0.8, 0.1, 0.1],
                  target="minmax_scaled_close", volume="raw", optimizer="adam", learning_rate=0.001,
                  loss="mse", epochs=100, batch_size=32, shuffle=True, patience=10,
                  seed=1 if stage == "tuning" else None,
                  seed_policy="once_at_start" if stage == "tuning" else "not_explicitly_seeded",
                  validation="within_validation_split" if stage == "tuning" else "rolling_original_validation_length",
                  retrain_every=None if stage == "tuning" else 1, jit_compile=False,
                  tensorflow=tf_version, protocol_sha256=protocol_digest(),
                  split_sha256=digest(ROOT / "utils/data_splitting.py"),
                  evaluation_sha256=digest(ROOT / "utils/evaluation.py"),
                  configurations=configurations() if stage == "tuning" else config)
    return record


def guard_settings(folder, record):
    path = folder / "settings.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError(f"Settings/data changed at {folder}. Use a different --output-root.")
    write_json(path, record)


def cached_result(folder, signature):
    path = folder / "result.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if record["signature"] != signature:
        raise ValueError(f"Cached fit settings changed: {folder}")
    for name, expected in record["files_sha256"].items():
        if not (folder / name).is_file() or digest(folder / name) != expected:
            raise ValueError(f"Incomplete/corrupt completed cache: {folder / name}. Restore its backup.")
    return record["row"]


def train_model(config, training, validation, folder, keras, verbose):
    folder.mkdir(parents=True, exist_ok=True)
    # No per-fit reseeding. Release previous graphs, preserving the startup seed policy.
    keras.backend.clear_session()
    model = build_model(config["window"], config["units"], config["layers"], config["dropout"], keras)
    start = time.perf_counter()
    history = model.fit(*training, validation_data=validation, epochs=100, batch_size=32,
                        shuffle=True, verbose=verbose,
                        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                                restore_best_weights=True)])
    seconds = time.perf_counter() - start
    if not all(np.isfinite(history.history[k]).all() for k in ["loss", "val_loss"]):
        raise ValueError(f"Non-finite loss at {folder}")
    model.save_weights(folder / "best.weights.h5")
    pd.DataFrame(history.history).rename_axis("epoch").to_csv(folder / "history.csv")
    return model, {"Epochs": len(history.history["loss"]),
                   "Best Epoch": int(np.argmin(history.history["val_loss"]) + 1),
                   "Fit Seconds": seconds, "Parameters": int(model.count_params())}


def save_result(folder, signature, row, extra_files=()):
    files = ["best.weights.h5", "history.csv", *extra_files]
    write_json(folder / "result.json", dict(signature=signature, row=row,
                                           files_sha256={name: digest(folder / name) for name in files}))


def scaler_state(scaler):
    return dict(features=FEATURES, feature_range=list(scaler.feature_range),
                **{k: getattr(scaler, k).tolist() for k in
                   ["min_", "scale_", "data_min_", "data_max_", "data_range_"]})


def selected_configuration(output_root):
    folder = output_root / "tuning"
    selection = json.loads((folder / "selection.json").read_text())
    for name, field in [("settings.json", "settings_sha256"),
                        ("transformer_tuning_full.csv", "validation_sha256"),
                        ("transformer_tuning_ranked.csv", "ranking_sha256")]:
        if digest(folder / name) != selection[field]:
            raise ValueError(f"Tuning selection inputs changed: {name}")
    chosen = selection["selected"]
    tuning_settings = json.loads((folder / "settings.json").read_text())
    if chosen not in tuning_settings["configurations"]:
        raise ValueError("Selected configuration was not part of this tuning run.")
    winner = pd.read_csv(folder / "transformer_tuning_ranked.csv").iloc[0]
    if (winner["config"] != chosen["name"]
            or any(float(winner[key]) != chosen[key] for key in ["window", "units", "layers", "dropout"])):
        raise ValueError("Selected configuration does not match the validation winner.")
    return chosen, tuning_settings


def plot_results(dataset, ticker, predictions, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    context = dataset.loc[dataset.index < predictions.time.iloc[0]].tail(30)
    actual = pd.concat([context.close.rename("actual"), predictions.set_index("time").actual])
    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    ax.plot(actual.index, actual.values, label="Actual", color="black", linewidth=1)
    ax.plot(predictions.time, predictions.predicted, label="Predicted", color="red", linestyle="--")
    ax.axvline(predictions.time.iloc[0], color="blue", linestyle=":", label="Test start")
    ax.set(title=f"Transformer - {ticker} Daily Retraining", xlabel="Date", ylabel="Closing Price")
    ax.legend()
    ax.grid(alpha=0.3)
    folder = output_path / "plots"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / (ticker + ".png"), dpi=150)
    plt.close(fig)


def transformer(data_dir, output_root, tf, verbose=0):
    config, tuning_settings = selected_configuration(output_root)
    output_path = output_root / "testing"
    record = settings(data_dir, "testing", tf.__version__, config)
    for field in ["data_sha256", "features", "tickers", "protocol_sha256", "tensorflow",
                  "split_sha256", "evaluation_sha256"]:
        if record[field] != tuning_settings[field]:
            raise ValueError(f"Testing does not match completed tuning: {field}")
    record["selection_sha256"] = digest(output_root / "tuning/selection.json")
    record["runner_sha256"] = digest(__file__)
    guard_settings(output_path, record)
    print("Testing output:", output_path.resolve(), flush=True)
    settings_hash = digest(output_path / "settings.json")
    evaluation, daily_results, model_manifest = [], [], []
    print("Selected configuration:", config, flush=True)
    total_days = sum(len(load_data(data_dir / (ticker + ".csv"))[3])
                     for ticker in record["tickers"])
    progress = RunProgress(total_days, "Transformer testing")
    stocks = tqdm(record["tickers"], desc="Transformer stocks", unit="stock")
    for ticker in stocks:
        stocks.set_description(f"Transformer stocks | {ticker}")
        dataset, training, validation, testing = load_data(data_dir / (ticker + ".csv"))
        training_scaled, validation_scaled, testing_scaled, scaler = minmax_scaling(
            training, validation, testing)
        full_scaled = np.concatenate([training_scaled, validation_scaled, testing_scaled])
        val_len = len(validation_scaled)
        test_start = len(training_scaled) + val_len
        # Cache windows once; slices below retain the recurrent scripts' exact boundaries.
        X_all, y_all = create_windows(full_scaled, config["window"])
        stock_rows = []
        days = tqdm(range(test_start, len(full_scaled)), desc=f"{ticker} testing day",
                    unit="day", leave=False)
        for start in days:
            date = dataset.index[start].strftime("%Y-%m-%d")
            label = f"{ticker} day {start - test_start + 1}/{len(testing)} ({date})"
            days.set_description(label)
            folder = output_path / "fits" / ticker / date
            signature = dict(settings_sha256=settings_hash, config=config, ticker=ticker, date=date)
            row = cached_result(folder, signature)
            cached = row is not None
            if row is None:
                train_stop = start - val_len - config["window"]
                validation_stop = start - config["window"]
                train_windows = (X_all[:train_stop], y_all[:train_stop])
                validation_windows = (X_all[train_stop:validation_stop], y_all[train_stop:validation_stop])
                X_block = X_all[validation_stop:validation_stop + 1]
                model, training_info = train_model(config, train_windows, validation_windows,
                                                               folder, tf.keras, verbose)
                predicted = float(restore_close(model(X_block, training=False).numpy(), scaler)[0])
                row = dict(time=date, ticker=ticker, actual=float(dataset.close.iloc[start]),
                           predicted=predicted, naive=float(dataset.close.iloc[start - 1]), **training_info)
                if not np.isfinite(predicted):
                    raise ValueError(f"Non-finite forecast: {ticker} {date}")
                extra = []
                if start == len(full_scaled) - 1:
                    model.save(folder / "model.keras")
                    extra = ["model.keras"]
                save_result(folder, signature, row, extra)
                del model
            if (row["time"] != date or row["actual"] != float(dataset.close.iloc[start])
                    or row["naive"] != float(dataset.close.iloc[start - 1])):
                raise ValueError(f"Cached dates/prices differ: {folder}")
            stock_rows.append(row)
            daily_results.append(row)
            write_csv(pd.DataFrame(daily_results), output_path / "daily_test_runs.csv", index=False)
            progress.update(label, None if cached else row["Fit Seconds"])
        predictions = pd.DataFrame(stock_rows)
        predictions["time"] = pd.to_datetime(predictions.time)
        if not pd.DatetimeIndex(predictions.time).equals(testing.index):
            raise ValueError("Forecast dates do not match all test observations.")
        parameter = (f"window = {config['window']}, units = {config['units']}, layers = {config['layers']}, "
                     f"dropout = {config['dropout']}, heads = 2, ff_dim = {2 * config['units']}, "
                     "retrain_every = 1, final_seed = None")
        evaluation.append(dict(ticker=ticker, model="TRANSFORMER",
                               **scores(predictions.predicted.to_numpy(), predictions.actual.to_numpy()),
                               parameter=parameter))
        destination = output_path / "predictions"
        destination.mkdir(exist_ok=True)
        predictions[["time", "actual", "predicted", "naive"]].to_csv(destination / (ticker + ".csv"), index=False)
        write_csv(pd.DataFrame(evaluation), output_path / "TRANSFORMER_evaluation.csv", index=False)
        model_folder = output_path / "models" / ticker
        model_folder.mkdir(parents=True, exist_ok=True)
        for name in ["model.keras", "best.weights.h5", "history.csv"]:
            shutil.copy2(folder / name, model_folder / name)
        write_json(model_folder / "scaler.json", scaler_state(scaler))
        hashes = {name: digest(model_folder / name)
                  for name in ["model.keras", "best.weights.h5", "history.csv", "scaler.json"]}
        write_json(model_folder / "model_metadata.json", dict(
            config=config, ticker=ticker, features=FEATURES, last_forecast_date=date,
            model_scope="last_test_day_fit_not_a_full_dataset_refit", seed=None,
            scaler_fitted_on="original_training_split", validation_observations=val_len,
            training_observations=len(full_scaled) - 1 - val_len,
            files_sha256=hashes, settings_sha256=settings_hash))
        model_manifest.append(dict(ticker=ticker, last_forecast_date=date,
                                   model_path=f"models/{ticker}/model.keras", model_sha256=hashes["model.keras"]))
        plot_results(dataset, ticker, predictions, output_path)
        write_json(output_path / "stock_checkpoints" / (ticker + ".json"),
                              dict(ticker=ticker, settings_sha256=settings_hash, result=evaluation[-1],
                                   completed_days=len(stock_rows)))
        tqdm.write(f"{ticker}: stock checkpoint saved ({len(stock_rows)} test days).")
    progress.close()
    pd.DataFrame(model_manifest).to_csv(output_path / "model_manifest.csv", index=False)
    result = pd.DataFrame(evaluation)
    summary = result[METRICS].mean().to_dict()
    naive = []
    for ticker in record["tickers"]:
        p = pd.read_csv(output_path / "predictions" / (ticker + ".csv"))
        naive.append(scores(p.naive.to_numpy(), p.actual.to_numpy()))
    pd.DataFrame([dict(method="transformer_daily_retraining", **summary),
                  dict(method="persistence", **pd.DataFrame(naive).mean().to_dict())]).to_csv(
                      output_path / "comparison_averages.csv", index=False)
    write_json(output_path / "completed.json", dict(stocks=len(evaluation), daily_fits=len(daily_results),
                                                               selected=config, mean_test_metrics=summary))
    print("\nFinal test results:\n" + result.to_csv(index=False), flush=True)
    print("Mean test metrics:", summary, "\nTesting files:", output_path, flush=True)
    return result


if __name__ == "__main__":
    args = arguments(__doc__)
    # Match the fetched final LSTM/GRU scripts: no explicit final-testing seed.
    transformer(args.data_dir, args.output_root, tensorflow(), args.verbose)

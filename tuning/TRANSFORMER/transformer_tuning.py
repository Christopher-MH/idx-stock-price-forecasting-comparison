"""108-trial Transformer tuning matching the LSTM/GRU validation search at 76ad4b7."""
import argparse
import ast
import sys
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


def run_config(config, tickers, data_dir, output_path, settings_hash, keras, verbose, progress=None):
    rows = []
    for ticker in tickers:
        folder = output_path / "fits" / config["name"] / ticker
        signature = dict(settings_sha256=settings_hash, config=config, ticker=ticker)
        row = cached_result(folder, signature)
        if row is not None:
            rows.append(row)
            if progress is not None:
                progress.update(f"{config['name']} | {ticker} (cached)")
            continue
        _, training, validation, testing = load_data(data_dir / (ticker + ".csv"))
        training_scaled, validation_scaled, _, scaler = minmax_scaling(training, validation, testing)
        window = config["window"]
        X_training, y_training = create_windows(training_scaled, window)
        # Match recurrent tuning: no preceding training context in validation windows.
        X_validation, y_validation = create_windows(validation_scaled, window)
        if not len(X_validation):
            raise ValueError(f"Validation split is shorter than window {window}: {ticker}")
        if progress is not None:
            progress.bar.set_description(f"{config['name']} | {ticker}")
        model, training_info = train_model(
            config, (X_training, y_training), (X_validation, y_validation), folder, keras, verbose)
        predictions = restore_close(model.predict(X_validation, verbose=0), scaler)
        actual = restore_close(y_validation, scaler)
        row = dict(config=config["name"], **{k: config[k] for k in ["window", "units", "layers", "dropout"]},
                   ticker=ticker, **scores(predictions, actual), **training_info,
                   seed=1, split="validation", Validation_Observations=len(actual))
        pd.DataFrame(dict(time=validation.index[window:], actual=actual, predicted=predictions)).to_csv(
            folder / "validation_predictions.csv", index=False)
        save_result(folder, signature, row, ["validation_predictions.csv"])
        rows.append(row)
        del model
        if progress is not None:
            progress.update(f"{config['name']} | {ticker}", row["Fit Seconds"])
    return rows


def plot_top(top, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    ax.bar(top.config, top.MAPE, color="steelblue")
    ax.set(title="Transformer Tuning - Top 5 by Mean Validation MAPE",
           xlabel="Configuration", ylabel="Average MAPE (%)")
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(output_path / "transformer_tuning_top5.png", dpi=150)
    plt.close(fig)


def transformer_tuning(data_dir, output_root, tf, verbose=0):
    output_path = output_root / "tuning"
    record = settings(data_dir, "tuning", tf.__version__)
    record["runner_sha256"] = digest(__file__)
    guard_settings(output_path, record)
    print("Tuning output:", output_path.resolve(), flush=True)
    print(f"Search budget: {len(record['configurations'])} configurations x {len(record['tickers'])} stocks", flush=True)
    settings_hash = digest(output_path / "settings.json")
    rows = []
    progress = RunProgress(len(record["configurations"]) * len(record["tickers"]),
                                      "Transformer tuning")
    for i, config in enumerate(record["configurations"], 1):
        rows.extend(run_config(config, record["tickers"], data_dir, output_path,
                               settings_hash, tf.keras, verbose, progress))
        write_csv(pd.DataFrame(rows), output_path / "transformer_tuning_full.csv", index=False)
    progress.close()
    df = pd.DataFrame(rows)
    expected = {(c["name"], t) for c in record["configurations"] for t in record["tickers"]}
    if len(df) != len(expected) or set(zip(df.config, df.ticker)) != expected:
        raise ValueError("Tuning results are incomplete or duplicated.")
    ranked = df.groupby(["config", "window", "units", "layers", "dropout"])[
        METRICS].mean().round(4).reset_index().sort_values("MAPE").reset_index(drop=True)
    ranked.to_csv(output_path / "transformer_tuning_ranked.csv", index=False)
    top = ranked.head(5)
    top.to_csv(output_path / "transformer_tuning_top5.csv", index=False)
    chosen = next(c for c in record["configurations"] if c["name"] == ranked.iloc[0].config)
    selection = dict(selected=chosen, criterion="mean_validation_MAPE_rounded_4dp",
                     settings_sha256=settings_hash,
                     validation_sha256=digest(output_path / "transformer_tuning_full.csv"),
                     ranking_sha256=digest(output_path / "transformer_tuning_ranked.csv"))
    path = output_path / "selection.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("Frozen selection changed. Use a different --output-root.")
    write_json(path, selection)
    plot_top(top, output_path)
    print("\nTop five validation configurations:\n" + top.to_csv(index=False), flush=True)
    print("Selected:", chosen, "\nTuning files:", output_path, flush=True)
    return ranked

if __name__ == "__main__":
    args = arguments(__doc__)
    transformer_tuning(args.data_dir, args.output_root, tensorflow(seed=1), args.verbose)

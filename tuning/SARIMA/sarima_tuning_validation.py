import sys
import re
import argparse
import os
import csv
import hashlib
import json
import time
from datetime import datetime, timedelta
from queue import Empty
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from tqdm.auto import tqdm
import statsmodels
from pathlib import Path
utils_path = Path(__file__).parent.parent.parent / "utils"
sys.path.append(str(utils_path))

from data_splitting import split
from evaluation import evaluate

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX

def list_ticker_name(tickers, processed_dataset_path):
    for f in Path(processed_dataset_path).glob("*.csv"):
        tickers.append(f.name)

def load_data(ticker, processed_dataset_path):
    dataset = pd.read_csv(processed_dataset_path / ticker, parse_dates=["time"], index_col="time")
    training_data, validation_data, testing_data = split(dataset["close"])
    return dataset, training_data, validation_data, testing_data

def load_orders(old_csv_path):
    old = pd.read_csv(old_csv_path)
    orders = {}
    for _, row in old.iterrows():
        nums = [int(x) for x in re.findall(r"-?\d+", row["order"])]
        if len(nums) != 7 or any(n < 0 for n in nums):
            raise ValueError(f"Invalid SARIMA order for {row['config']} / {row['ticker']}")
        key = (row["config"], row["ticker"])
        if key in orders:
            raise ValueError(f"Duplicate saved order: {key}")
        orders[(row["config"], row["ticker"])] = (tuple(nums[:3]), tuple(nums[3:7]))
    return orders

def check_orders(orders, configs, tickers):
    missing = [(c["name"], t.replace(".csv", "")) for c in configs for t in tickers if (c["name"], t.replace(".csv", "")) not in orders]
    if missing:
        raise ValueError(f"Order tidak ditemukan di CSV lama untuk {len(missing)} kombinasi, contoh: {missing[:5]}")

def run_config(config, tickers, processed_dataset_path, orders, progress=None):
    config_results = []
    for ticker in tickers:
        _, training_data, validation_data, _ = load_data(ticker, processed_dataset_path)
        ticker_name = ticker.replace(".csv", "")
        order, seasonal = orders[(config["name"], ticker_name)]

        history = list(training_data.values)
        prediction = []
        for i in range(len(validation_data)):
            try:
                model = SARIMAX(history, order = order, seasonal_order = seasonal, enforce_stationarity = False, enforce_invertibility = False)
                fitted = model.fit(disp = False)
                prediction.append(fitted.forecast(steps = 1)[0])
            except Exception:
                prediction.append(prediction[-1] if prediction else history[-1])
            history.append(validation_data.iloc[i])
            if progress is not None:
                progress("validation")

        predictions = np.array(prediction)
        actuals = validation_data.values
        mae, mse, rmse, mape = evaluate(predictions, actuals)

        config_results.append({
            "config": config["name"],
            "criterion": config["criterion"],
            "s": config["s"],
            "ticker": ticker_name,
            "range": f"0-{config['max_pq'] - 1}",
            "order": f"{order}{seasonal}",
            "MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE": mape,
        })

    return config_results


def plot_comparison(df, output_path):
    metrics = ["MAE", "MSE", "RMSE", "MAPE"]

    fig, axes = plt.subplots(2, 2, figsize = (14, 10), constrained_layout = True)
    fig.suptitle("SARIMA Tuning (Validation Data) - Average Metrics per Configuration", fontsize = 14)

    for ax, metric in zip(axes.flat, metrics):
        avg = df.groupby("config")[metric].mean().reset_index()

        ax.bar(avg["config"], avg[metric], color="steelblue")
        ax.set_title(f"Average {metric} per Configuration")
        ax.set_xlabel("Configuration")
        ax.set_ylabel(f"Average {metric}" + (" (%)" if metric == "MAPE" else ""))
        ax.tick_params(axis = "x", rotation = 45)
        ax.grid(True, axis = "y", alpha = 0.3)

        for i, v in enumerate(avg[metric]):
            ax.text(i, v, f"{v:.2f}", ha = "center", va = "bottom", fontsize = 8)

    fig.savefig(output_path / "sarima_tuning_validation_comparison.png", dpi = 150)
    plt.close()


def save_checkpoint(path, signature, row, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(dict(signature=signature, result=row, seconds=seconds),
                                    indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)

def read_checkpoint(path, signature):
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["signature"] != signature:
        raise ValueError(f"Settings, code, or data changed: {path}. Use a new --output-dir.")
    row = record["result"]
    if (row["config"] != signature["config"]["name"]
            or row["ticker"] != Path(signature["ticker"]).stem
            or not all(np.isfinite(row[key]) for key in ("MAE", "MSE", "RMSE", "MAPE"))):
        raise ValueError(f"Invalid checkpoint: {path}")
    return row

def prepare_jobs(configs, tickers, data_path, output_path, orders):
    root = Path(__file__).resolve().parents[2]
    code = hashlib.sha256()
    for path in (Path(__file__), root / "utils/data_splitting.py", root / "utils/evaluation.py"):
        code.update(path.read_bytes())
    data_hashes = {ticker: hashlib.sha256((data_path / ticker).read_bytes()).hexdigest()
                   for ticker in tickers}
    validation_lengths = {ticker: len(load_data(ticker, data_path)[2]) for ticker in tickers}
    rows, jobs = [], []
    for config in configs:
        for ticker in tickers:
            order, seasonal = orders[(config["name"], Path(ticker).stem)]
            if seasonal[-1] != config["s"]:
                raise ValueError(f"Seasonal period mismatch: {config['name']} / {ticker}")
            signature = dict(config=config, ticker=ticker, code_sha256=code.hexdigest(),
                             order=list(order), seasonal_order=list(seasonal),
                             data_sha256=data_hashes[ticker], statsmodels=statsmodels.__version__,
                             numpy=np.__version__, pandas=pd.__version__)
            checkpoint = output_path / "validation_checkpoints" / config["name"] / (Path(ticker).stem + ".json")
            row = read_checkpoint(checkpoint, signature)
            if row is not None:
                rows.append(row)
            else:
                jobs.append((config, ticker, data_path, checkpoint, signature, validation_lengths[ticker]))
    return rows, jobs


def run_stock(job, channel):
    config, ticker, data_path, checkpoint, signature, units = job
    label = f"{config['name']} / {Path(ticker).stem}"
    def report(phase):
        event = (label, phase)
        if callable(channel):
            channel(event)
        else:
            channel.put(event)
    started = time.perf_counter()
    report("start")
    orders = {(config["name"], Path(ticker).stem):
              (tuple(signature["order"]), tuple(signature["seasonal_order"]))}
    row = run_config(config, [ticker], data_path, orders, progress=report)[0]
    # A worker commits its own unique file before reporting completion, so a
    # parent interruption cannot lose a completed stock/configuration pair.
    save_checkpoint(checkpoint, signature, row, time.perf_counter() - started)
    return row

class TuningProgress:
    def __init__(self, total, restored, jobs):
        self.started = time.perf_counter()
        self.last_refresh = 0.0
        self.active = {}
        self.pairs = tqdm(total=total, initial=restored, desc="Completed stock/config pairs", unit="pair")
        self.fits = tqdm(total=sum(job[-1] for job in jobs), desc="Validation-day fits", unit="fit")

    def event(self, event):
        label, phase = event
        if phase == "start":
            self.active[label] = ["validation", 0]
        else:
            state = self.active.setdefault(label, [phase, 0])
            if state[0] != phase:
                state[:] = [phase, 0]
            state[1] += 1
            self.fits.update(1)
        self.refresh()

    def refresh(self):
        now = time.perf_counter()
        if now - self.last_refresh < 1:
            return
        self.last_refresh = now
        elapsed = now - self.started
        info = dict(runtime=str(timedelta(seconds=int(elapsed))))
        if self.fits.n:
            remaining = elapsed / self.fits.n * max(0, self.fits.total - self.fits.n)
            info.update(remaining=str(timedelta(seconds=int(remaining))),
                        finish=(datetime.now().astimezone() + timedelta(seconds=remaining)).strftime(
                            "%Y-%m-%d %H:%M %Z"))
        else:
            info["remaining"] = "estimating"
        self.pairs.set_postfix(info)
        self.fits.set_description(" | ".join(
            f"{label}: {phase} {count}" for label, (phase, count) in self.active.items())
            or "Validation-day fits")

    def completed(self, row):
        self.active.pop(f"{row['config']} / {row['ticker']}", None)
        self.pairs.update(1)
        tqdm.write(f"Checkpoint saved: {row['config']} / {row['ticker']} | MAPE={row['MAPE']:.4f}%")

    def close(self):
        self.fits.close()
        self.pairs.close()
        tqdm.write(f"Session runtime: {timedelta(seconds=int(time.perf_counter() - self.started))}")

def configuration_results(jobs, workers, progress):
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if not jobs:
        return
    if workers == 1:
        for job in jobs:
            yield run_stock(job, progress.event)
        return
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    context = get_context("spawn")
    with context.Manager() as manager:
        channel = manager.Queue()
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=context) as executor:
            pending = {executor.submit(run_stock, job, channel): f"{job[0]['name']} / {job[1]}"
                       for job in jobs}
            errors = []
            while pending:
                done, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                while True:
                    try:
                        progress.event(channel.get_nowait())
                    except Empty:
                        break
                progress.refresh()
                for future in done:
                    label = pending.pop(future)
                    try:
                        row = future.result()
                    except Exception as error:
                        errors.append(f"{label}: {error}")
                        tqdm.write(f"Failed {label}: {error}")
                    else:
                        yield row
            if errors:
                raise RuntimeError("Some pairs failed; completed checkpoints are saved.\n" + "\n".join(errors))

def save_results(rows, output_path):
    # Upsert only completed pairs; retain results from other configurations.
    target = output_path / "sarima_tuning_validation.csv"
    fields = ["config", "criterion", "s", "ticker", "range", "order", "MAE", "MSE", "RMSE", "MAPE"]
    merged = {}
    if target.exists():
        with target.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not set(fields).issubset(reader.fieldnames or []):
                raise ValueError(f"Unexpected result columns: {target}")
            fields = reader.fieldnames
            for row in reader:
                key = (row["config"], row["ticker"])
                if key in merged:
                    raise ValueError(f"Duplicate existing result: {key}")
                merged[key] = row
    for row in rows:
        merged[(row["config"], row["ticker"])] = row
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged.values())
    temporary.replace(target)


def sarima_tuning_validation(workers=1, output_dir=None, orders_csv=None):
    configs = [
        {"name": "BIC_s20_0-5", "criterion": "BIC", "max_pq": 6, "s": 20},
        {"name": "BIC_s20_0-9", "criterion": "BIC", "max_pq": 10, "s": 20},
    ]
    tickers = []
    processed_dataset_path = Path(__file__).resolve().parents[2] / "dataset" / "processed"
    list_ticker_name(tickers, processed_dataset_path)
    if not tickers:
        raise ValueError(f"No datasets found: {processed_dataset_path}")
    default_results = Path(__file__).parent / "results"
    output_path = Path(output_dir) if output_dir is not None else default_results
    output_path.mkdir(parents=True, exist_ok=True)
    source = Path(orders_csv) if orders_csv is not None else default_results / "sarima_tuning.csv"
    if source.resolve() == (output_path / "sarima_tuning_validation.csv").resolve():
        raise ValueError("The order source and validation output must be different files.")
    orders = load_orders(source)
    check_orders(orders, configs, tickers)
    all_results, jobs = prepare_jobs(configs, tickers, processed_dataset_path, output_path, orders)
    print(f"Using saved orders from {source}; no grid search. "
          f"Resuming {len(all_results)}/{len(configs) * len(tickers)} pairs.", flush=True)
    print("ETA is approximate; finish time uses the runtime's local timezone.", flush=True)
    if all_results:
        save_results(all_results, output_path)
    progress = TuningProgress(len(configs) * len(tickers), len(all_results), jobs)
    try:
        for row in configuration_results(jobs, workers, progress):
            all_results.append(row)
            save_results(all_results, output_path)
            progress.completed(row)
    finally:
        progress.close()
    # The chart covers only the configurations evaluated by this run.
    plot_comparison(pd.DataFrame(all_results), output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate saved SARIMA orders with resumable stock checkpoints")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent stock/config pairs (default: 1)")
    parser.add_argument("--output-dir", type=Path, help="Validation outputs and checkpoints directory")
    parser.add_argument("--orders-csv", type=Path, help="Saved orders CSV (default: results/sarima_tuning.csv)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    sarima_tuning_validation(args.workers, args.output_dir, args.orders_csv)

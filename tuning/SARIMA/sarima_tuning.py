import sys
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
utils_path = Path(__file__).parent.parent.parent / "utils"
sys.path.append(str(utils_path))

from data_splitting import split
from evaluation import evaluate

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX

def list_ticker_name(tickers, processed_dataset_path):
    for f in Path(processed_dataset_path).glob("*.csv"):
        tickers.append(f.name)

def load_data(ticker, processed_dataset_path):
    dataset = pd.read_csv(processed_dataset_path / ticker, parse_dates=["time"], index_col="time")
    training_data, validation_data, testing_data = split(dataset["close"])
    return dataset, training_data, validation_data, testing_data

def adf_test(time_series):
    result = adfuller(time_series)
    return result[1]

def find_d(time_series):
    d = 0
    current = time_series
    while True:
        p_value = adf_test(current)
        if p_value <= 0.05 or d >= 2:
            break

        current = current.diff().dropna()
        d += 1

    return d

def grid_search(train_data, d, s, criterion, max_pq, D = 0):
    best_pdq = (0, d, 0)
    best_seasonal = (0, D, 0, s)
    best_score = float('inf')
    
    for p in range(max_pq):
        for q in range(max_pq):
            for P in range(4):
                for Q in range(4):
                    try:
                        model = SARIMAX(train_data, order = (p, d, q), seasonal_order = (P, D, Q, s), enforce_stationarity = False, enforce_invertibility = False)
                        fitted = model.fit(disp = False)
                        score = fitted.aic if criterion == "AIC" else fitted.bic
                        if score < best_score:
                            best_score = score
                            best_pdq = (p, d, q)
                            best_seasonal = (P, D, Q, s)

                    except Exception:
                        continue

    return best_pdq, best_seasonal

def run_config(config, tickers, processed_dataset_path):
    config_results = []
    for ticker in tickers:
        print(f"[{config['name']}] Starting {ticker}", flush=True)
        dataset, training_data, validation_data, testing_data = load_data(ticker, processed_dataset_path)

        d = find_d(training_data)
        order, seasonal = grid_search(training_data, d, config["s"], config["criterion"], config["max_pq"])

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

        predictions = np.array(prediction)
        actuals = validation_data.values
        mae, mse, rmse, mape = evaluate(predictions, actuals)

        config_results.append({
            "config": config["name"],
            "criterion": config["criterion"],
            "s": config["s"],
            "ticker": ticker.replace(".csv", ""),
            "range": f"0-{config['max_pq'] - 1}",
            "order": f"{order}{seasonal}",
            "MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE": mape,
        })
        print(f"[{config['name']}] Completed {ticker} | MAPE={mape:.4f}%", flush=True)
    return config_results


def plot_comparison(df, output_path):
    metrics = ["MAE", "MSE", "RMSE", "MAPE"]

    fig, axes = plt.subplots(2, 2, figsize = (14, 10), constrained_layout = True)
    fig.suptitle("SARIMA Tuning - Average Metrics per Configuration", fontsize = 14)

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

    fig.savefig(output_path / "sarima_tuning_comparison.png", dpi = 150)
    plt.close()


def configuration_results(configs, tickers, processed_dataset_path, workers):
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1:
        for config in configs:
            yield run_config(config, tickers, processed_dataset_path)
        return

    # Spawn clean processes on Kaggle and Windows. Limit each worker's numerical
    # libraries to one thread to avoid competing CPU thread pools.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=min(workers, len(configs)),
                             mp_context=get_context("spawn")) as executor:
        futures = {executor.submit(run_config, config, tickers, processed_dataset_path): config["name"]
                   for config in configs}
        for future in as_completed(futures):
            try:
                yield future.result()
            except Exception as error:
                raise RuntimeError(f"Configuration failed: {futures[future]}") from error


def sarima_tuning(workers=1):
    # Five enabled configurations; comments below identify their intended machines.
    configs = [
        {"name": "BIC_s5_0-5", "criterion": "BIC", "max_pq": 6,  "s": 5}, # kaggle Aqsa
        {"name": "BIC_s5_0-9", "criterion": "BIC", "max_pq": 10, "s": 5}, # kaggle Aqsa
        {"name": "BIC_s20_0-3", "criterion": "BIC", "max_pq": 4,  "s": 20}, # laptop Aqsa 1
        {"name": "BIC_s20_0-5", "criterion": "BIC", "max_pq": 6,  "s": 20}, # laptop Aqsa 1
        {"name": "BIC_s20_0-9", "criterion": "BIC", "max_pq": 10, "s": 20}, # laptop Aqsa 2
    ]

    tickers = []
    processed_dataset_path = Path(__file__).parent.parent.parent / "dataset" / "processed"
    list_ticker_name(tickers, processed_dataset_path)

    output_path = Path(__file__).parent / "results"
    output_path.mkdir(parents = True, exist_ok = True)

    all_results = []
    config_order = {config["name"]: i for i, config in enumerate(configs)}
    print(f"Running {len(configs)} configurations with {min(workers, len(configs))} worker(s)", flush=True)
    for config_results in configuration_results(configs, tickers, processed_dataset_path, workers):
        all_results.extend(config_results)
        all_results.sort(key=lambda row: config_order[row["config"]])
        # Only the parent writes; replace atomically after each completed config.
        temporary = output_path / "sarima_tuning.csv.tmp"
        pd.DataFrame(all_results).to_csv(temporary, index=False)
        temporary.replace(output_path / "sarima_tuning.csv")
        print(f"Saved {len(all_results)} stock/configuration results", flush=True)

    df = pd.DataFrame(all_results)
    plot_comparison(df, output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SARIMA tuning with optional parallel configurations")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent configurations (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    sarima_tuning(workers=args.workers)

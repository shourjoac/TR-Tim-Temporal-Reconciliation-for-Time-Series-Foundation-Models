"""
forecast.py - Make zero-shot TimesFM-3 base forecasts for every test origin and level.

What it does:
    For each test origin (a Monday 00:00) and each level (hourly, daily, weekly):
      - context = each client's series strictly BEFORE the origin (at most
        CONTEXT_LEN[level] most recent points). Earlier test weeks are part of
        the history for later origins; that is correct, not leakage, because
        by then those weeks have really happened.
      - forecast HORIZON[level] steps ahead (one week) with TimesFM-3,
        all clients in one batched call,
      - look up the actual values (y_true) for the forecast period.
    The model runs exactly once per (client, origin, level); reconciliation
    (reconcile.py) never re-runs it.

TimesFM-3 facts used here (checked in the official repo, google-research/timesfm, src/timesfm3/):
    - Univariate mode: each client is passed as its own 1-D array. No covariates,
      no multivariate mode, no fine-tuning.
    - Maximum context: 15,360 points; longer inputs are cut to the most recent 15,360.
    - Point forecast = the MEDIAN (0.5 quantile) of the model's predictive distribution.
    - We use the settings of Google's own zero-shot benchmark evaluator
      (TimesFM3Evaluator): use_symmetric_averaging=True (forecast x and -x and
      average, which makes the forecast more stable) and make_positive=True
      (forecasts are clipped at 0 when the whole history is non-negative, as
      electricity use always is).

Reads:
    data/processed/<DATASET>/hourly.parquet, daily.parquet, weekly.parquet
Writes:
    outputs/<DATASET>/forecasts.parquet   long-format working table (method = "base"),
                                          saved after every origin so an interrupted run can resume
    outputs/<DATASET>/timing.json          forecasting time (total and per origin)
    (in DEBUG mode both go to outputs/<DATASET>/debug/ instead)

How to run (from the project root):
    TRTIM_DEBUG=1 .venv/bin/python src/forecast.py      # quick test: 2 clients, 2 origins
    .venv/bin/python src/forecast.py                    # full run
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python src/forecast.py   # force a specific GPU
If CUDA_VISIBLE_DEVICES is not set, the GPU with the most free memory is used;
without a GPU the script runs (slowly) on CPU.
"""

import json
import time

import numpy as np
import pandas as pd
import torch

import config

# pandas frequency of each level, used to compute the time of every forecast step.
LEVEL_FREQ = {"hourly": "h", "daily": "D", "weekly": "W-MON"}


def load_processed_tables() -> dict[str, pd.DataFrame]:
    """
    Load the cleaned hourly, daily and weekly tables written by preprocess.py.

    Returns:
        Dict level -> DataFrame (index = start of each period, columns = clients, values in config.UNIT, e.g. kWh).
    """
    return {level: pd.read_parquet(config.PROCESSED_DIR / f"{level}.parquet") for level in config.HORIZON}


def choose_device() -> str:
    """
    Pick where to run the model: the CUDA GPU with the most free memory, else the CPU.

    The GPUs on our server are shared, so choosing the emptiest one keeps us out
    of other people's way. torch.cuda.mem_get_info() returns (free, total) bytes.
    If CUDA_VISIBLE_DEVICES is set, only those GPUs are visible and we choose among them.

    Returns:
        A torch device string such as "cuda:3" or "cpu".
    """
    if not torch.cuda.is_available():
        return "cpu"
    free_bytes = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    best = int(np.argmax(free_bytes))
    print(f"GPU free memory (GB): {[round(f / 1e9, 1) for f in free_bytes]} -> using cuda:{best}")
    return f"cuda:{best}"


def load_model(device: str):
    """
    Download (first time only, ~1 GB, cached in ~/.cache/huggingface) and load TimesFM-3.

    Args:
        device: torch device string from choose_device().

    Returns:
        A timesfm3.TimesFM3Forecaster ready for predict_batch().
    """
    # Imported here so that the rest of this file can be read/imported without the model installed.
    from timesfm3 import TimesFM3Forecaster

    # TF32 matrix multiplications: much faster on modern NVIDIA GPUs with negligible accuracy loss.
    torch.set_float32_matmul_precision("high")
    return TimesFM3Forecaster.from_pretrained(
        config.MODEL_CHECKPOINT,
        device=device,
        per_core_batch_size=config.FORECAST_BATCH_SIZE,
    )


def get_contexts(table: pd.DataFrame, origin: pd.Timestamp, max_len: int) -> list[np.ndarray]:
    """
    Return each client's history strictly before `origin`, at most `max_len` most recent points.

    Args:
        table: one level's table (index = period start, columns = clients).
        origin: forecast origin; only periods starting before it are used.
        max_len: maximum number of points to keep (CONTEXT_LEN[level]).

    Returns:
        List with one float32 array per client (same order as table.columns).
    """
    history = table.loc[table.index < origin].tail(max_len)
    return [history[client].to_numpy(dtype=np.float32) for client in table.columns]


def forecast_one(model, contexts: list[np.ndarray], horizon: int) -> np.ndarray:
    """
    Forecast `horizon` steps for every series in one batched call.

    Args:
        model: loaded TimesFM3Forecaster.
        contexts: one 1-D history array per client.
        horizon: number of steps to forecast.

    Returns:
        Array of shape (n_clients, horizon) with the median (point) forecasts.
    """
    outputs = model.predict_batch(
        contexts,
        horizon=horizon,
        use_symmetric_averaging=True,  # Google's zero-shot benchmark setting
        make_positive=True,            # electricity use cannot be negative
    )
    # Each output's .forecast is the median forecast, shape (horizon,).
    return np.stack([output.forecast for output in outputs]).astype(np.float64)


def forecasts_for_origin(model, tables: dict[str, pd.DataFrame], clients: list[str],
                         origin: pd.Timestamp) -> pd.DataFrame:
    """
    Make all base forecasts for one origin (every level, every client) as long-format rows.

    Args:
        model: loaded TimesFM3Forecaster.
        tables: dict level -> processed table.
        clients: client IDs to forecast.
        origin: the Monday 00:00 the forecasts are made from.

    Returns:
        DataFrame with columns client, origin, level, step, target_time, y_true, method, y_hat.
    """
    parts = []
    for level, horizon in config.HORIZON.items():
        table = tables[level][clients]
        y_hat = forecast_one(model, get_contexts(table, origin, config.CONTEXT_LEN[level]), horizon)

        # The `horizon` periods starting at the origin are the ones being forecast.
        target_times = pd.date_range(origin, periods=horizon, freq=LEVEL_FREQ[level])
        y_true = table.loc[target_times]  # raises KeyError if the data does not cover the week
        n_clients = len(clients)
        parts.append(pd.DataFrame({
            # Rows are ordered client by client, and within a client step by step,
            # which matches y_hat.reshape(-1) (shape n_clients x horizon).
            "client": np.repeat(clients, horizon),
            "origin": origin,
            "level": level,
            "step": np.tile(np.arange(1, horizon + 1), n_clients),
            "target_time": np.tile(target_times, n_clients),
            "y_true": y_true.to_numpy().T.reshape(-1),
            "method": "base",
            "y_hat": y_hat.reshape(-1),
        }))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    """Run the whole forecasting loop, saving after each origin, and record timing."""
    tables = load_processed_tables()
    clients = list(tables["hourly"].columns)
    origins = list(config.TEST_ORIGINS)
    if config.DEBUG:
        clients = clients[: config.DEBUG_N_CLIENTS]
        origins = origins[: config.DEBUG_N_ORIGINS]
    print(f"{'DEBUG run' if config.DEBUG else 'Full run'}: {len(clients)} clients x {len(origins)} origins")

    # Resume: skip origins already in the working table (e.g. after a crash).
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(config.FORECASTS_FILE) if config.FORECASTS_FILE.exists() else None
    done_origins = set(done["origin"]) if done is not None else set()
    timing = json.loads(config.TIMING_FILE.read_text()) if config.TIMING_FILE.exists() else {}
    timing.setdefault("seconds_per_origin", {})

    todo = [origin for origin in origins if origin not in done_origins]
    print(f"{len(done_origins)} origins already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    device = choose_device()
    start = time.time()
    model = load_model(device)
    timing["model_load_seconds"] = round(time.time() - start, 1)

    for number, origin in enumerate(todo, start=1):
        start = time.time()
        rows = forecasts_for_origin(model, tables, clients, origin)
        if device.startswith("cuda"):
            torch.cuda.synchronize()  # make sure the GPU has finished before we stop the clock
        seconds = time.time() - start

        # Save after every origin: append to what is already on disk and rewrite the file.
        done = rows if done is None else pd.concat([done, rows], ignore_index=True)
        done.to_parquet(config.FORECASTS_FILE)
        timing["seconds_per_origin"][str(origin.date())] = round(seconds, 2)
        timing.update({
            "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
            "n_clients": len(clients),
            "batch_size": config.FORECAST_BATCH_SIZE,
            "context_len": config.CONTEXT_LEN,
            "forecast_seconds_total": round(sum(timing["seconds_per_origin"].values()), 1),
        })
        config.TIMING_FILE.write_text(json.dumps(timing, indent=2))
        print(f"[{number}/{len(todo)}] origin {origin.date()}: {seconds:.1f}s", flush=True)  # flush: show progress in log files

    print(f"Done. {len(done)} rows in {config.FORECASTS_FILE}; "
          f"forecasting took {timing['forecast_seconds_total']}s in total")


if __name__ == "__main__":
    main()

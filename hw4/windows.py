"""Compare immediate vs deferred execution on a shared local GPU."""

import subprocess
import sys
import time

import pandas as pd
import torch
from benchmark import (
    compact,
    details,
    dialog,
    infer,
    load,
    measure,
    out,
    records,
    test,
    train,
)

quota = 2000


def utilization() -> int:
    value = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        text=True,
    )
    return int(value)


def main() -> None:
    model = load("0.5")
    if "--background" in sys.argv:
        batch = [dialog(compact, text) for text in train.input]
        with torch.inference_mode():
            infer(model, batch, 1)
            print("ready", flush=True)
            end = time.monotonic() + 6
            while time.monotonic() < end:
                infer(model, batch, 1)
        sys.exit()

    # Local limit per wall-clock minute, including all three repetitions.
    dialogs = [dialog(compact, text) for text in test.input]
    _, counts, _ = infer(model, dialogs, 1)
    assert 3 * (sum(counts) + len(test)) <= quota
    with subprocess.Popen(
        [sys.executable, __file__, "--background"],
        stdout=subprocess.PIPE,
        text=True,
    ) as job:
        if job.stdout is None or job.stdout.readline().strip() != "ready":
            raise RuntimeError("The background model failed to start")
        time.sleep(1)
        peak = utilization()
        if peak <= 50:
            raise RuntimeError("Expected a busy GPU for the first run")
        measure("Busy", 0.5, model, compact, 1, 1)
        if job.poll() is not None:
            raise RuntimeError("Background load ended early")
        minute = int(time.time() // 60)
        requested = time.monotonic()
        # Wait for both a fresh quota and a low GPU load.
        while True:
            low = utilization()
            if int(time.time() // 60) > minute and low <= 25:
                break
            if time.monotonic() - requested > 120:
                raise TimeoutError("No off-peak slot in two minutes")
            time.sleep(1)
        delay = time.monotonic() - requested
        measure("Deferred", 0.5, model, compact, 1, 1)

    log = pd.DataFrame(records)
    log["pre_gpu_pct"] = log.name.map({"Busy": peak, "Deferred": low})
    log["wait_before_series_s"] = log.name.map({"Busy": 0, "Deferred": delay})
    log["quota_per_min"] = quota
    assert (
        log.groupby(log.start.str[:16])
        .apply(lambda g: (g.input_tokens + g.output_tokens).sum())
        .max()
        <= quota
    )
    log.to_csv(out / "windows.csv", index=False)
    pd.DataFrame(details).to_csv(out / "window_predictions.csv", index=False)
    print(log.groupby("name")[["seconds", "pre_gpu_pct", "accuracy"]].median())


if __name__ == "__main__":
    main()

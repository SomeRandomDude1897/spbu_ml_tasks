"""Compare immediate vs deferred execution on a shared local GPU."""

import subprocess
import sys
import time

import pandas as pd
import torch
from benchmark import compact, details, dialog, infer, load, measure, out, records, test, train


def utilization():
    value = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"], text=True
    )
    return int(value)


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
quota = 2000
dialogs = [dialog(compact, text) for text in test.input]
_, counts, _ = infer(model, dialogs, 1)
assert 3 * (sum(counts) + len(test)) <= quota
with subprocess.Popen([sys.executable, __file__, "--background"], stdout=subprocess.PIPE, text=True) as job:
    assert job.stdout.readline().strip() == "ready"
    time.sleep(1)
    peak = utilization()
    assert peak > 50
    minute = int(time.time() // 60)
    measure("Busy", 0.5, model, compact, 1, 1)
    assert job.poll() is None
    requested = time.monotonic()
    while int(time.time() // 60) == minute or utilization() > 25:
        if time.monotonic() - requested > 120:
            raise TimeoutError("No off-peak slot in two minutes")
        time.sleep(1)
    low = utilization()
    delay = time.monotonic() - requested
    measure("Deferred", 0.5, model, compact, 1, 1)

log = pd.DataFrame(records)
log["pre_gpu_pct"] = log.name.map({"Busy": peak, "Deferred": low})
log["wait_before_series_s"] = log.name.map({"Busy": 0, "Deferred": delay})
log["quota_per_min"] = quota
assert (
    log.groupby(log.start.str[:16]).apply(lambda g: (g.input_tokens + g.output_tokens).sum()).max() <= quota
)
log.to_csv(out / "windows.csv", index=False)
pd.DataFrame(details).to_csv(out / "window_predictions.csv", index=False)
print(log.to_string(index=False))

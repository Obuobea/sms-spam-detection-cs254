"""O5 - Measure prediction latency over 100 sample messages.

Loads models/demo_model.joblib (built by 03_train_evaluate.py), times
predict_proba over 100 messages, and reports median / p95 / max.
"""
import time

import joblib
import numpy as np
import pandas as pd

model = joblib.load("models/demo_model.joblib")
df = pd.read_csv("data/local_all.csv").head(100)

times = []
for text in df["text"]:
    t0 = time.perf_counter()
    model.predict_proba([text])
    times.append((time.perf_counter() - t0) * 1000)

times = np.array(times)
print(f"n = {len(times)}")
print(f"median = {np.median(times):.2f} ms")
print(f"p95    = {np.percentile(times, 95):.2f} ms")
print(f"max    = {times.max():.2f} ms")
print("PASS (all < 1000 ms)" if times.max() < 1000 else "FAIL: some requests >= 1000 ms")


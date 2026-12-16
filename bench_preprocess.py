"""Strong scaling of the OpenMP preprocessing on 20x the training set (~240k images)."""
import json
import time

import numpy as np

import preprocess

images = np.load("data/bloodmnist.npz")["train_images"]
images = np.tile(images, (20, 1, 1, 1))

rows = []
for threads in [1, 2, 4, 8, 16]:
    preprocess.normalize(images, threads)  # warm-up run, not recorded

    times = []
    for repeat in range(5):
        t0 = time.perf_counter()
        preprocess.normalize(images, threads)
        times.append(time.perf_counter() - t0)

    row = {"threads": threads, "time": min(times), "images": len(images)}
    rows.append(row)
    print(row)

with open("results/preprocess.json", "w") as f:
    json.dump(rows, f)

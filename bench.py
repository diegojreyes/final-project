import argparse
import json
import warnings

import torch

import dpsgd

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()

parser.add_argument("--device", default="cpu")
parser.add_argument("--threads", type=int, default=1)

parser.add_argument("--tag", required=True)
args = parser.parse_args()

torch.set_num_threads(args.threads)
data = dpsgd.load(args.device, omp_threads=args.threads)

dpsgd.train(data, eps=8, epochs=1)  # warm-up run, not recorded

rows = []

for batch in [64, 256, 1024]:

    for eps in [None, 8]:
        result = dpsgd.train(data, eps=eps, epochs=2, batch=batch)
        result["device"] = args.device
        result["threads"] = args.threads
        rows.append(result)
        print(args.tag, batch, eps, "%.2fs/epoch" % (result["total"] / 2), flush=True)

with open("results/bench_%s.json" % args.tag, "w") as f:
    json.dump(rows, f)

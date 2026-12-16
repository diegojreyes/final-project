import argparse
import json
import time
import warnings

import torch
from mpi4py import MPI

import dpsgd

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--tasks", type=int, default=16)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--out", default=None)
args = parser.parse_args()

comm = MPI.COMM_WORLD
rank = comm.rank
size = comm.size

torch.set_num_threads(1)
data = dpsgd.load()

# Task i uses privacy budget i % 4 and seed i // 4 
budgets = [None, 1, 3, 8]
tasks = []
for i in range(args.tasks):
    tasks.append((budgets[i % 4], i // 4))

comm.Barrier()
start = time.perf_counter()

my_runs = []
for i in range(rank, len(tasks), size):  #  rank r takes tasks r, r+size, ...

    eps, seed = tasks[i]
    my_runs.append(dpsgd.train(data, eps=eps, seed=seed, epochs=args.epochs))

comm.Barrier()
wall = time.perf_counter() - start

# Compute time of each rank
my_busy = 0.0
for run in my_runs:
    my_busy += run["total"]
busy = comm.gather(my_busy, root=0)
all_runs_by_rank = comm.gather(my_runs, root=0)

if rank == 0:
    runs = []
    for rank_runs in all_runs_by_rank:
        for run in rank_runs:
            runs.append(run)

    if args.out is None:
        out = "results/mpi_P%d_N%d_E%d.json" % (size, args.tasks, args.epochs)
    else:
        out = args.out

    result = {"ranks": size, "tasks": args.tasks, "epochs": args.epochs,
              "wall": wall, "busy": busy, "runs": runs}
    with open(out, "w") as f:
        json.dump(result, f)
    print("P=%d tasks=%d wall=%.1fs" % (size, args.tasks, wall))

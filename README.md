# Differentially private training of a medical image classifier

This project (HPC project 16) trains a small CNN on BloodMNIST with and without differential privacy (DP-SGD) and compares
the two. BloodMNIST is a public MedMNIST dataset of 28x28 blood-cell images in 8 classes.

| File | Purpose |
|---|---|
| `dpsgd.py` | The model, non-private SGD and DP-SGD. DP-SGD uses per-sample gradients from `torch.func`, clipping, Gaussian noise and Poisson sampling, with privacy accounting (RDP) from Opacus. |
| `preprocess.c` / `preprocess.py` | Image normalization in C with OpenMP. The Python file compiles it with gcc on first use. |
| `bench.py` | Time per epoch for gradients, clipping, noise and the update, on CPU threads or a GPU |
| `bench_preprocess.py` | OpenMP scaling of the preprocessing step |
| `run_mpi.py` | Distributes the (privacy budget, seed) training runs over MPI ranks with MPI4Py |
| `plots.py` | Makes the figures (`figures/`) from the files in `results/` and prints summary numbers |
| `colab_run.ipynb` | The GPU (CUDA) benchmark for Google Colab |

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
mkdir -p data results && curl -L -o data/bloodmnist.npz https://zenodo.org/records/10519652/files/bloodmnist.npz
```
You also need gcc and an MPI installation such as OpenMPI.

## Run each part
Run these from the project folder with the virtual environment active. The experiment scripts save to `results/` and
overwrite files with the same name. Before you start, limit each process to one thread:
```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

One private training run (change `eps=8` to `eps=None` for normal training):
```
python -c "import dpsgd; print(dpsgd.train(dpsgd.load(), eps=8)['acc'][-1])"
```

OpenMP preprocessing:
```
python bench_preprocess.py
```

Time per epoch and thread scaling:
```
for t in 1 2 4 8 16; do
    python bench.py --threads $t --tag cpu$t
done
```

Accuracy at each privacy budget (32 runs, about 15 minutes on 16 ranks):
```
mpirun --use-hwthread-cpus --bind-to none -n 16 python run_mpi.py --tasks 32 --epochs 20 --out results/accuracy.json
```

MPI strong scaling (the same 16 runs on more ranks):
```
for p in 1 2 4 8 16; do
    mpirun --use-hwthread-cpus --bind-to none -n $p python run_mpi.py --tasks 16 --epochs 10 --out results/strong_P$p.json
done
```

MPI weak scaling (2 runs per rank):
```
for p in 1 2 4 8 16; do
    mpirun --use-hwthread-cpus --bind-to none -n $p python run_mpi.py --tasks $((2*p)) --epochs 10 --out results/weak_P$p.json
done
```

`--use-hwthread-cpus` is an OpenMPI option. My processor has 12 cores, so I needed it to start 16 ranks.

Figures and summary numbers (run all the experiments above first; the single training run is not needed):
```
python plots.py
```

GPU benchmark: open `colab_run.ipynb` in Colab with a T4 runtime and run all cells. Put the downloaded
`bench_gpu.json` in `results/` and run `plots.py` again to add it to the cost figure.



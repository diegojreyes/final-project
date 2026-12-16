import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
J = lambda f: json.load(open(f"results/{f}.json"))
name = lambda e: "non-private" if e is None else f"eps={e}"
P = [1, 2, 4, 8, 16]

sets = [("cpu1", "CPU, 1 thread")] + ([("gpu", "GPU (T4)")] if os.path.exists("results/bench_gpu.json") else [])
fig, axs = plt.subplots(1, len(sets), figsize=(5 * len(sets), 3.5), squeeze=False)
for ax, (tag, title) in zip(axs[0], sets):
    rows = [r for r in J("bench_" + tag) if r["batch"] == 256]
    bottom = np.zeros(len(rows))
    for part in ["grad", "clip", "noise", "step"]:
        v = np.array([r["t_" + part] / r["epochs"] for r in rows])
        ax.bar([name(r["eps"]) for r in rows], v, bottom=bottom, label=part)
        bottom += v
    ax.set_title(title); ax.set_ylabel("seconds per epoch")
axs[0][0].legend()
plt.tight_layout(); plt.savefig("figures/cost_breakdown.png", dpi=150); plt.close()
print("COST (batch 256, s/epoch):")
for tag, _ in sets:
    for r in J("bench_" + tag):
        if r["batch"] == 256:
            print(tag, name(r["eps"]), {k: round(r["t_" + k] / r["epochs"], 3) for k in ["grad", "clip", "noise", "step"]}, "total", round(r["total"] / r["epochs"], 2))

fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
print("THREADS (batch 256):")
for eps in [None, 8]:
    t = [next(r for r in J(f"bench_cpu{p}") if r["batch"] == 256 and r["eps"] == eps)["total"] / 2 for p in P]
    axs[0].plot(P, t, "o-", label=name(eps))
    axs[1].plot(P, t[0] / np.array(t), "o-", label=name(eps))
    print(name(eps), [round(x, 2) for x in t], "speedup", [round(t[0] / x, 2) for x in t])
axs[1].plot(P, P, "k--", label="ideal")
axs[0].set_ylabel("seconds per epoch"); axs[1].set_ylabel("speedup")
for ax in axs: ax.set_xlabel("PyTorch threads"); ax.set_xscale("log", base=2); ax.legend()
plt.tight_layout(); plt.savefig("figures/thread_scaling.png", dpi=150); plt.close()

strong = [J(f"strong_P{p}") for p in P]; weak = [J(f"weak_P{p}") for p in P]

ts = np.array([s["wall"] for s in strong]); tw = np.array([s["wall"] for s in weak])
fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
axs[0].plot(P, ts[0] / ts, "o-", label="measured"); axs[0].plot(P, P, "k--", label="ideal")
axs[0].set_title("Strong scaling (16 runs)"); axs[0].set_ylabel("speedup")
axs[1].plot(P, ts[0] / ts / P, "o-", label="strong"); axs[1].plot(P, tw[0] / tw, "s-", label="weak (2 runs/rank)")
axs[1].set_title("Parallel efficiency"); axs[1].set_ylim(0, 1.1)
axs[2].plot(P, tw, "s-"); axs[2].set_title("Weak scaling wall time"); axs[2].set_ylabel("seconds")

for ax in axs: ax.set_xlabel("MPI ranks"); ax.set_xscale("log", base=2)
axs[0].legend(); axs[1].legend()
plt.tight_layout(); plt.savefig("figures/mpi_scaling.png", dpi=150); plt.close()
print("MPI strong wall", ts.round(1), "speedup", (ts[0] / ts).round(2), "eff", (ts[0] / ts / P).round(2))
print("MPI weak wall", tw.round(1), "eff", (tw[0] / tw).round(2))
imb = [max(s["busy"]) / np.mean(s["busy"]) for s in strong]
print("strong load imbalance (max/mean busy)", np.round(imb, 2))

runs = J("accuracy")["runs"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))

print("ACCURACY (final epoch, mean +- std over seeds):")
for eps in [None, 8, 3, 1]:

    rr = [r for r in runs if r["eps"] == eps]
    a = np.array([r["acc"] for r in rr]); l = np.array([r["loss"] for r in rr])
    x = np.arange(1, a.shape[1] + 1)
    for ax, m in zip(axs, [a, l]):
        ax.plot(x, m.mean(0), label=name(eps)); ax.fill_between(x, m.min(0), m.max(0), alpha=0.2)
    t = np.mean([r["total"] for r in rr])
    print(name(eps), f"n={len(rr)} sigma={rr[0]['sigma']:.2f} acc={a[:, -1].mean():.3f}+-{a[:, -1].std():.3f} "
          f"epochs_to_70%={next((i + 1 for i, v in enumerate(a.mean(0)) if v >= .7), None)} time/run={t:.1f}s")
axs[0].set_ylabel("test accuracy"); axs[1].set_ylabel("test loss")
for ax in axs: ax.set_xlabel("epoch"); ax.legend()
plt.tight_layout(); plt.savefig("figures/accuracy.png", dpi=150); plt.close()

pre = J("preprocess"); t = np.array([r["time"] for r in pre])
plt.figure(figsize=(4.5, 3.5)); plt.plot(P, t[0] / t, "o-", label="measured"); plt.plot(P, P, "k--", label="ideal")

plt.xlabel("OpenMP threads"); plt.ylabel("speedup"); plt.xscale("log", base=2); plt.legend()

plt.tight_layout(); plt.savefig("figures/preprocess.png", dpi=150); plt.close()

print("PREPROCESS s", t.round(3), "speedup", (t[0] / t).round(2))

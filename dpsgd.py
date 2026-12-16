import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.func import functional_call, vmap, grad
from opacus.accountants.utils import get_noise_multiplier

import preprocess


def load(device="cpu", path="data/bloodmnist.npz", omp_threads=1):
    """Returns (train_x, train_y, test_x, test_y) as tensors on the given device."""
    d = np.load(path)

    train_x = torch.from_numpy(preprocess.normalize(d["train_images"], omp_threads))
    test_x = torch.from_numpy(preprocess.normalize(d["test_images"], omp_threads))

    train_y = torch.from_numpy(d["train_labels"].ravel().astype(np.int64))

    test_y = torch.from_numpy(d["test_labels"].ravel().astype(np.int64))

    return train_x.to(device), train_y.to(device), test_x.to(device), test_y.to(device)


def make_model():
    # mixing the samples 
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),

        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
        nn.Linear(64, 8))


def evaluate(model, x, y):
    with torch.no_grad():
        out = model(x)
        loss = F.cross_entropy(out, y).item()
        accuracy = (out.argmax(1) == y).float().mean().item()
    return loss, accuracy


def now(device):
    """Current time. Waits for the GPU first so that timings are real."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def train(data, eps=None, seed=0, epochs=20, batch=256, lr=None, clip=1.0, delta=1e-5):
    """Trains the model. eps=None means no privacy.
    Returns per-epoch test accuracy and loss, plus timings of each phase."""
    train_x, train_y, test_x, test_y = data
    device = train_x.device

    if lr is None:
        if eps is None:
            lr = 0.03
        else:
            lr = 0.25

    torch.manual_seed(seed)
    n = len(train_x)
    q = batch / n  # probability that each example is in a given batch

    steps_per_epoch = round(1 / q)

    model = make_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    if eps is None:
        sigma = 0.0
    else:
        sigma = get_noise_multiplier(target_epsilon=eps, target_delta=delta,
                                     sample_rate=q, epochs=epochs, accountant="rdp")

    # Loss of a single example, and its gradient computed for a whole batch at once.
    def single_loss(params, x, y):
        output = functional_call(model, params, (x[None],))
        return F.cross_entropy(output, y[None])

    per_sample_grads = vmap(grad(single_loss), in_dims=(None, 0, 0))

    t_grad = 0.0
    t_clip = 0.0
    t_noise = 0.0
    t_step = 0.0
    accuracies = []
    losses = []

    start = now(device)
    for epoch in range(epochs):
        for i in range(steps_per_epoch):
            #  every example is included with probability q.
            idx = (torch.rand(n, device=device) < q).nonzero().squeeze(1)
            if len(idx) == 0:
                continue
            x = train_x[idx]
            y = train_y[idx]

            optimizer.zero_grad()
            t0 = now(device)

            if eps is None:
                #  one batched gradient.
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                t1 = now(device)
                t_grad += t1 - t0
                t0 = t1
            else:
                #  Gradient of every example separately.
                params = {}

                for name, p in model.named_parameters():
                    params[name] = p.detach()
                grads = per_sample_grads(params, x, y)
                t1 = now(device)
                t_grad += t1 - t0
                t0 = t1

                #  Clip each example's gradient to norm <= clip
                squared_norms = torch.zeros(len(idx), device=device)
                for name in grads:
                    squared_norms += grads[name].flatten(1).pow(2).sum(1)
                norms = torch.sqrt(squared_norms)
                scale = (clip / (norms + 1e-6)).clamp(max=1.0)

                summed = {}
                for name in grads:
                    summed[name] = torch.einsum("b,b...->...", scale, grads[name])
                t1 = now(device)
                t_clip += t1 - t0
                t0 = t1

                #  Add noise and divide by the expected batch size.
                for name, p in model.named_parameters():
                    noise = sigma * clip * torch.randn_like(summed[name])
                    p.grad = (summed[name] + noise) / batch
                t1 = now(device)
                t_noise += t1 - t0
                t0 = t1

            optimizer.step()
            t_step += now(device) - t0

        loss, accuracy = evaluate(model, test_x, test_y)

        losses.append(loss)
        accuracies.append(accuracy)

    total = now(device) - start

    return {"eps": eps, "seed": seed, "sigma": sigma, "batch": batch, "epochs": epochs,
            "acc": accuracies, "loss": losses, "total": total,
            "t_grad": t_grad, "t_clip": t_clip, "t_noise": t_noise, "t_step": t_step}

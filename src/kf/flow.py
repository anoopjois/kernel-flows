"""Parametric Kernel Flows, Algorithm 1 of Owhadi & Yoo (2019).

Each step: draw a fresh batch (s_f, s_c subset of s_f), compute rho and its analytic gradient,
update theta with Adam (default) or the paper-style normalised step (opt="nsgd").
Final estimate = mean theta over the last 20% of steps.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .kernels import KernelSpec
from .rho import rho_and_grad, sample_batch


class Adam:
    def __init__(self, lr: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, theta: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros_like(theta)
            self.v = np.zeros_like(theta)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad * grad
        mhat = self.m / (1 - self.b1 ** self.t)
        vhat = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * mhat / (np.sqrt(vhat) + self.eps)


class NormalisedSGD:
    """theta <- theta - lr * grad / ||grad|| (paper-style step)."""

    def __init__(self, lr: float = 1e-2):
        self.lr = lr

    def step(self, theta: np.ndarray, grad: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(grad)
        if n == 0.0:
            return theta.copy()
        return theta - self.lr * grad / n


def make_optimizer(opt: str, lr: float = 1e-2):
    if opt == "adam":
        return Adam(lr=lr)
    if opt == "nsgd":
        return NormalisedSGD(lr=lr)
    raise ValueError(f"unknown optimizer {opt!r} (expected 'adam' or 'nsgd')")


def kernel_flow(
    X: np.ndarray,
    y: np.ndarray,
    spec: KernelSpec,
    theta0,
    N_f: int,
    n_steps: int,
    N_c: int | None = None,
    opt: str = "adam",
    lr: float = 1e-2,
    seed: int = 0,
    run_dir: str | Path | None = None,
    log_every: int = 10,
    config: dict | None = None,
    batches_per_step: int = 1,
    lr_schedule: str = "constant",
    lr_min: float = 1e-4,
) -> dict:
    """Run Algorithm 1. Returns dict with theta_final, theta_hist (n_steps+1, p), rho_hist (n_steps,).

    rho_hist[t] is rho on the batch drawn at step t (mean over the batches if batches_per_step > 1),
    evaluated at theta before the update.
    batches_per_step > 1: average rho and its gradient over that many fresh (s_f, s_c) draws per step.
    lr_schedule "cosine": lr_t = lr_min + (lr - lr_min) (1 + cos(pi t / (n_steps - 1))) / 2, t = 0..n_steps-1.
    Defaults reproduce the original single-batch, constant-lr algorithm exactly.
    If run_dir is given, writes run_dir/metrics.csv (every `log_every` steps) and run_dir/config.json.
    """
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    N = X.shape[0]
    if N_c is None:
        N_c = int(round(N_f / 2))
    rng = np.random.default_rng(seed)
    optimizer = make_optimizer(opt, lr)

    theta = np.array(theta0, dtype=np.float64)
    theta_hist = np.empty((n_steps + 1, theta.size))
    theta_hist[0] = theta
    rho_hist = np.empty(n_steps)

    for t in range(n_steps):
        if lr_schedule == "cosine":
            frac = t / (n_steps - 1) if n_steps > 1 else 1.0
            optimizer.lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + np.cos(np.pi * frac))
        if batches_per_step == 1:
            s_f, c = sample_batch(rng, N, N_f, N_c)
            r, g = rho_and_grad(X, y, theta, spec, s_f, c)
        else:
            r, g = 0.0, np.zeros_like(theta)
            for _ in range(batches_per_step):
                s_f, c = sample_batch(rng, N, N_f, N_c)
                rb, gb = rho_and_grad(X, y, theta, spec, s_f, c)
                r += rb / batches_per_step
                g += gb / batches_per_step
        rho_hist[t] = r
        theta = optimizer.step(theta, g)
        theta_hist[t + 1] = theta

    n_tail = max(1, int(round(0.2 * n_steps)))
    theta_final = theta_hist[-n_tail:].mean(axis=0)

    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "metrics.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["step", "rho"] + [f"theta_{i}" for i in range(theta.size)])
            for t in range(0, n_steps, log_every):
                wr.writerow([t, repr(rho_hist[t])] + [repr(v) for v in theta_hist[t]])
        cfg = {
            "N": N, "N_f": N_f, "N_c": N_c, "n_steps": n_steps, "opt": opt, "lr": lr, "seed": seed,
            "log_every": log_every, "theta0": [float(v) for v in np.atleast_1d(theta0)],
            "batches_per_step": batches_per_step, "lr_schedule": lr_schedule,
            "lr_min": lr_min if lr_schedule == "cosine" else None,
            "spec": {"d": spec.d, "isotropic": spec.isotropic, "learn_lam": spec.learn_lam, "lam": spec.lam},
        }
        if config:
            cfg.update(config)
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    return {"theta_final": theta_final, "theta_hist": theta_hist, "rho_hist": rho_hist}

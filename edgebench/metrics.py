"""Latency benchmarking and functional-parity metrics."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class LatencyStats:
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p99_ms: float
    throughput_ips: float  # inferences per second


def benchmark(run_fn, x: np.ndarray, warmup: int = 10, iters: int = 50) -> LatencyStats:
    """Time run_fn(x). Warm-up runs are discarded (caches, lazy init)."""
    for _ in range(warmup):
        run_fn(x)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run_fn(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.asarray(times)
    batch = x.shape[0]
    return LatencyStats(
        mean_ms=float(t.mean()),
        p50_ms=float(np.percentile(t, 50)),
        p90_ms=float(np.percentile(t, 90)),
        p99_ms=float(np.percentile(t, 99)),
        throughput_ips=float(batch * 1000.0 / t.mean()),
    )


@dataclass
class Parity:
    max_abs_err: float
    mean_cosine: float
    top1_agreement: float  # share of inputs where argmax matches the reference
    top5_overlap: float


def parity(ref: list[np.ndarray], out: list[np.ndarray]) -> Parity:
    """Compare a runtime's outputs to the PyTorch reference on the same inputs."""
    r = np.concatenate(ref).astype(np.float64)
    o = np.concatenate(out).astype(np.float64)
    if r.shape != o.shape:
        raise ValueError(f"shape mismatch {r.shape} vs {o.shape}")
    denom = np.linalg.norm(r, axis=1) * np.linalg.norm(o, axis=1)
    cos = (r * o).sum(1) / np.maximum(denom, np.finfo(np.float64).tiny)
    top5_r = np.argsort(-r, axis=1)[:, :5]
    top5_o = np.argsort(-o, axis=1)[:, :5]
    overlap = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(top5_r, top5_o)])
    return Parity(
        max_abs_err=float(np.abs(r - o).max()),
        mean_cosine=float(cos.mean()),
        top1_agreement=float((r.argmax(1) == o.argmax(1)).mean()),
        top5_overlap=float(overlap),
    )

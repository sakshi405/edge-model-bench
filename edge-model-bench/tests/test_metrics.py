import numpy as np
import pytest

from edgebench.metrics import benchmark, parity


def test_parity_identical_outputs():
    rng = np.random.default_rng(0)
    ref = [rng.normal(size=(1, 1000)).astype(np.float32) for _ in range(4)]
    p = parity(ref, [r.copy() for r in ref])
    assert p.max_abs_err == 0
    assert p.top1_agreement == 1.0
    assert p.top5_overlap == 1.0
    assert p.mean_cosine == pytest.approx(1.0)


def test_parity_detects_top1_flip():
    ref = [np.array([[0.1, 0.9, 0.0]]), np.array([[0.8, 0.1, 0.1]])]
    out = [np.array([[0.9, 0.1, 0.0]]), np.array([[0.8, 0.1, 0.1]])]
    p = parity(ref, out)
    assert p.top1_agreement == 0.5
    assert p.max_abs_err == pytest.approx(0.8)


def test_parity_handles_tiny_logits():
    # Random-weight models emit very small logits; cosine must still be 1 for equal outputs.
    ref = [np.full((1, 10), 1e-9)]
    assert parity(ref, ref).mean_cosine == pytest.approx(1.0)


def test_parity_shape_mismatch_raises():
    with pytest.raises(ValueError):
        parity([np.zeros((1, 10))], [np.zeros((1, 5))])


def test_benchmark_reports_sane_stats():
    x = np.zeros((2, 4), dtype=np.float32)
    stats = benchmark(lambda a: a * 2, x, warmup=2, iters=20)
    assert 0 <= stats.p50_ms <= stats.p90_ms <= stats.p99_ms
    assert stats.throughput_ips > 0

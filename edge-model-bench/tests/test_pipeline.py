"""End-to-end: export -> run on each runtime -> check functional parity.

Uses random weights and a small input so it runs offline in CI in under a minute.
"""
import json

import pytest

from edgebench.cli import main
from edgebench.models import load_model


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    rows = main(["--model", "mobilenet_v3_small", "--no-pretrained", "--size", "96",
                 "--iters", "5", "--warmup", "2", "--parity-samples", "8",
                 "--threads", "2", "--out", str(out)])
    return {r["runtime"]: r for r in rows}, out


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        load_model("not_a_model", pretrained=False)


def test_all_runtimes_ran(results):
    rows, _ = results
    assert set(rows) == {"pytorch", "onnx_fp32", "onnx_int8", "tflite_fp32"}


@pytest.mark.parametrize("runtime", ["onnx_fp32", "tflite_fp32"])
def test_fp32_exports_match_pytorch(results, runtime):
    row = results[0][runtime]
    assert row["top1_agreement"] == 1.0
    assert row["mean_cosine"] > 0.9999


def test_int8_is_smaller_and_close(results):
    rows, _ = results
    assert rows["onnx_int8"]["size_mb"] < rows["onnx_fp32"]["size_mb"] / 2
    assert rows["onnx_int8"]["mean_cosine"] > 0.98


def test_reports_written(results):
    _, out = results
    data = json.loads((out / "mobilenet_v3_small.json").read_text())
    assert data["meta"]["input"] == [1, 3, 96, 96]
    assert (out / "mobilenet_v3_small.md").read_text().startswith("## mobilenet_v3_small")

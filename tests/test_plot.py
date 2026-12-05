import json

from edgebench.plot import main


def test_charts_written(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    rows = [{"runtime": k, "p50_ms": v, "size_mb": s} for k, v, s in
            [("pytorch", 5.0, None), ("onnx_fp32", 2.0, 10.0), ("onnx_int8", 1.5, 3.0), ("tflite_fp32", 1.4, 10.1)]]
    meta = {"model": "mobilenet_v3_small", "input": [1, 3, 224, 224], "threads": 2}
    (res / "mobilenet_v3_small.json").write_text(json.dumps({"meta": meta, "results": rows}))
    written = main(["--results", str(res), "--out", str(tmp_path / "img")])
    assert len(written) == 4
    assert all(p.stat().st_size > 10_000 for p in written)

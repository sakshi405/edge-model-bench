"""edgebench: export a model to several runtimes, then benchmark and compare them.

Example:
    python -m edgebench.cli --model mobilenet_v3_small --iters 50
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .export import export_onnx, export_tflite, quantize_onnx_int8
from .metrics import benchmark, parity
from .models import SUPPORTED, load_model, sample_inputs
from .runtimes import OnnxRunner, TFLiteRunner, TorchRunner

ALL_RUNTIMES = ["pytorch", "onnx_fp32", "onnx_int8", "tflite_fp32"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="mobilenet_v3_small", choices=sorted(SUPPORTED))
    p.add_argument("--no-pretrained", action="store_true", help="random weights, no download")
    p.add_argument("--runtimes", nargs="+", default=ALL_RUNTIMES, choices=ALL_RUNTIMES)
    p.add_argument("--size", type=int, default=224, help="input resolution")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--parity-samples", type=int, default=16)
    p.add_argument("--calib-samples", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("results"))
    return p.parse_args(argv)


def build_runners(args, model, sample):
    art = args.out / "artifacts" / args.model
    runners = {}
    if "pytorch" in args.runtimes:
        runners["pytorch"] = (TorchRunner(model, args.threads), None)
    need_onnx = {"onnx_fp32", "onnx_int8"} & set(args.runtimes)
    if need_onnx:
        fp32 = export_onnx(model, sample, art / "model_fp32.onnx")
        if "onnx_fp32" in args.runtimes:
            runners["onnx_fp32"] = (OnnxRunner(fp32, args.threads, "onnx_fp32"), fp32)
        if "onnx_int8" in args.runtimes:
            calib = [t.numpy() for t in sample_inputs(1, args.size, args.calib_samples, seed=123)]
            int8 = quantize_onnx_int8(fp32, art / "model_int8.onnx", calib)
            runners["onnx_int8"] = (OnnxRunner(int8, args.threads, "onnx_int8"), int8)
    if "tflite_fp32" in args.runtimes:
        tfl = export_tflite(model, sample, art / "model_fp32.tflite")
        runners["tflite_fp32"] = (TFLiteRunner(tfl, args.threads), tfl)
    return runners


def to_markdown(rows: list[dict]) -> str:
    cols = ["runtime", "size_mb", "p50_ms", "p90_ms", "throughput_ips", "top1_agreement", "mean_cosine", "max_abs_err"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("-" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, pretrained=not args.no_pretrained)
    sample = sample_inputs(1, args.size, 1)[0]
    runners = build_runners(args, model, sample)

    # The PyTorch reference is always computed, even if not benchmarked.
    ref_runner = TorchRunner(model, args.threads)
    inputs = [t.numpy() for t in sample_inputs(1, args.size, args.parity_samples, seed=7)]
    ref_out = [ref_runner.run(x) for x in inputs]

    rows = []
    for key, (runner, path) in runners.items():
        lat = benchmark(runner.run, inputs[0], args.warmup, args.iters)
        par = parity(ref_out, [runner.run(x) for x in inputs])
        row = {"runtime": key, "size_mb": round(path.stat().st_size / 1e6, 2) if path else None}
        row.update({k: round(v, 3) for k, v in asdict(lat).items()})
        row.update({k: float(f"{v:.6g}") for k, v in asdict(par).items()})  # keep tiny errors visible
        rows.append(row)
        print(f"[{key}] p50={row['p50_ms']} ms  top1_agree={row['top1_agreement']}")

    meta = {"model": args.model, "pretrained": not args.no_pretrained, "input": [1, 3, args.size, args.size],
            "threads": args.threads, "iters": args.iters}
    (args.out / f"{args.model}.json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2))
    md = f"## {args.model} ({'pretrained' if meta['pretrained'] else 'random weights'}, {args.threads} threads)\n\n"
    md += to_markdown(rows) + "\n"
    (args.out / f"{args.model}.md").write_text(md)
    print("\n" + md)
    return rows


if __name__ == "__main__":
    main()

"""Draw README charts from benchmark result files.

Example:
    python -m edgebench.plot --results docs/sample_results --out docs/images

Writes latency and model-size bar charts in a light and a dark version, so the
README can show the one that matches the reader's GitHub theme.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (CI, servers)
import matplotlib.pyplot as plt  # noqa: E402

RUNTIMES = [("pytorch", "PyTorch"), ("onnx_fp32", "ONNX FP32"), ("onnx_int8", "ONNX INT8"), ("tflite_fp32", "TFLite FP32")]
MODEL_ORDER = ["mobilenet_v3_small", "mobilenet_v2", "efficientnet_b0", "resnet18"]
MODEL_LABELS = {"mobilenet_v3_small": "MobileNetV3-S", "mobilenet_v2": "MobileNetV2",
                "efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet-18"}

# Colour-blind-checked categorical palette, one colour per runtime in a fixed order.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", muted="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", ink="#efefef", muted="#9c9c9c", grid="#303030", axis="#474747",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}


def load_results(folder: Path) -> dict[str, dict[str, dict]]:
    """{model: {runtime: row}} for every <model>.json in the folder."""
    out = {}
    for f in sorted(folder.glob("*.json")):
        data = json.loads(f.read_text())
        out[data["meta"]["model"]] = {r["runtime"]: r for r in data["results"]}
    if not out:
        raise FileNotFoundError(f"no result .json files in {folder}")
    return out


def _grouped_bars(ax, theme, models, series, ylabel):
    """series: list of (label, colour, [value per model]); None values are skipped."""
    n = len(series)
    width = 0.8 / n
    for i, (label, colour, values) in enumerate(series):
        xs = [m + (i - (n - 1) / 2) * width for m in range(len(models))]
        pts = [(x, v) for x, v in zip(xs, values) if v is not None]
        ax.bar([p[0] for p in pts], [p[1] for p in pts], width=width, color=colour, label=label,
               edgecolor=theme["surface"], linewidth=1.5, zorder=3)  # thin surface gap between bars
    ax.set_xticks(range(len(models)), [MODEL_LABELS.get(m, m) for m in models])
    ax.set_ylabel(ylabel, color=theme["muted"], fontsize=10)
    ax.set_facecolor(theme["surface"])
    ax.grid(axis="y", color=theme["grid"], linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.tick_params(colors=theme["muted"], length=0, labelsize=10)
    ax.tick_params(axis="x", colors=theme["ink"], labelsize=10.5, pad=8)
    leg = ax.legend(loc="lower left", ncol=n, frameon=False, fontsize=10, bbox_to_anchor=(-0.01, 1.01),
                    handlelength=1, handleheight=1, columnspacing=1.4)
    for t in leg.get_texts():
        t.set_color(theme["ink"])


def _figure(theme, title, subtitle):
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    fig.patch.set_facecolor(theme["surface"])
    fig.text(0.06, 0.95, title, fontsize=14, fontweight="bold", color=theme["ink"])
    fig.text(0.06, 0.905, subtitle, fontsize=10, color=theme["muted"])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.10)
    return fig, ax


def plot_latency(results, theme, path: Path, subtitle: str):
    models = [m for m in MODEL_ORDER if m in results] + [m for m in results if m not in MODEL_ORDER]
    series = [(label, theme["series"][i], [results[m].get(key, {}).get("p50_ms") for m in models])
              for i, (key, label) in enumerate(RUNTIMES)]
    fig, ax = _figure(theme, "Median latency per image (ms, lower is better)", subtitle)
    _grouped_bars(ax, theme, models, series, "p50 latency (ms)")
    fig.savefig(path, facecolor=theme["surface"])
    plt.close(fig)


def plot_size(results, theme, path: Path, subtitle: str):
    models = [m for m in MODEL_ORDER if m in results] + [m for m in results if m not in MODEL_ORDER]
    fp32 = [results[m].get("onnx_fp32", {}).get("size_mb") for m in models]
    int8 = [results[m].get("onnx_int8", {}).get("size_mb") for m in models]
    # Same colours as the latency chart: ONNX FP32 is series 2, ONNX INT8 is series 3.
    series = [("ONNX FP32", theme["series"][1], fp32), ("ONNX INT8", theme["series"][2], int8)]
    fig, ax = _figure(theme, "Model file size (MB, lower is better)",
                      "Exported ONNX files. INT8 = static, per-channel quantization")
    _grouped_bars(ax, theme, models, series, "size (MB)")
    # Label only the INT8 bars, with how much smaller they are than FP32.
    for i, (a, b) in enumerate(zip(fp32, int8)):
        if a and b:
            ax.annotate(f"{a / b:.1f}× smaller", (i + 0.2, b), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9.5, color=theme["ink"])
    fig.savefig(path, facecolor=theme["surface"])
    plt.close(fig)


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"), help="folder with <model>.json files")
    p.add_argument("--out", type=Path, default=Path("docs/images"))
    p.add_argument("--subtitle", default=None, help="text under the title, e.g. the machine used")
    args = p.parse_args(argv)

    results = load_results(args.results)
    any_meta = json.loads(next(args.results.glob("*.json")).read_text())["meta"]
    subtitle = args.subtitle or f"Batch 1, {any_meta['input'][2]}×{any_meta['input'][3]} input, {any_meta['threads']} CPU threads"
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, theme in THEMES.items():
        for kind, fn in (("latency", plot_latency), ("size", plot_size)):
            path = args.out / f"{kind}_{name}.png"
            fn(results, theme, path, subtitle)
            written.append(path)
    for w in written:
        print(f"wrote {w}")
    return written


if __name__ == "__main__":
    main()

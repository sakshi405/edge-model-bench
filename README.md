# edge-model-bench

**Benchmark one PyTorch model on several edge inference runtimes, and check that the exported models still behave like the original.**

![Python](https://img.shields.io/badge/python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.29-005ced)
![LiteRT](https://img.shields.io/badge/TFLite%20%2F%20LiteRT-2.3-ff6f00)
![Tests](https://img.shields.io/badge/tests-pytest-green)
![Matplotlib](https://img.shields.io/badge/charts-matplotlib-11557c)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A model ready for a phone, laptop or car goes through format conversion and usually quantization before it ships. Each step can change its speed, its size and its predictions. `edge-model-bench` runs that whole path in one command:

1. **Export.** PyTorch → ONNX (FP32), ONNX → INT8 with static, calibrated quantization, and PyTorch → TFLite.
2. **Benchmark.** Measures each runtime's median and tail latency, throughput, and model file size.
3. **Check functional parity.** Compares each runtime's outputs to the PyTorch reference on the same inputs: top-1 agreement, top-5 overlap, cosine similarity and maximum absolute error.
4. **Report.** Writes a JSON file for scripts and dashboards and a Markdown table for people.

---

## Results

Four TorchVision classifiers, 224×224 input, batch size 1. Each was timed over 100 runs after 20 warm-up runs, and checked for parity on 64 inputs. Machine: 2-thread Intel Xeon CPU (cloud VM).

**Median latency (ms, lower is better)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/latency_dark.png">
  <img alt="Grouped bar chart of median latency per image for PyTorch, ONNX FP32, ONNX INT8 and TFLite FP32 across four models" src="docs/images/latency_light.png">
</picture>

| Model | PyTorch | ONNX FP32 | ONNX INT8 | TFLite FP32 | Best speed-up vs PyTorch |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 5.61 | 2.06 | 1.83 | **1.46** | 3.9× (TFLite) |
| MobileNetV2 | 13.55 | 3.35 | **2.21** | 3.80 | 6.1× (INT8) |
| EfficientNet-B0 | 24.57 | 8.07 | **6.49** | 7.35 | 3.8× (INT8) |
| ResNet-18 | 23.24 | 12.04 | **4.13** | 16.61 | 5.6× (INT8) |

**Model size (MB) and INT8 parity**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/size_dark.png">
  <img alt="Bar chart comparing FP32 and INT8 ONNX model file sizes for four models" src="docs/images/size_light.png">
</picture>

| Model | FP32 size | INT8 size | Size reduction | INT8 top-1 agreement | INT8 cosine similarity |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 10.15 | 2.91 | 3.5× | 96.9% | 0.9994 |
| MobileNetV2 | 13.94 | 3.90 | 3.6× | 87.5% | 0.9998 |
| EfficientNet-B0 | 21.05 | 6.19 | 3.4× | 87.5% | 0.9990 |
| ResNet-18 | 46.73 | 11.82 | 4.0× | 100% | 0.9998 |

The FP32 ONNX and TFLite exports matched PyTorch's top-1 prediction on **100%** of inputs for all four models. The full per-model tables, including p90 latency and throughput, are in [`docs/sample_results/`](docs/sample_results/).

> **Note:** These results used random weights, because the machine they ran on couldn't download pretrained weights. Latency and size are the same with any weights, since the model runs the same operations. INT8 parity depends on the weights, so for realistic accuracy numbers run with pretrained weights (the default; see Quick start).

### What the results show

- **ONNX Runtime and TFLite were 1.4–4× faster than eager PyTorch** for the same FP32 model, with identical predictions. The smallest gain was TFLite on ResNet-18.
- **INT8 cut model size by 3.4–4× for every model, but the speed gain varied with the architecture.** ResNet-18 ran 2.9× faster than its FP32 ONNX version, because its standard convolutions map onto the CPU's INT8 instructions. The MobileNets and EfficientNet are built from small depthwise convolutions and gained only 10–50%.
- **Quantization error depends on the model.** Lightweight models are more sensitive to INT8 rounding, which is why calibration data and per-channel quantization matter. This is also why NPU deployment flows, such as Qualcomm's AI stack, put so much work into quantization.
- **No runtime was fastest for every model.** TFLite led on MobileNetV3-Small, while ONNX Runtime INT8 led on the others. Pick the runtime by measuring each model on its target hardware.

---

## Quick start

```bash
git clone https://github.com/<your-username>/edge-model-bench.git
cd edge-model-bench

python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run a benchmark:

```bash
# Pretrained ImageNet weights (downloaded on first run)
python -m edgebench.cli --model mobilenet_v3_small

# Offline / CI: random weights, no download
python -m edgebench.cli --no-pretrained --iters 20

# Choose the model, runtimes and settings
python -m edgebench.cli --model resnet18 --runtimes onnx_fp32 onnx_int8 --threads 4 --iters 200
```

Results go to `results/<model>.json` and `results/<model>.md`, and the exported model files to `results/artifacts/<model>/`.

Draw the charts from any folder of results (light and dark versions are both written):

```bash
python -m edgebench.plot --results results --out docs/images --subtitle "Batch 1, 224×224, my laptop CPU"
```

### Command-line options

| Flag | Default | Description |
|---|---|---|
| `--model` | `mobilenet_v3_small` | `mobilenet_v3_small`, `mobilenet_v2`, `efficientnet_b0`, `resnet18` |
| `--no-pretrained` | off | Use random weights (no download) |
| `--runtimes` | all four | Any of `pytorch onnx_fp32 onnx_int8 tflite_fp32` |
| `--size` | `224` | Input resolution |
| `--threads` | `4` | CPU threads per runtime |
| `--warmup` / `--iters` | `10` / `50` | Untimed warm-up runs / timed runs |
| `--parity-samples` | `16` | Number of inputs used for the parity check |
| `--calib-samples` | `16` | Number of calibration batches for INT8 quantization |
| `--out` | `results` | Output folder |

---

## How it works

```
PyTorch model ──┬──────────────────────────────► PyTorch runner  (reference)
                ├─► ONNX FP32 ──┬──────────────► ONNX Runtime
                │               └─► INT8 (QDQ) ► ONNX Runtime
                └─► TFLite FP32 ───────────────► LiteRT interpreter
                                   │
                  same inputs → latency + parity vs reference → JSON / Markdown
```

| File | What it does |
|---|---|
| `edgebench/models.py` | Loads TorchVision models; makes deterministic, ImageNet-normalized sample inputs |
| `edgebench/export.py` | ONNX export (opset 17) with model check; static INT8 quantization (QDQ format, per-channel weights, calibration reader); TFLite export via `litert-torch` |
| `edgebench/runtimes.py` | One `Runner` per runtime, all with the same `.run(x)` interface, so adding a runtime means adding one class |
| `edgebench/metrics.py` | Latency benchmark (warm-up, p50/p90/p99, throughput) and parity metrics |
| `edgebench/cli.py` | Runs export → benchmark → parity → report |
| `edgebench/plot.py` | Draws the latency and model-size charts (light and dark) from the result JSON files |
| `tests/` | Unit tests for the metrics, and an end-to-end test that exports and runs all four runtimes |
| `.github/workflows/ci.yml` | GitHub Actions: runs the tests and a smoke benchmark, posts the results table to the job summary, and uploads the JSON and charts |

### Metrics

| Metric | Meaning |
|---|---|
| `p50_ms` / `p90_ms` / `p99_ms` | Median and tail latency per inference |
| `throughput_ips` | Inferences per second (batch size ÷ mean latency) |
| `size_mb` | Size of the exported model file |
| `top1_agreement` | Share of inputs where the predicted class matches PyTorch |
| `top5_overlap` | Average overlap between the top-5 classes and PyTorch's |
| `mean_cosine` | Cosine similarity between the output logits and PyTorch's |
| `max_abs_err` | Largest absolute difference in any logit |

---

## Testing

```bash
pytest -q
```

The 12 tests run offline in about 15 seconds. They cover parity math edge cases (identical outputs, flipped predictions, very small logits, shape mismatch), an end-to-end check, and a check that the charts are drawn. The end-to-end check confirms the FP32 exports match PyTorch, and that INT8 is at least 2× smaller while staying close to the reference.

---

## License

[MIT](LICENSE)

## mobilenet_v2 (random weights, 2 threads)

| runtime | size_mb | p50_ms | p90_ms | throughput_ips | top1_agreement | mean_cosine | max_abs_err |
|---|---|---|---|---|---|---|---|
| pytorch | - | 13.55 | 17.17 | 69.51 | 1 | 1 | 0 |
| onnx_fp32 | 13.94 | 3.351 | 3.455 | 296.4 | 1 | 1 | 2.165e-15 |
| onnx_int8 | 3.9 | 2.209 | 2.551 | 433 | 0.875 | 0.9998 | 1.391e-10 |
| tflite_fp32 | 14 | 3.798 | 4.854 | 246.7 | 1 | 1 | 6.217e-15 |

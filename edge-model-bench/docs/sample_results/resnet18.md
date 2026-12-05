## resnet18 (random weights, 2 threads)

| runtime | size_mb | p50_ms | p90_ms | throughput_ips | top1_agreement | mean_cosine | max_abs_err |
|---|---|---|---|---|---|---|---|
| pytorch | - | 23.24 | 24.08 | 42.72 | 1 | 1 | 0 |
| onnx_fp32 | 46.73 | 12.04 | 12.31 | 82.77 | 1 | 1 | 5.245e-06 |
| onnx_int8 | 11.82 | 4.128 | 4.202 | 240.8 | 1 | 0.9998 | 0.1704 |
| tflite_fp32 | 46.76 | 16.61 | 17.03 | 59.89 | 1 | 1 | 8.106e-06 |

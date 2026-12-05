## efficientnet_b0 (random weights, 2 threads)

| runtime | size_mb | p50_ms | p90_ms | throughput_ips | top1_agreement | mean_cosine | max_abs_err |
|---|---|---|---|---|---|---|---|
| pytorch | - | 24.57 | 25.96 | 40.86 | 1 | 1 | 0 |
| onnx_fp32 | 21.05 | 8.074 | 8.696 | 121 | 1 | 1 | 1.084e-19 |
| onnx_int8 | 6.19 | 6.49 | 7.888 | 146.4 | 0.875 | 0.999 | 8.519e-15 |
| tflite_fp32 | 21.17 | 7.35 | 7.626 | 134.4 | 1 | 1 | 2.846e-19 |

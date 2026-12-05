## mobilenet_v3_small (random weights, 2 threads)

| runtime | size_mb | p50_ms | p90_ms | throughput_ips | top1_agreement | mean_cosine | max_abs_err |
|---|---|---|---|---|---|---|---|
| pytorch | - | 5.614 | 6.004 | 174.1 | 1 | 1 | 0 |
| onnx_fp32 | 10.15 | 2.056 | 2.117 | 485.2 | 1 | 1 | 9.021e-16 |
| onnx_int8 | 2.91 | 1.834 | 1.895 | 543.6 | 0.9688 | 0.9994 | 1.069e-10 |
| tflite_fp32 | 10.23 | 1.457 | 1.533 | 681.9 | 1 | 1 | 2.554e-15 |

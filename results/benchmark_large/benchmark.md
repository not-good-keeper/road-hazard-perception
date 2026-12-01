| variant | device | format | size_MB | gzip_MB | params_M | nonzero_params_M | gflops | mAP50 | mAP50_95 | latency_inference_ms | latency_end_to_end_ms | fps_end_to_end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| large_pt_fp16 | cuda | .pt | 250.786 | 229.615 | 26.181 | 26.181 | 93.496 | 0.809 | 0.550 | 20.775 | 28.456 | 35.142 |
| large_trt_fp16 | cuda | .engine | 53.254 | 45.966 |  |  |  | 0.811 | 0.554 | 4.636 | 12.629 | 79.185 |
| large_pt_cpu | cpu | .pt | 250.786 | 229.615 | 26.181 | 26.181 | 93.496 |  |  | 202.661 | 211.815 | 4.721 |

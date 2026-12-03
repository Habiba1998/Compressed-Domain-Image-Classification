| model | params | best_test_acc_pct | best_epoch | final_test_acc_pct | final_train_acc_pct | model_only_ms_per_img | model_only_fps | end_to_end_ms_per_img | end_to_end_fps | model_only_speedup_vs_dct |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-18 (AMP, batch 128) | about 11.2 M | 93.33 | 92 | 93.33 | 100.0 | 0.1242 | 8054 | 0.5773 | 1732 | 2.22 |
| ResNet-18 (4 workers) | about 11.2 M | 93.33 | 92 | 93.33 | 100.0 | 0.3359 | 2977 | 0.6014 | 1663 | 6.01 |
| ResNet-18 (0 workers) | about 11.2 M | 93.33 | 92 | 93.33 | 100.0 | 0.2895 | 3455 | 0.7702 | 1298 | 5.18 |
| DCT run B | 11,963,341 | 83.87 | 97 | 83.7 | 99.53 | 0.0558 | 17907 | - | - | 1.0 |

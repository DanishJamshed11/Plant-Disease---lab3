| baseline_id | model | accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | roc_auc_ovr_macro | pr_auc_macro | params_M | size_mb | latency_ms_per_sample | latency_p95_ms | latency_device | best_val_epoch | n_test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | custom_cnn | 0.8553 | 0.8263 | 0.8104 | 0.7983 | 0.8797 | 0.8553 | 0.8561 | 0.9965 | 0.9040 | 1.2510 | 15.1300 | 4.1200 | 4.2500 | GPU | 4 | 8212 |
| 2 | mobilenetv2 | 0.9473 | 0.9276 | 0.9301 | 0.9263 | 0.9490 | 0.9473 | 0.9469 | 0.9990 | 0.9730 | 2.3070 | 22.3000 | 5.6200 | 6.4100 | GPU | 4 | 8212 |
| 3 | resnet50 | 0.9675 | 0.9655 | 0.9626 | 0.9630 | 0.9698 | 0.9675 | 0.9675 | 0.9997 | 0.9897 | 23.6660 | 211.3900 | 12.0800 | 12.4500 | GPU | 5 | 8212 |
| 4 | efficientnetb0 | 0.9592 | 0.9504 | 0.9474 | 0.9474 | 0.9603 | 0.9592 | 0.9587 | 0.9994 | 0.9830 | 4.0980 | 29.5100 | 8.5000 | 8.9300 | GPU | 5 | 8212 |

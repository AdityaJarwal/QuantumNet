# QuantumNet Baselines — IBM watsonx.ai, seed 5 only

Same split for all: 2563 train / 549 val / 550 test, seed 42, 8 epochs.
Run on IBM watsonx.ai, Runtime 25.1 on Python 3.12 XS (CPU, 2 vCPU, 8 GB RAM).

| Model | Best val | Test | Time |
|---|---:|---:|---:|
| ResNet50 (frozen backbone) | 0.9526 | 0.9382 | 5903s (~98 min) |
| MobileNetV2 (frozen backbone) | 0.9654 | 0.9455 | 4146s (~69 min) |
| SimpleCNN (from scratch) | 0.9162 | 0.8764 | 4763s (~79 min) |

Kaggle single-seed numbers, for comparison:
ResNet50 0.9418, MobileNetV2 0.9473, SimpleCNN 0.8945.

QuantumNet Part 2, from v7 (6 seeds, mean):
Hybrid 0.9497 ± 0.0039, Classical control 0.9524 ± 0.0034, p = 0.46875 (not significant).

## What this means

- MobileNetV2 is the best baseline on IBM: test 0.9455, close to Kaggle 0.9473, and close to Hybrid 0.9497 / Classical 0.9524.
- ResNet50 is next: test 0.9382, close to Kaggle 0.9418.
- SimpleCNN is weakest, as expected for a small CNN trained from scratch: test 0.8764, below Kaggle 0.8945.
- All three baselines are below the two-stage Hybrid / Classical models, so the two-stage recipe (ResNet-50 features + bottleneck) is still the winner.

## Note on the results file

Each run overwrote `working/baselines_multiseed.json` in IBM after a kernel restart, so that file alone holds only the last run (SimpleCNN).
The three seed-5 test values above, combined, are:
{"resnet50": {"5": 0.9382}, "mobilenetv2": {"5": 0.9455}, "simple_cnn": {"5": 0.8764}}

Full 18 runs (3 models x 6 seeds) were not run — about 25+ hours on this CPU, not recommended.
Wilcoxon vs Hybrid / Classical needs 6 seeds per model, so it cannot be done from seed 5 alone.

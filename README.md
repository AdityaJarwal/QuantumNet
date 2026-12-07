# QuantumNet — Hybrid Classical-Quantum Transfer Learning for Diabetic Retinopathy Screening

Controlled reproduction and critical re-evaluation of QuantumNet (Bali et al., 2025), run on IBM watsonx.ai and Kaggle.

Dataset: APTOS 2019 (3,662 images, No DR vs Referable DR).
Split: 2563 train / 549 val / 550 test, seed 42.

## Notebooks

- `notebooks/quantumnet-ibm-watsonx-v7.ipynb` — Part 2: ResNet-50 feature extraction, Hybrid QuantumNet (4 qubits, 6 layers) vs matched Classical control, plus ablation. Run on IBM watsonx.ai, Runtime 25.1 on Python 3.12 XS (CPU).
- `notebooks/quantumnet-baselines-ibm-v2.ipynb` — Baselines: ResNet50 and MobileNetV2 (frozen backbones, new 2-class heads, 8 epochs), seed 5.
- `notebooks/quantumnet-baselines-ibm-v3.ipynb` — Baselines: SimpleCNN (small CNN from scratch, 8 epochs), seed 5.

## Results — IBM watsonx.ai, seed 5

| Model | Best val | Test | Time |
|---|---:|---:|---:|
| ResNet50 | 0.9526 | 0.9382 | 5903s (~98 min) |
| MobileNetV2 | 0.9654 | 0.9455 | 4146s (~69 min) |
| SimpleCNN | 0.9162 | 0.8764 | 4763s (~79 min) |

Kaggle single-seed, for comparison: ResNet50 0.9418, MobileNetV2 0.9473, SimpleCNN 0.8945.

QuantumNet Part 2 (6 seeds, mean): Hybrid 0.9497 ± 0.0039, Classical control 0.9524 ± 0.0034, p = 0.46875 (not significant). The gain came from two-stage training and the bottleneck, not the quantum circuit.

Full results in `results/baselines-final-results.md` and `results/baselines_multiseed.json`.

Note: each IBM run overwrote `working/baselines_multiseed.json` after a kernel restart, so the combined seed-5 values in `results/` were put together from the notebook outputs.

## How to run

1. Join the APTOS 2019 competition on Kaggle, create a legacy API key, and download `kaggle.json`.
2. In section 2 of a notebook, put your Kaggle username and key in the `KAGGLE_USERNAME` / `KAGGLE_KEY` cells. Do NOT commit your real `kaggle.json` — it is in `.gitignore`.
3. Run All. On IBM CPU, one baseline seed takes about 1–1.5 hours. Stop the runtime (Kernel → Shutdown) when done, to save free CUH.

## Authors

Nayan Prakash, Divyanshu Singh Chauhan, Aditya Jarwal — CSE (Data Science & Analytics), IIIT Sonepat.

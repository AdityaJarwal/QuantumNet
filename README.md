# QuantumNet — Hybrid Classical-Quantum Transfer Learning for Diabetic Retinopathy Screening

Controlled reproduction and critical re-evaluation of QuantumNet (Bali et al., 2025), run on IBM watsonx.ai.

Dataset: APTOS 2019 (3,662 images, No DR vs Referable DR).
Split: 2563 train / 549 val / 550 test, seed 42.
Task: binary — No DR (label 0) vs Referable DR (label 1, diagnosis > 0).

## The main experiment — Hybrid vs Classical (Part 2)

This is the core of the project. The three baselines below are comparisons for it, not the main result.

**Two-stage transfer learning, the same for both models:**
1. A frozen ResNet-50 (ImageNet weights) turns each eye image into 2,048 features.
2. A bottleneck compresses those 2,048 features down to just 4 numbers.
3. A small head then makes the final No DR / Referable DR decision from those 4 numbers.

The only thing that changes between the two models is step 3:
- **Hybrid QuantumNet:** the head is a quantum circuit — 4 qubits, 6 layers, built with PennyLane. The 4 bottleneck numbers are encoded into the circuit, and the circuit's output is read out as the prediction.
- **Classical control:** the head is a matched dense layer — 4 inputs to 4 outputs with a tanh activation. Same 4 inputs, same size, same training, so the comparison is fair. It is the classical version of the same head, with no quantum part.

Both were trained the same way, on the same split, for 6 seeds [0, 1, 2, 3, 4, 5].

**Results (6 seeds, mean ± std):**

| Model | Test accuracy |
|---|---:|
| Hybrid QuantumNet (4 qubits, 6 layers) | 0.9497 ± 0.0039 |
| Classical control (matched 4-to-4 dense head) | 0.9524 ± 0.0034 |

Difference: −0.27 percentage points, Wilcoxon p = **0.46875** — not significant. In plain words: the hybrid and the classical control are essentially tied. The quantum circuit did not beat its matched classical twin.

Best single runs: Hybrid best 0.9545 (seeds 0 and 4), Classical best 0.9582 (seed 5). Hybrid won seeds 0 (+0.36 pp) and 4 (+0.72 pp); Classical won the other four seeds.

**What actually made the difference:**
Both two-stage models beat an end-to-end ResNet-50 (93.70% ± 0.36%) on all six seeds, p = 0.031. So the real winner is the **two-stage recipe** — ResNet-50 features plus the 2,048 → 4 bottleneck — not the quantum circuit itself.

**Ablation (Section VI.D of the paper, not in the original Bali paper):**
Qubits [2, 4, 6] × layers [1, 3, 6], 3 seeds each.
- Worst: 2 qubits / 1 layer, 91.27% ± 2.39%.
- Best: 2 qubits / 6 layers, 94.97%.
- Larger circuits (4 and 6 qubits): 94.48–94.91%, no gain, while simulation time rose (4 qubits 28s → 70s, 6 qubits 40s → 75s).
- A PCA bottleneck instead of the learned bottleneck failed: 81.82%.

Conclusion: bigger quantum circuits do not help here — accuracy saturates early.

Notebook: `notebooks/quantumnet-ibm-watsonx-v7.ipynb` — ResNet-50 feature extraction, Hybrid vs Classical, plus ablation. Run on IBM watsonx.ai, Runtime 25.1 on Python 3.12 XS (CPU).

## The baselines — how do simple models compare?

The baselines test whether a simpler model can match the two-stage Hybrid / Classical models. All three use the same split and the same 550-image test set, 8 epochs, lr 1e-3, Adam, CrossEntropy, best-val checkpoint.

- **ResNet50:** frozen ResNet-50 backbone, new Linear head to 2 classes, train the head only. Same backbone as Part 2, but without the bottleneck and without a second stage.
- **MobileNetV2:** frozen MobileNetV2 backbone, classifier = Dropout(0.3) + Linear to 2 classes. A lighter backbone (~3M parameters vs ~25M for ResNet-50).
- **SimpleCNN:** a small CNN trained from scratch — Conv 3→32, 32→64, 64→128, each ReLU + MaxPool, Flatten, Linear 128×28×28→256, ReLU, Dropout, Linear 256→2. No pre-trained weights at all.

**Results — IBM watsonx.ai, seed 5:**

| Model | Best val | Test | Time |
|---|---:|---:|---:|
| ResNet50 | 0.9526 | 0.9382 | 5903s (~98 min) |
| MobileNetV2 | 0.9654 | 0.9455 | 4146s (~69 min) |
| SimpleCNN | 0.9162 | 0.8764 | 4763s (~79 min) |

For comparison, the single-seed numbers from the original Kaggle runs were: ResNet50 0.9418, MobileNetV2 0.9473, SimpleCNN 0.8945. The IBM numbers are close to those.

**How the baselines relate to Hybrid / Classical:**
- MobileNetV2 (0.9455) is the best baseline, and the closest to Hybrid (0.9497) and Classical (0.9524).
- ResNet50 (0.9382) is next.
- SimpleCNN (0.8764) is clearly weakest, as expected for a small model trained from scratch with no pre-trained features.
- All three baselines are below both two-stage models. That is the point of the comparison: the two-stage recipe (ResNet-50 features + bottleneck) beats a single-stage frozen backbone or a from-scratch CNN on this task.

Full results in `results/baselines-final-results.md` and `results/baselines_multiseed.json`.

Note: each IBM run overwrote `working/baselines_multiseed.json` after a kernel restart, so the combined seed-5 values in `results/` were put together from the notebook outputs.

## Notebooks

- `notebooks/quantumnet-ibm-watsonx-v7.ipynb` — Part 2: Hybrid vs Classical + ablation (the main experiment).
- `notebooks/quantumnet-baselines-ibm-v2-resnet50.ipynb` — Baselines: ResNet50, seed 5, test 0.9382.
- `notebooks/quantumnet-baselines-ibm-v2-mobilenetv2.ipynb` — Baselines: MobileNetV2, seed 5, test 0.9455.
- `notebooks/quantumnet-baselines-ibm-v3.ipynb` — Baselines: SimpleCNN, seed 5, test 0.8764.

## IBM watsonx.ai workflow — complete

The full step-by-step IBM workflow is in `docs/ibm-workflow.md` — setup, project creation, data download, running Part 2 and the baselines, getting results out, stopping the runtime, and troubleshooting (Bus error, kernel disconnect, monthly CUH limit, FileLink download).

Short version:

1. Create an IBM Cloud account, then create Cloud Object Storage (Standard plan, 5 GB/month free for 12 months) and a watsonx.ai Runtime (Lite plan, free).
2. In watsonx.ai, create a project named `QuantumNet` in the **Dallas** region, with that storage attached.
3. Join the APTOS 2019 competition on Kaggle, create a legacy API key, and download `kaggle.json`.
4. Upload a notebook: Assets → New asset → Work with models → Work with data and models in Python or R notebooks → Local file. Use Runtime 25.1 on Python 3.12 XS (2 vCPU, 8 GB RAM, 1 CUH/hour, CPU only).
5. In section 2 of the notebook, put your Kaggle username and key in the `KAGGLE_USERNAME` / `KAGGLE_KEY` cells. Do NOT commit your real `kaggle.json` — it is in `.gitignore`.
6. Run → Run All Cells, once only. Do not click Run again while it is running.
7. When it finishes, stop the runtime: Kernel → Shutdown, so it does not eat your free CUH (Lite = 20 CUH/month).

## How to run (Kaggle)

The same notebooks also run on Kaggle (GPU). There, add the APTOS 2019 dataset as an input, turn GPU on, and Run All. One ResNet50 seed takes about 30 minutes on Kaggle GPU, vs about 98 minutes on IBM CPU.

## Authors

Nayan Prakash, Divyanshu Singh Chauhan, Aditya Jarwal — CSE (Data Science & Analytics), IIIT Sonepat.

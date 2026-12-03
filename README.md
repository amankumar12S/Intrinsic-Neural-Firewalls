# Intrinsic Neural Firewalls for Cyber-Physical Systems

## Robust Anomaly Rejection via Deep Delta Residual Overwrites

[![Paper](https://img.shields.io/badge/Paper-WIN%206.0%202026-blue)](#citation)
[![Code](https://img.shields.io/badge/Code-PyTorch-orange)](#repository-contents)
[![Dataset](https://img.shields.io/badge/Dataset-HAI%2021.03-green)](#dataset)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)
[![Colab](https://img.shields.io/badge/Open%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1P7Hp9MMADaE1BK83y3qFjeKNcwTuuhhp?usp=sharing)

Official implementation of **Deep Delta Learning Firewall (DDL-FW)** for anomaly detection and intrinsic defense in **industrial cyber-physical systems (CPS)**. The method integrates anomaly rejection directly into residual-state updates using **Deep Delta Learning (DDL)**, avoiding a separate post-hoc detector.

> **Research Paper:** *Intrinsic Neural Firewalls for Cyber-Physical Systems: Robust Anomaly Rejection via Deep Delta Residual Overwrites*<br>
> **Authors:** R. Das, Latchan Chhetri, Aman Kumar, Palash Ghosal<br>
> **Venue:** Submitted to *International Conference on Web 6.0 and Industry 6.0 (WIN 6.0)*, 2026, Springer

---

## Overview

Industrial control systems (ICS) and cyber-physical systems continuously process multivariate sensor streams. False Data Injection Attacks (FDIA) can manipulate sensor measurements while remaining statistically plausible, allowing corrupted information to propagate through a learning system.

DDL-FW addresses this problem by embedding the detection mechanism inside the model's residual dynamics. Instead of relying on a conventional additive residual update,

`X_(l+1) = X_l + F_l(X_l)`

DDL-FW uses the Deep Delta Learning rewrite rule,

`X_(l+1) = X_l + beta_l k_l (v_l^T - k_l^T X_l)`

The residual mismatch is accumulated across layers to produce an intrinsic anomaly score:

`A = sum_(l=1)^L ||v_l^T - k_l^T X_l||_2`

The model is trained only on clean operational data. A threshold is calibrated from the clean validation distribution, making the approach attack-agnostic during training.

## Key Results

Evaluation is performed on the **HAI 21.03** industrial control system benchmark.

| Method | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| Isolation Forest | 0.2837 | 0.5233 | 0.3689 | 0.1402 |
| One-Class SVM | 0.3209 | 0.7429 | 0.4411 | 0.1787 |
| Statistical Z-score | 0.5298 | 0.4834 | 0.5018 | 0.0476 |
| **DDL-FW (Ours)** | **0.7101** | **0.7311** | **0.7206** | **0.0201** |

**DDL-FW achieves:**

- **F1-score:** 0.7206
- **Precision:** 0.7101
- **Recall:** 0.7311
- **False Positive Rate:** 2.01%
- **ROC-AUC:** 0.8142
- **Trainable parameters:** 1,302,951
- **Training regime:** clean-data-only / attack-agnostic
- **Architecture:** 6 DDL-FW blocks, hidden dimension 128, 4 value channels

## Architecture

The pipeline converts multivariate CPS telemetry into patches, embeds them into the model dimension, expands the residual memory to multiple value channels, and applies repeated **Compress → Process → Rewrite** blocks.

<p align="center">
  <img src="architecture.png" alt="DDL-FW architecture for intrinsic anomaly detection in cyber-physical systems" width="850">
</p>

### Core components

**Time-series patching**  
Continuous sensor streams are divided into overlapping patches with patch length \(P=10\) and stride \(S_t=5\).

**Expanded residual memory**  
The residual state uses \(d_v=4\) value channels, separating persistent memory from the standard compute representation.

**Compress → Process → Rewrite**  
Each DDL-FW block compresses the expanded state, processes the representation with multi-head self-attention and a SwiGLU feed-forward network, and then applies a Deep Delta rewrite.

**Intrinsic anomaly scoring**  
The layer-wise residual mismatch is available directly from the forward computation and is accumulated into the anomaly score \(\mathcal{A}\).

**Clean-data calibration**  
The detection threshold \(\tau\) is selected from the clean validation anomaly-score distribution.

## Results Visualization

The repository includes the training/validation curves, anomaly-score distribution, and temporal anomaly-score visualization used in the paper.

<p align="center">
  <img src="fig1.png" alt="DDL-FW training curves and anomaly detection results on HAI 21.03" width="1000">
</p>

## Dataset

### HAI 21.03

DDL-FW is evaluated on **HAI 21.03**, a hardware-in-the-loop industrial control system testbed representing coupled industrial processes.

The experiments use the five HAI 21.03 test files containing **50 labeled attacks**. The processed evaluation set used in the experiments contains approximately **402,000 timesteps** with approximately **2.2% attack presence**.

The dataset is publicly available through the HAI dataset project:

**HAI dataset:** https://github.com/icsdataset/hai

Please follow the dataset project's licensing and usage terms.

## Reproducibility

The main experiment is provided as a Jupyter/Google Colab notebook:

**Notebook:** `WIN_6_0_Final.ipynb`

### Run in Google Colab

The notebook can be opened directly in Google Colab:

**https://colab.research.google.com/drive/1P7Hp9MMADaE1BK83y3qFjeKNcwTuuhhp?usp=sharing**

The Colab notebook is intended as the easiest entry point for reproducing the training and evaluation workflow.

### Main experimental configuration

```text
Hidden dimension        d = 128
DDL-FW blocks           L = 6
Attention heads         Nh = 4
Value channels          dv = 4
Patch length            P = 10
Patch stride            St = 5
Dropout                 0.1

Optimizer               AdamW
Learning rate           1e-3
Weight decay            1e-4
Betas                   (0.9, 0.95)
Batch size              1024
Epochs                  40
Gate regularization     lambda = 0.01
Scheduler               cosine annealing
Hardware                NVIDIA T4 GPU
```

## Baselines

The experiments compare DDL-FW with three unsupervised anomaly-detection baselines:

- **Statistical Z-score**
- **Isolation Forest**
- **One-Class SVM**

All methods use the same processed patch representations for feature-level comparison.

## Repository Contents

```text
Intrinsic-Neural-Firewalls/
├── WIN_6_0_Final.ipynb      # Main training and evaluation notebook
├── README.md                # Project documentation
├── LICENSE                  # MIT license
├── architecture.png         # DDL-FW architecture diagram
└── fig1.png                 # Experimental results visualization
```

## Why DDL-FW?

DDL-FW is designed around three principles:

1. **Intrinsic defense** — anomaly information is generated inside the model's residual computation rather than by a separate detector.
2. **Attack-agnostic training** — training uses clean operational data without attack examples.
3. **Compact architecture** — the reported model contains approximately 1.3M trainable parameters.

The approach is intended for research on **industrial anomaly detection, ICS security, cyber-physical systems, False Data Injection Attacks, robust time-series modeling, Deep Delta Learning, and intrinsic neural defenses**.

## Citation

If you use this repository or DDL-FW in your research, please cite:

```bibtex
@inproceedings{das2026intrinsic,
  title={Intrinsic Neural Firewalls for Cyber-Physical Systems: Robust Anomaly Rejection via Deep Delta Residual Overwrites},
  author={Das, Ritusree and Chhetri, Latchan and Kumar, Aman and Ghosal, Palash},
  year={2026},
  note={International Conference of Web 6.0 and Industry 6.0}
}
```

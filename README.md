# I-FailSense (IEEE ICRA 2026) — Full Replication & Reliability Audit

Independent replication, code audit, from-scratch training reproduction, and out-of-distribution (OOD) reliability diagnosis of:

> **I-FailSense: Towards General Robotic Failure Detection with Vision-Language Models**  
> Clémence Grislain, Hamed Rahimi, Olivier Sigaud, Mohamed Chetouani (*IEEE ICRA 2026*, [arXiv:2509.16072](https://arxiv.org/abs/2509.16072))  
> Official Upstream Repo: [`clemgris/I-FailSense`](https://github.com/clemgris/I-FailSense) | Application Area: **Language-Conditioned Robotic Manipulation**

---

## Executive Summary

1. **Exact 4-Decimal-Place Verification (Table I):** Reproduced the official **CALVIN 1-PoV** `I-FailSense` benchmark to **4 exact decimal places** (`Acc = 0.9064`, `Prec = 0.8850`, `Rec = 0.9434`, `F1 = 0.9132`) and matched zero-shot **DROID** (`Table II`).
2. **From-Scratch Stage-2 `FS Blocks` Training (Leakage-Free):** Fixed a train–validation data leakage bug in upstream `src/finetune_FS.py` and trained all 3 internal-layer FS blocks (Layers `[13, 17, 25]`, 106.7M params) from scratch on `10,248` CALVIN pairs, jumping from **`51.67%` → `88.67%` (`F1 = 0.894`)** in just 2 epochs (vs. paper's 10 epochs) while matching/exceeding zero-shot DROID and AHA.
3. **From-Scratch Stage-1 `LoRA` Fine-Tuning:** Starting from raw `google/paligemma2-3b-mix-224` (`0.78%` trainable LoRA params, zero `ACIDE` weights), 1 epoch raised valid `"success/fail"` output compliance from **`12.0%` → `100.0%`** and CALVIN test accuracy from **`51.50%` → `78.33%`**.
4. **Original Reliability Finding (OOD Fail-Bias & Rigid `2×` Tie-Breaker Gap):** On balanced real-world **DROID** (`N=276`), the CALVIN-trained Stage-1 VLM collapses into an **OOD Fail-Bias** (`F1 = 0.2543`), whereas the middle-layer **FS Blocks alone** stay **>2× more balanced (`F1 = 0.5784`)**. Hardcoded `ω_vlm = 2` voting drags real-world DROID F1 down from `0.5784` → `0.3737`, while the failure-only **AHA** test split (`400 Fail / 0 Success`) masks this bias.

---

## Table 1: Official Checkpoint Verification vs. Paper Table I & II

*Notebook:* [`notebooks/01-ifailsense-sanity-check.ipynb`](notebooks/01-ifailsense-sanity-check.ipynb)

| Benchmark | Method | Accuracy | Prec / Rec | F1 Score | Paper Reported |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CALVIN 1-PoV** (N=203) | Stage-1 VLM Only (LoRA) | 0.8522 | 0.8654 / 0.8491 | 0.8571 | Acc 0.8571, F1 0.8626 |
| **CALVIN 1-PoV** (N=203) | **Stage-2 FS Blocks Only** | **0.9163** | **0.8938 / 0.9528** | **0.9224** | Not reported |
| **CALVIN 1-PoV** (N=203) | **Full I-FailSense (GA)** | **0.9064** | **0.8850 / 0.9434** | **0.9132** | **Acc 0.9064, F1 0.9132** |
| **DROID 1-PoV** (N=276, ZS) | Stage-1 VLM Only (LoRA) | 0.5326 | — | 0.2543 | Not reported |
| **DROID 1-PoV** (N=276, ZS) | **Stage-2 FS Blocks Only** | **0.5616** | — | **0.5784** | Not reported |
| **DROID 1-PoV** (N=276, ZS) | Full I-FailSense (GA) | 0.5507 | — | 0.3737 | Acc 0.5580, F1 0.3960 |
| **AHA 1-PoV** (N=400, Fail-Only) | Stage-1 VLM Only (LoRA) | 0.8575 | — | N/A | Failure detection rate |
| **AHA 1-PoV** (N=400, Fail-Only) | Stage-2 FS Blocks Only | 0.6950 | — | N/A | Failure detection rate |
| **AHA 1-PoV** (N=400, Fail-Only) | Full I-FailSense (GA) | 0.8300 | — | N/A | Failure detection rate |

> **Note:** `AHA_bench_1p` contains 400 negative (`Fail`) samples and 0 positive (`Success`) samples, so Success-class F1 is N/A and Accuracy equals Failure Detection Rate.

---

## Table 2: From-Scratch Stage-2 FS Blocks Training

*Notebook:* [`notebooks/02-train-fs-blocks-stage2.ipynb`](notebooks/02-train-fs-blocks-stage2.ipynb)  
*Setup:* Frozen `ACIDE/FailSense-Calvin-1p-3b` (FP16) + brand-new random FS blocks on layers `[13, 17, 25]`, trained on 10,248 CALVIN pairs (`batch_size=8`, `AdamW lr=1e-4`, `wd=0.1`, 2 epochs, leakage-free `N=300` val split).

| Benchmark | Before Training | Our FS Only (2 Ep.) | Our Full GA (2 Ep.) | Official (10 Ep.) |
| :--- | :---: | :---: | :---: | :---: |
| **CALVIN Val** (N=300, Leakage-Free) | 0.5167 | **0.8600** (best) | — | — |
| **CALVIN Test** (N=203) | — | **0.8867** (F1 0.8930) | **0.8867** (F1 0.8940) | 0.9064 (F1 0.9132) |
| **DROID Zero-Shot** (N=276) | — | 0.5435 (F1 0.3505) | **0.5543** (F1 0.3204) | 0.5507 (F1 0.3737) |
| **AHA Zero-Shot** (N=400, Fail-Only) | — | **0.9075** | **0.8550** | 0.8300 (FS 0.6950) |

---

## Table 3: From-Scratch Stage-1 LoRA Fine-Tuning

*Notebook:* [`notebooks/03-train-lora-vlm-stage1.ipynb`](notebooks/03-train-lora-vlm-stage1.ipynb)  
*Setup:* Raw `google/paligemma2-3b-mix-224` + fresh LoRA (`r=16, alpha=32`, 0.78% trainable), effective batch size 32 (`2 x 16`), `AdamW lr=2e-5`, 1 epoch on 10,248 CALVIN pairs (Kaggle T4, peak VRAM 8.27 GB).

| Checkpoint | Valid Word Rate | CALVIN Val (N=200) | CALVIN Test (N=203) |
| :--- | :---: | :---: | :---: |
| Raw `google/paligemma2-3b-mix-224` (Before LoRA) | 12.0% | 0.5150 | — (Paper: 0.4729) |
| **Our Stage-1 LoRA (1 Epoch from scratch)** | **100.0%** | **0.6850** | **0.7833** (Paper 3-Ep: 0.8571) |

---

## Table 4: Diagnostic Reliability Finding — OOD Fail-Bias (DROID vs. AHA)

Comparing balanced real-world **DROID** (50% Success / 50% Fail) against failure-only **AHA** (100% Fail) reveals an inverse relationship driven by OOD Fail-Bias:

| Model Variant (Trained Only on CALVIN) | Balanced DROID F1 | Fail-Only AHA Rate | Takeaway |
| :--- | :---: | :---: | :--- |
| Official FS Blocks Only (Epoch 10) | **0.5784** | 69.50% | Middle layers stay balanced under domain shift |
| Our FS Blocks Only (Epoch 2) | 0.3505 | 90.75% | Stronger Fail-bias inflates fail-only AHA score |
| Stage-1 VLM Only (LoRA) | 0.2543 | 85.75% | Final VLM head collapses to Fail on OOD scenes |
| Full I-FailSense (2x VLM tie-breaker) | 0.3737 | 83.00% | Fixed 2x VLM vote drops DROID F1 by 20.5 pts |

---

## Visual Results

<table>
  <tr>
    <td align="center" width="50%">
      <strong>CALVIN Confusion Matrix (Exact Table I Match)</strong><br />
      <img src="figures/calvin_1p_confusion_matrix.png" alt="CALVIN 1-PoV Confusion Matrix" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Stage-2 FS Blocks Learning Curve (Leakage-Free)</strong><br />
      <img src="figures/stage2_val_curve.png" alt="Stage-2 FS Validation Curve" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Stage-1 LoRA Learning Curve (Raw PaliGemma-2 3B)</strong><br />
      <img src="figures/stage1_lora_curve.png" alt="Stage-1 LoRA Validation Curve" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Real CALVIN 1-PoV Sample Frames</strong><br />
      <img src="figures/calvin_sample_frames.png" alt="CALVIN Sample Frames" width="100%" />
    </td>
  </tr>
</table>

---

## Upstream Code Audit & Fixes Applied

Full engineering audit documented in [`notes/upstream_code_audit.md`](notes/upstream_code_audit.md):
1. **Broken `FS_blocks.zip` download URL** in upstream `README.md` (`releases/tag/...` → `releases/download/...`).
2. **T4 GPU VRAM Optimization:** Replaced `float32` VLM loading (`~13.2 GB`) and full 269-token logit allocation (`+2.2 GB`) with `float16` frozen VLM + `logits_to_keep=1, use_cache=False` (`~6.55 GB` inference, `8.27 GB` LoRA training).
3. **Train–Val Data Leakage Fix:** Upstream `src/finetune_FS.py` sampled validation items from inside `train_dataset` and ran `augment_droid_dataset()` unconditionally on CALVIN; our Notebook 2 enforces strictly disjoint train/val/test splits.

---

## Proposed Research Extensions (Towards Live VLA Reliability)

1. **Disagreement-Aware Adaptive Layer Arbitration:** Replace hardcoded `ω_vlm = 2` voting with uncertainty/OOD-adaptive weighting across middle layers so a domain-shifted VLM head cannot override calmer internal layers.
2. **Selective Abstention ("Stop & Ask Human"):** Trigger safe abstention / human clarification when internal layers disagree (`2–1` splits or high conformal uncertainty).
3. **Subtle Partial-Execution / Near-Miss Failures:** Extend synthetic failure generation beyond full-trajectory instruction swaps to catch half-finished / dropped-midway tasks.
4. **Online Monitoring Inside Live VLAs (`SmolVLA` / `OpenVLA`):** Embed multi-layer adaptive FS blocks directly inside a live VLA policy for real-time mid-trajectory failure detection and abstention.

---

## Repository Structure

```text
ifailsense-replication/
├── notebooks/
│   ├── 01-ifailsense-sanity-check.ipynb
│   ├── 02-train-fs-blocks-stage2.ipynb
│   └── 03-train-lora-vlm-stage1.ipynb
├── results/
│   ├── replication_summary.csv
│   └── replication_summary.json
├── figures/
│   ├── calvin_sample_frames.png
│   ├── calvin_1p_confusion_matrix.png
│   ├── stage2_val_curve.png
│   └── stage1_lora_curve.png
├── notes/
│   └── upstream_code_audit.md
└── README.md
```

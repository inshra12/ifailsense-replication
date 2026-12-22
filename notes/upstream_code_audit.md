# Upstream Code Audit — `clemgris/I-FailSense` (IEEE ICRA 2026)

Date: 2026-12-21  
Cloned from: `https://github.com/clemgris/I-FailSense` into `upstream/` (gitignored).

---

## 1. Exact Architecture & Model Details Confirmed From Code

- **Base VLM:** `google/paligemma2-3b-mix-224` (`src/model.py` L173–177, `src/finetune_VLM.py` L16)
- **Stage 1 (`src/finetune_VLM.py`):**
  - LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) on `q_proj, o_proj, k_proj, v_proj, gate_proj, up_proj, down_proj`.
  - Freezes `vision_tower` and `multi_modal_projector`.
  - Prompt template: `<image> evaluate en <task>` → target suffix `"success<eos>"` or `"fail<eos>"`.
- **Stage 2 (`src/model.py`):**
  - Loads frozen Stage-1 LoRA VLM (`ACIDE/FailSense-Calvin-1p-3b`).
  - Attaches **3 forward hooks** (`num_classifiers=3`) from `total_layers // 2` to `total_layers - 1` of Gemma-2 (`feature_dim = 2304`).
  - Each FS Block = `HybridAttentionPooling(2304)` + `MLP_BLOCK(2304 -> 1024)` + `MLP_BLOCK(1024 -> 256)` + `LayerNorm -> ReLU -> Dropout -> Linear(256 -> 1)`.
- **Grounded Arbitration (`src/model.py` L368–420):**
  - Each of the 3 FS blocks casts 1 binary vote (`sigmoid > 0.5`).
  - VLM final decoded token casts a **weight-2 vote** (`"success"/"1"/"pass" -> 1`, `"fail"/"0"/"failure" -> 0`, else `None`).
  - If VLM vote valid: `total >= 3 / 5` → Success (`1`), else Fail (`0`).
  - If VLM vote invalid (`None`): `total >= 2 / 3` → Success (`1`), else Fail (`0`).
- **Public Hugging Face Datasets (`src/load_dataset.py`):**
  - CALVIN 1-PoV image: `ACIDE/AHA-Calvin-1p` (train split; test = 10% of `validation` split with `seed=42`)
  - CALVIN 2-PoV image: `ACIDE/AHA-Calvin-2p`
  - CALVIN video: `ACIDE/AHA-Calvin`
  - DROID 1-PoV image: `ACIDE/DROID_1p_1k` (train), `ACIDE/DROID_1p_bench` (test)
  - AHA 1-PoV image: `ACIDE/AHA_Dataset_2e_1p` (train), `ACIDE/AHA_bench_1p` (test)

---

## 2. Bugs & Gotchas Found in Official Repo (Important for Replication!)

1. **Broken `FS_blocks.zip` URL in README (`README.md` L31):**
   - README lists `releases/tag/models/FS_blocks.zip` (an HTML webpage). Direct download requires `releases/download/models/FS_blocks.zip`.
2. **High VRAM Usage in `src/model.py` (L179):**
   - Loads base PaliGemma-2 3B in `torch.float32` (~12 GB just for weights), which causes OOM on 15–16 GB T4 GPUs.
   - **Our fix in notebooks:** Load frozen VLM in `torch.float16` (~6 GB VRAM) and cast extracted hidden states to `.float()` for the FP32 FS blocks.
3. **Ignored `--result_folder` in `src/evaluate.py` (L77–83):**
   - `main()` parses `--result_folder` but forgets to pass it to `evaluate_model_on_dataset(...)`.
4. **Train–Val Leakage & Incorrect CALVIN Augmentation in `src/finetune_FS.py` (L61–67):**
   - Calls `augment_droid_dataset(train_dataset)` unconditionally even when `--dataset_name calvin` (CALVIN already has success/fail labels!).
   - Selects `val_dataset = shuffled.select(range(1000, 1010))` **from inside `train_dataset`** (data leakage into validation!). We fix this in our clean Stage-2 notebook using a strict held-out validation split.
5. **CLI & Collate Bugs in `src/finetune_VLM.py`:**
   - Default arg `ds=load_data(...)` executes at import/definition time.
   - `"<image>" * example["images"]` fails unless converted to `1` or `len(images)`.
   - Hardcodes `push_to_hub=True` and `load_best_model_at_end=True` without an eval set.
6. **Uncalibrated Confidence Scores (`src/model.py` L415):**
   - Grounded Arbitration outputs `total_score / max_score` (discrete steps `0/5, 1/5, ..., 5/5`) rather than calibrated failure probabilities—a great future reliability/calibration improvement angle!

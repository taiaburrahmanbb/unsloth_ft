# Actor Intelligence — Unsloth LoRA fine-tune & evaluation report

End-to-end log of fine-tuning **Llama-3.2-3B-Instruct (4-bit)** with Unsloth + TRL on the Blackbird AI "actor-intelligence" task, plus held-out evaluation against the OpenAI `FT-gpt-4.1-mini` baseline on the same 500-row test set.

Everything below is reproducible from the two notebooks in this workspace:

- **Training sheet:** `unsloth_actor_intelligence_finetune.ipynb`
- **Inference sheet:** `notebook/Inference_Unsloth_LoRA_Actor_Intel.ipynb`

---

## 1. Task

For each social-media author profile (Twitter / Reddit / news), the model must output a single JSON object with:

| Field | Allowed values |
| --- | --- |
| `bot` | `Bot`, `Not Bot`, `Insufficient Data` |
| `stated_location` | country name (e.g. `United States`) or `Unknown` |
| `true_location` | country name or `Undetermined` |
| `justification` | 1–3 sentence rationale (not scored) |

Input is a chat-style prompt embedding hour-of-day counts, language counts, public metrics, and a raw JSON tweet/post snapshot. Targets are pre-existing labels distilled from a larger production model.

---

## 2. Datasets

All files live under `data/actor_intelligence_TR/`.

| File | Rows | Used by | Role |
| --- | --- | --- | --- |
| `training_bot_classif_balanced_12000.csv` | 12,000 | training sheet | LoRA SFT data (class-balanced) |
| `validation_natural.csv` | 100 | training sheet | per-epoch validation loss only — never touches gradients |
| `validation_bot_classif_natural_500.csv` | **500** | inference sheet | **held-out test set used for headline accuracy** |

**Why two validation files?** The training sheet evaluates loss between epochs on a tiny 100-row set (`validation_natural.csv`) so the trainer never sees the final test set. The inference sheet scores the trained adapter on the larger 500-row set (`validation_bot_classif_natural_500.csv`), which is also what `notebook/Evaluate_FT_Models_Actor_Intel.ipynb` uses to score `FT-gpt-4.1-mini`, giving a like-for-like comparison.

### 2.1 Test-set class balance (500 rows)

| `bot` | Count | % |
| --- | --- | --- |
| Bot | 230 | 46.0% |
| Not Bot | 228 | 45.6% |
| Insufficient Data | 42 | 8.4% |

| `platform` | Count | % |
| --- | --- | --- |
| twitter | 475 | 95.0% |
| reddit | 15 | 3.0% |
| news | 9 | 1.8% |

`true_location` is dominated by `Undetermined` (63.0%), `United States` (10.8%), `United Kingdom` (4.2%), `India` (3.0%) — long-tailed across ~30 countries.

### 2.2 Leakage scan (prompt+completion md5 + author_id)

| Comparison | Shared rows | Shared authors |
| --- | --- | --- |
| train (12k) ∩ val100 | 5 / 100 | 0 |
| train (12k) ∩ val500 | **6 / 500** | 6 |
| val100 ∩ val500 | 0 | 0 |

- `val100` and `val500` are fully disjoint → no test-set leakage from the per-epoch eval set.
- 6 of the 500 test rows appear verbatim in training; this mildly inflates test accuracy (≤1.2% upper bound on any field). The same 6 rows would also be present when scoring `FT-gpt-4.1-mini`, so the cross-model comparison is unaffected.

---

## 3. Training

Notebook: `unsloth_actor_intelligence_finetune.ipynb`. Hardware: single **NVIDIA A10 (22 GiB)**, shared with other processes (~19 GiB usable).

### 3.1 Model + LoRA config

| Setting | Value |
| --- | --- |
| Base model | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` |
| Quantization | bitsandbytes 4-bit (NF4 via Unsloth) |
| Max sequence length | 2048 (covers ~p99 of inputs; rare outliers truncated) |
| LoRA rank `r` | 8 |
| LoRA `alpha` | 16 |
| LoRA dropout | 0 |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Bias | `none` |
| Gradient checkpointing | `"unsloth"` (memory-efficient variant) |
| Trainable params | 12,156,928 / 3,224,906,752 (**0.38 %**) |

### 3.2 SFT hyperparameters (TRL `SFTConfig`)

| Setting | Value |
| --- | --- |
| Epochs | 2 |
| Per-device train batch size | 1 |
| Gradient accumulation | 16 → effective batch = **16** |
| Optimizer | `adamw_8bit` |
| Learning rate | 2e-4 |
| Scheduler | cosine, warmup_ratio = 0.05 |
| Weight decay | 0.01 |
| Precision | bf16 (A10 supports it) |
| Packing | off |
| Eval strategy | `epoch` (on `validation_natural.csv`, 100 rows) |
| Save strategy | `epoch`, `save_total_limit=1` |
| Seed | 42 |
| Total optimizer steps | 1,500 |

### 3.3 Training run

| Epoch | Train loss | Eval loss |
| --- | --- | --- |
| 1 | 0.4263 | 0.156968 |
| 2 | 0.4176 | 0.149505 |

- Final reported `train_loss`: **0.4759** (running mean over all steps).
- Wall-clock: **3 h 40 m 49 s** (~1.81 samples/s, ~0.113 steps/s).
- Total FLOPs: 4.25e17.

Adapter + tokenizer saved to:

```
outputs/unsloth_actor_intelligence_lora/lora_adapter/
├── adapter_config.json
├── adapter_model.safetensors   (~48.7 MB)
├── chat_template.jinja
├── tokenizer.json / tokenizer_config.json / special_tokens_map.json
└── README.md                   (auto-generated TRL model card)
```

Latest checkpoint (`checkpoint-1500/`) is also retained in `outputs/unsloth_actor_intelligence_lora/`.

---

## 4. Inference / evaluation

Notebook: `notebook/Inference_Unsloth_LoRA_Actor_Intel.ipynb`.

### 4.1 Setup

| Setting | Value |
| --- | --- |
| Adapter | `outputs/unsloth_actor_intelligence_lora/lora_adapter` (loaded via `FastLanguageModel.from_pretrained`, `load_in_4bit=True`) |
| Test set | `data/actor_intelligence_TR/validation_bot_classif_natural_500.csv` (500 rows) |
| Decoding | greedy: `do_sample=False`, `temperature=0.0`, `max_new_tokens=256` |
| Chat template | tokenizer-default Llama-3 template, `add_generation_prompt=True` |

### 4.2 Pipeline (cells in order)

1. Imports + CUDA check.
2. Resolve paths (`REPO_ROOT` auto-detects whether launched from project root or `notebook/`).
3. Load test CSV, print quick label distributions.
4. Load LoRA-adapted model + tokenizer.
5. Define helpers: `extract_json`, `parse_prompt_messages`, `predict_completion` (greedy decode).
6. Single-row smoke test (gold vs prediction).
7. Full inference loop over all 500 rows → `completion_ft` column → write CSV.
8. Extract structured fields (`bot_FT`, `stated_location_FT`, `true_location_FT`) from the model JSON.
9. Compute exact-match accuracy per field.
10. Class-share text dump (gold vs predicted).
11. Bar charts + confusion matrices + sklearn classification reports → PNG.
12. Final CSV save (now includes `*_FT` columns; consumable by `notebook/Results_Analysis_FT_Models_Actor_Intel.ipynb`).

Re-running the inference cell is a no-op once `outputs/.../validation_bot_classif_natural_500_unsloth_lora.csv` exists — set `FORCE_REGEN = True` in the paths cell to re-decode.

### 4.3 Outputs

```
outputs/unsloth_actor_intelligence_lora/eval/
├── validation_bot_classif_natural_500_unsloth_lora.csv   # 500 rows + completion_ft + *_FT
└── eval_plots_unsloth_lora.png                           # 3×2 grid: class-share + confusion
```

---

## 5. Results

### 5.1 Headline accuracy (500-row test set)

```
Model Name: Unsloth-LoRA-Llama-3.2-3B-Instruct (r=8, α=16, 12k train, 2 epochs)
Bot:             81.60%   (408 / 500)
Stated location: 92.40%   (462 / 500)
True location:   77.80%   (389 / 500)
```

### 5.2 Side-by-side with the OpenAI fine-tune

Both models are scored on **the same 500 rows** with exact-match accuracy.

| Field | FT-gpt-4.1-mini | Unsloth-LoRA-Llama-3.2-3B | Δ (LoRA − OpenAI) |
| --- | --- | --- | --- |
| Bot | 81.40 % | **81.60 %** | **+0.20 pp** |
| Stated location | **95.20 %** | 92.40 % | −2.80 pp |
| True location | **79.20 %** | 77.80 % | −1.40 pp |

The local 3B LoRA **matches** the OpenAI mini fine-tune on bot detection and trails it by 1.4–2.8 pp on the location fields.

### 5.3 Per-class precision / recall / F1 (LoRA model)

#### `bot` — accuracy = 0.816

| Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Bot | 230 | 0.876 | 0.800 | 0.836 |
| Not Bot | 228 | 0.846 | 0.846 | 0.846 |
| Insufficient Data | 42 | 0.596 | 0.738 | 0.660 |
| **macro avg** | 500 | 0.580 | 0.596 | 0.586 |
| **weighted avg** | 500 | 0.839 | 0.816 | 0.826 |

Failure mode: minority class `Insufficient Data` is over-predicted (precision drops to 0.60). The two big classes are clean.

#### `stated_location` — accuracy = 0.924 *(0.936 on top-8 head + `<other>` bucket)*

| Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Unknown | 276 | 0.934 | 0.967 | 0.950 |
| United States | 68 | 1.000 | 0.941 | 0.970 |
| United Kingdom | 32 | 1.000 | 0.938 | 0.968 |
| India | 18 | 1.000 | 0.889 | 0.941 |
| Canada | 7 | 0.875 | 1.000 | 0.933 |
| France | 7 | 1.000 | 1.000 | 1.000 |
| Brazil | 8 | 0.833 | 0.625 | 0.714 |
| Nigeria | 6 | 1.000 | 0.833 | 0.909 |
| `<other>` (tail) | 78 | 0.859 | 0.859 | 0.859 |

Head classes are near-perfect; the long tail (`<other>`) is where the remaining errors concentrate.

#### `true_location` — accuracy = 0.778 *(0.784 on top-8 head + `<other>` bucket)*

| Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Undetermined | 315 | 0.822 | 0.867 | 0.844 |
| United States | 54 | 0.744 | 0.593 | 0.660 |
| United Kingdom | 21 | 0.810 | 0.810 | 0.810 |
| India | 15 | 0.923 | 0.800 | 0.857 |
| Brazil | 10 | 0.818 | 0.900 | 0.857 |
| France | 6 | 0.571 | 0.667 | 0.615 |
| Japan | 7 | 0.667 | 0.286 | 0.400 |
| Saudi Arabia | 7 | 0.500 | 0.429 | 0.462 |
| `<other>` (tail) | 65 | 0.625 | 0.615 | 0.620 |

Failure mode: model defaults to `Undetermined` too often, and is shaky on rare countries with few training examples (Japan, Saudi Arabia, France).

Charts: see `outputs/unsloth_actor_intelligence_lora/eval/eval_plots_unsloth_lora.png`.

---

## 6. Repository layout

```
unsloth_ft/
├── REPORT.md                                       ← this file
├── README.md                                       ← high-level setup notes
├── unsloth_actor_intelligence_finetune.ipynb       ← TRAINING SHEET
├── generate_val_predictions.py                     ← CLI: regenerate 100-row val preds
│
├── data/actor_intelligence_TR/
│   ├── training_bot_classif_balanced_12000.csv     (train; 12k rows)
│   ├── validation_natural.csv                      (100 rows, training-time eval)
│   ├── validation_bot_classif_natural_500.csv      (500 rows, held-out test)
│   ├── training_natural.csv                        (unused here)
│   └── val_predictions.csv                         (cached 100-row preds)
│
├── notebook/
│   ├── Inference_Unsloth_LoRA_Actor_Intel.ipynb    ← INFERENCE SHEET (new)
│   ├── Evaluate_FT_Models_Actor_Intel.ipynb        ← OpenAI FT scoring on the same 500 rows
│   └── Results_Analysis_FT_Models_Actor_Intel.ipynb← consumes *_FT columns for slice analysis
│
└── outputs/unsloth_actor_intelligence_lora/
    ├── lora_adapter/                               (saved adapter + tokenizer)
    ├── checkpoint-1500/                            (latest TRL checkpoint, 1 retained)
    ├── eval_plots.png                              (100-row eval, training-time)
    └── eval/                                       (held-out 500-row results, this run)
        ├── validation_bot_classif_natural_500_unsloth_lora.csv
        └── eval_plots_unsloth_lora.png
```

---

## 7. How to reproduce

### 7.1 Environment

Python **3.12** in the Unsloth Studio venv (`~/.unsloth/studio/unsloth_studio/bin/python`) or a `conda create -n unsloth python=3.12` env. Python **3.13+ is not supported** by the Unsloth + xformers wheel set on this stack.

Packages: `unsloth[cu124]`, `trl`, `transformers==4.56.2`, `datasets`, `accelerate`, `bitsandbytes`, `pandas`, `scikit-learn`, `matplotlib`, `ipykernel`.

### 7.2 Re-train (only if you want to redo it)

```bash
conda activate unsloth
jupyter lab unsloth_actor_intelligence_finetune.ipynb
# Run all cells. Training takes ~3h40m on an A10.
```

### 7.3 Re-score the 500-row test set

```bash
jupyter lab notebook/Inference_Unsloth_LoRA_Actor_Intel.ipynb
# Run all cells. Inference takes a few minutes on an A10 (greedy decode, 500 rows).
# Delete or rename the existing eval CSV (or set FORCE_REGEN=True in the paths cell)
# to force a fresh decode.
```

### 7.4 Re-score the 100-row training-time eval set (optional)

```bash
python generate_val_predictions.py            # default paths
python generate_val_predictions.py --limit 20 # quick smoke
python generate_val_predictions.py --force    # overwrite
```

---

## 8. Notes & caveats

- **Greedy decoding** is used for evaluation to remove sampling noise. Switching to temperature-0.7/min-p sampling would change reported numbers slightly.
- **Field scoring is exact-match string equality** after JSON extraction (e.g. `"United States"` vs `"USA"` would be a miss). The OpenAI evaluation uses the same rule, so the comparison is fair, but absolute numbers are conservative vs a normalized-country comparison.
- **`spoofing_likelihood` is not scored** here because the 500-row gold set has it mostly missing (the prompts no longer request it; the training data still emits it but downstream metrics use only `bot` / `stated_location` / `true_location`).
- **Training-set leakage of 6 / 500 rows** is acknowledged in §2.2; it caps any inflation at ≤1.2 pp per field and affects both compared models identically.
- The training notebook reports an in-loop eval accuracy of **0.670** on the 100-row file (only `bot` scored, with 5 JSON parse failures out of 100). That number is **not** the headline — it's a quick sanity check during fine-tuning. The 500-row scores in §5.1 are the canonical results.

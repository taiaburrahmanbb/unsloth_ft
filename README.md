# Unsloth — Actor Intelligence fine-tune

Self-contained workspace under **`/home/taiabur/mlflow/unsloth/`** (repo-relative: `unsloth/`).

## Layout

| Path | Purpose |
|------|---------|
| `unsloth_actor_intelligence_finetune.ipynb` | LoRA SFT with Unsloth + TRL; eval plots |
| `data/actor_intelligence_TR/training_natural.csv` | Train split |
| `data/actor_intelligence_TR/validation_natural.csv` | Validation split |
| `data/actor_intelligence_TR/val_predictions.csv` | Greedy LoRA predictions (generated; used by eval cell) |
| `outputs/unsloth_actor_intelligence_lora/` | Trainer checkpoints + `lora_adapter/` |
| `generate_val_predictions.py` | CLI to regenerate `val_predictions.csv` without the notebook |

## Paths in code

- **`UNSLOTH_ROOT`**: `Path.cwd()` when Jupyter is opened from this folder; otherwise falls back to `/home/taiabur/mlflow/unsloth`.
- All CSVs and artifacts resolve under `UNSLOTH_ROOT` — not under `notebook/`.

## Commands

```bash
# From repo root, conda env with torch + unsloth installed
conda activate unsloth
python unsloth/generate_val_predictions.py              # writes val_predictions.csv
python unsloth/generate_val_predictions.py --limit 20   # smoke test
python unsloth/generate_val_predictions.py --force      # overwrite existing CSV
```

Then open `unsloth/unsloth_actor_intelligence_finetune.ipynb` and run the evaluation cell.

## Note

If you still have data only under `notebook/data/actor_intelligence_TR/`, copy or symlink it here:

```bash
mkdir -p /home/taiabur/mlflow/unsloth/data/actor_intelligence_TR
cp /home/taiabur/mlflow/notebook/data/actor_intelligence_TR/*.csv \
   /home/taiabur/mlflow/unsloth/data/actor_intelligence_TR/
```

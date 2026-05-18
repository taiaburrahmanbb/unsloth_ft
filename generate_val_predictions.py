"""Generate LoRA predictions on the validation set and save them to CSV.

Schema matches what the evaluation cell in
`unsloth_actor_intelligence_finetune.ipynb` expects, so running this script
unblocks the eval cell without re-running the entire notebook.

Examples
--------
    # default: writes unsloth/data/actor_intelligence_TR/val_predictions.csv
    python unsloth/generate_val_predictions.py

    # quick spot-check on 20 rows
    python unsloth/generate_val_predictions.py --limit 20

    # custom paths (from repo root)
    python unsloth/generate_val_predictions.py \
        --adapter unsloth/outputs/unsloth_actor_intelligence_lora/lora_adapter \
        --val unsloth/data/actor_intelligence_TR/validation_natural.csv \
        --out unsloth/data/actor_intelligence_TR/val_predictions.csv

Run inside the `unsloth` conda env (torch + xformers + unsloth installed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Reduce fragmentation; matches the notebook's allocator config.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


REPO_ROOT = Path(__file__).resolve().parent  # = mlflow/unsloth/
DEFAULT_ADAPTER = REPO_ROOT / "outputs" / "unsloth_actor_intelligence_lora" / "lora_adapter"
DEFAULT_VAL = REPO_ROOT / "data" / "actor_intelligence_TR" / "validation_natural.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "actor_intelligence_TR" / "val_predictions.csv"

PRED_FIELDS = ["bot", "spoofing_likelihood", "stated_location", "true_location"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER, help="Path to the saved LoRA adapter dir.")
    p.add_argument("--val", type=Path, default=DEFAULT_VAL, help="Validation CSV (with `prompt` + `completion` columns).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output predictions CSV.")
    p.add_argument("--max-seq-length", type=int, default=2048, help="Tokenizer / model max sequence length.")
    p.add_argument("--max-new-tokens", type=int, default=256, help="Generation budget per example.")
    p.add_argument("--limit", type=int, default=None, help="Only run on the first N validation rows.")
    p.add_argument("--force", action="store_true", help="Overwrite the output CSV if it already exists.")
    p.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True,
                   help="Load base in 4-bit (default). Use --no-load-in-4bit for fp16.")
    return p.parse_args()


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the first balanced JSON object found in `text`, else None."""
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    while end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            end = text.rfind("}", start, end)
    m = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def parse_prompt_messages(raw: str | float | None) -> list[dict] | None:
    """The CSV column `prompt` holds a JSON list of chat messages."""
    if raw is None:
        return None
    if isinstance(raw, float):  # NaN
        return None
    if not isinstance(raw, str):
        return None
    try:
        msgs = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(msgs, list) or not msgs:
        return None
    return msgs


def main() -> int:
    args = parse_args()

    if args.out.is_file() and not args.force:
        print(f"[skip] {args.out} already exists. Use --force to overwrite.", file=sys.stderr)
        return 0

    if not args.adapter.is_dir():
        print(f"[error] Adapter dir not found: {args.adapter}", file=sys.stderr)
        return 2
    if not args.val.is_file():
        print(f"[error] Validation CSV not found: {args.val}", file=sys.stderr)
        return 2

    # Imports are heavy — do them after argparse so --help is fast.
    import pandas as pd
    import torch
    from unsloth import FastLanguageModel  # noqa: E402

    print(f"[load] adapter = {args.adapter}")
    print(f"[load] 4bit    = {args.load_in_4bit}")
    print(f"[load] cuda    = {torch.cuda.is_available()} "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter),
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )
    FastLanguageModel.for_inference(model)
    device = model.device

    df_val = pd.read_csv(args.val, low_memory=False)
    if args.limit is not None:
        df_val = df_val.head(args.limit).copy()
    print(f"[data] {len(df_val)} rows from {args.val}")

    records: list[dict[str, Any]] = []
    parse_failures = 0
    t0 = time.time()

    for i, row in df_val.reset_index(drop=True).iterrows():
        msgs = parse_prompt_messages(row.get("prompt"))
        if msgs is None:
            records.append({
                "idx": i, "parse_ok": False, "raw_output": "",
                **{f"gold_{k}": "" for k in PRED_FIELDS},
                **{f"pred_{k}": "" for k in PRED_FIELDS},
            })
            parse_failures += 1
            continue

        gold = extract_json(row.get("completion") or "") or {}

        prompt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                do_sample=False,
                temperature=0.0,
            )
        new_tokens = out[0, enc["input_ids"].shape[-1] :]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
        pred = extract_json(raw) or {}
        parse_ok = bool(pred)
        if not parse_ok:
            parse_failures += 1

        rec: dict[str, Any] = {"idx": i, "parse_ok": parse_ok, "raw_output": raw}
        for fld in PRED_FIELDS:
            rec[f"gold_{fld}"] = gold.get(fld, "")
            rec[f"pred_{fld}"] = pred.get(fld, "")
        records.append(rec)

        if (i + 1) % 10 == 0 or (i + 1) == len(df_val):
            print(f"  {i + 1}/{len(df_val)}  ({time.time() - t0:.0f}s)")

    df_out = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)

    elapsed = time.time() - t0
    print(f"\n[done] {len(df_out)} predictions in {elapsed:.0f}s "
          f"(JSON parse failures: {parse_failures})")
    print(f"[save] {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate the supplementary plots embedded in REPORT.md.

Run with the `unsloth` conda env (any env with matplotlib + pandas + sklearn works):
    /home/taiabur/miniconda3/envs/unsloth/bin/python \
        outputs/unsloth_actor_intelligence_lora/eval/_make_report_plots.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache-report")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = Path(__file__).resolve().parent
RES_CSV = EVAL_DIR / "validation_bot_classif_natural_500_unsloth_lora.csv"
assert RES_CSV.is_file(), f"Missing {RES_CSV}"


def extract_json(text: str) -> dict[str, Any] | None:
    if not isinstance(text, str) or not text:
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


df = pd.read_csv(RES_CSV, low_memory=False)
fields = ["bot", "stated_location", "true_location"]

if not all(f"{f}_FT" in df.columns for f in fields):
    parsed = df["completion_ft"].apply(extract_json)
    for f in fields:
        df[f"{f}_FT"] = parsed.apply(lambda d: (d or {}).get(f))


# ---------------------------------------------------------------------------
# Plot 1 — Headline accuracy: LoRA vs FT-gpt-4.1-mini
# ---------------------------------------------------------------------------
labels = ["Bot", "Stated location", "True location"]
gpt_mini = [81.40, 95.20, 79.20]
lora = [81.60, 92.40, 77.80]

fig, ax = plt.subplots(figsize=(9, 5.2))
x = np.arange(len(labels))
w = 0.36
b1 = ax.bar(x - w / 2, gpt_mini, w, label="FT-gpt-4.1-mini", color="#4c72b0")
b2 = ax.bar(x + w / 2, lora, w, label="Unsloth-LoRA-Llama-3.2-3B", color="#dd8452")
ax.set_ylim(0, 105)
ax.set_ylabel("Exact-match accuracy (%)")
ax.set_title("Held-out test accuracy on 500-row validation set")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend(loc="lower right")
ax.grid(axis="y", linestyle="--", alpha=0.4)
for bars in (b1, b2):
    for r in bars:
        h = r.get_height()
        ax.text(r.get_x() + r.get_width() / 2, h + 1.0, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=9)
plt.tight_layout()
out1 = EVAL_DIR / "accuracy_comparison.png"
plt.savefig(out1, dpi=140, bbox_inches="tight")
plt.close()
print("saved", out1)


# ---------------------------------------------------------------------------
# Plot 2 — Training curves (loss per epoch, from training notebook)
# ---------------------------------------------------------------------------
epochs = [1, 2]
train_loss = [0.4263, 0.4176]
eval_loss = [0.156968, 0.149505]

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(epochs, train_loss, marker="o", linewidth=2, color="#4c72b0", label="train loss")
ax.plot(epochs, eval_loss, marker="s", linewidth=2, color="#dd8452", label="eval loss (val_100)")
for e, t, v in zip(epochs, train_loss, eval_loss):
    ax.text(e, t + 0.015, f"{t:.4f}", ha="center", fontsize=9, color="#4c72b0")
    ax.text(e, v + 0.015, f"{v:.4f}", ha="center", fontsize=9, color="#dd8452")
ax.set_xticks(epochs)
ax.set_xlabel("Epoch")
ax.set_ylabel("Cross-entropy loss")
ax.set_title("Training & validation loss — Unsloth LoRA SFT (2 epochs, 1,500 steps)")
ax.set_ylim(0, 0.55)
ax.legend()
ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
out2 = EVAL_DIR / "training_curves.png"
plt.savefig(out2, dpi=140, bbox_inches="tight")
plt.close()
print("saved", out2)


# ---------------------------------------------------------------------------
# Plot 3 — Per-class F1 bar charts for each field
# ---------------------------------------------------------------------------
TOP_K = {"bot": None, "stated_location": 8, "true_location": 8}

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
for ax, field in zip(axes, fields):
    y_true = df[field].astype(str).fillna("<missing>").tolist()
    y_pred = df[f"{field}_FT"].astype(str).fillna("<missing>").tolist()
    top_k = TOP_K.get(field)
    if top_k is not None:
        keep = set(pd.Series(y_true).value_counts().head(top_k).index)
        y_true = [v if v in keep else "<other>" for v in y_true]
        y_pred = [v if v in keep else "<other>" for v in y_pred]
    labels = sorted(set(y_true) | set(y_pred))
    rep = classification_report(
        y_true, y_pred, labels=labels, zero_division=0, output_dict=True
    )
    f1s = [rep[lab]["f1-score"] for lab in labels]
    supports = [int(rep[lab]["support"]) for lab in labels]
    colors = ["#4c72b0" if s >= 20 else "#9bb8d9" for s in supports]
    bars = ax.bar(range(len(labels)), f1s, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title(f"{field} — per-class F1")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for r, f1, s in zip(bars, f1s, supports):
        ax.text(r.get_x() + r.get_width() / 2, f1 + 0.02, f"{f1:.2f}\n(n={s})",
                ha="center", va="bottom", fontsize=8)
plt.tight_layout()
out3 = EVAL_DIR / "per_class_f1.png"
plt.savefig(out3, dpi=140, bbox_inches="tight")
plt.close()
print("saved", out3)


# ---------------------------------------------------------------------------
# Plot 4 — Test set label balance (overview)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
for ax, field, top_n in zip(axes, fields, [3, 8, 8]):
    counts = df[field].astype(str).fillna("<missing>").value_counts().head(top_n)
    pcts = 100 * counts / len(df)
    colors = ["#4c72b0"] * len(counts)
    bars = ax.bar(range(len(counts)), pcts.values, color=colors)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index.tolist(), rotation=30, ha="right")
    ax.set_ylabel("% of 500")
    ax.set_title(f"Gold {field} (top {top_n})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for r, p, c in zip(bars, pcts.values, counts.values):
        ax.text(r.get_x() + r.get_width() / 2, p + 0.7, f"{p:.1f}%\n(n={c})",
                ha="center", va="bottom", fontsize=8)
plt.tight_layout()
out4 = EVAL_DIR / "test_label_balance.png"
plt.savefig(out4, dpi=140, bbox_inches="tight")
plt.close()
print("saved", out4)


# ---------------------------------------------------------------------------
# Plot 5 — Confusion matrix for `bot` (clean, single-field highlight)
# ---------------------------------------------------------------------------
labels = ["Bot", "Not Bot", "Insufficient Data"]
y_true = df["bot"].astype(str).fillna("<missing>").tolist()
y_pred = df["bot_FT"].astype(str).fillna("<missing>").tolist()
cm = confusion_matrix(y_true, y_pred, labels=labels)
acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true)

fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_yticklabels(labels)
ax.set_xlabel("Predicted")
ax.set_ylabel("Gold")
ax.set_title(f"bot — confusion matrix (acc = {acc:.3f})")
cmax = cm.max() if cm.size else 1
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center", va="center",
            color="white" if cm[i, j] > cmax / 2 else "black",
            fontsize=11,
        )
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
out5 = EVAL_DIR / "bot_confusion_matrix.png"
plt.savefig(out5, dpi=140, bbox_inches="tight")
plt.close()
print("saved", out5)

print("\nAll plots written to", EVAL_DIR)

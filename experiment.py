"""
Activation Patching — Indirect Object Identification (IOI) Task
===============================================================
Implements *activation patching* (causal tracing) on GPT-2 Small.

Technique (Wang et al. 2022):
  1. Run model on a clean prompt  → cache all activations.
  2. Run model on a corrupted prompt (names swapped) → different prediction.
  3. For each (layer, position): replace the corrupted activation with the
     clean value and measure how much of the correct prediction is recovered.
  High recovery → that (layer, position) contains the information the model
  needs to answer correctly.

Task — Indirect Object Identification (IOI):
  Clean:     "When Mary and John went to the store, John gave a drink to"
             → model should predict " Mary" (indirect object)
  Corrupted: "When John and Mary went to the store, Mary gave a drink to"
             → model predicts " John" (names swapped, so answer changes)

Metric — Logit Difference:
  LD = logit(IO_name) - logit(S_name) at the final token position.
  Clean LD > 0, Corrupted LD < 0.
  Recovery = (patched_LD - corrupted_LD) / (clean_LD - corrupted_LD).
  1.0 = full recovery, 0.0 = no effect.

Experiments:
  1. Residual stream patching: 12 layers × 15 positions → heatmap.
  2. Attention head patching:  12 layers × 12 heads   → heatmap.
  3. Top causal heads: bar chart of highest-recovery heads.

Hardware: Apple M4 CPU. ~2–3 minutes total.
"""

import os, time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer

DEVICE    = "cpu"
SEED      = 42
torch.manual_seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── IOI Dataset ───────────────────────────────────────────────────────────────
# Template: "When {IO} and {S} went to the store, {S} gave a drink to"
# Clean: IO is first name → model should predict IO at the end.
# Corrupted: same template with IO and S swapped → answer changes.
# All names verified as single GPT-2 BPE tokens (see tokenization check below).
NAME_PAIRS = [
    ("Mary", "John"),   # clean: predict " Mary" | corrupted: predict " John"
    ("Tom",  "Bob"),    # clean: predict " Tom"  | corrupted: predict " Bob"
    ("Ann",  "Jack"),   # clean: predict " Ann"  | corrupted: predict " Jack"
]

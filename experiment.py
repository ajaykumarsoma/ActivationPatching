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
TEMPLATE = "When {0} and {1} went to the store, {1} gave a drink to"

# ── Load model ────────────────────────────────────────────────────────────────
print("=" * 60)
print("Activation Patching — IOI Task (Wang et al. 2022)")
print("=" * 60)
print(f"Device: {DEVICE}  |  Model: GPT-2 Small (124M)")
print("Loading model...")
model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
model.eval()
N_LAYERS = model.cfg.n_layers   # 12
N_HEADS  = model.cfg.n_heads    # 12
D_MODEL  = model.cfg.d_model    # 768

# ── Build prompts ─────────────────────────────────────────────────────────────
clean_prompts     = [TEMPLATE.format(io, s)  for io, s in NAME_PAIRS]
corrupted_prompts = [TEMPLATE.format(s, io)  for io, s in NAME_PAIRS]
clean_tokens     = model.to_tokens(clean_prompts)      # (n_prompts, seq_len)
corrupted_tokens = model.to_tokens(corrupted_prompts)
assert clean_tokens.shape == corrupted_tokens.shape, \
    f"Token shape mismatch: {clean_tokens.shape} vs {corrupted_tokens.shape}"
N_PROMPTS, SEQ_LEN = clean_tokens.shape

# ── Tokenisation check ────────────────────────────────────────────────────────
# Each name must be a single token; otherwise position-based patching is off.
for io_name, s_name in NAME_PAIRS:
    for name in (io_name, s_name):
        n = model.to_tokens(" " + name, prepend_bos=False).shape[1]
        if n != 1:
            raise ValueError(f"'{name}' tokenises to {n} tokens — use a different name.")
print(f"  {N_PROMPTS} prompt pairs | {SEQ_LEN} tokens each | all names = 1 token ✓")

# ── Key token positions (same for all prompts; derived from first pair) ───────
tok_list = clean_tokens[0].tolist()
io_tok = model.to_tokens(" " + NAME_PAIRS[0][0], prepend_bos=False)[0, 0].item()
s_tok  = model.to_tokens(" " + NAME_PAIRS[0][1], prepend_bos=False)[0, 0].item()
io_pos  = tok_list.index(io_tok)
s_pos   = tok_list.index(s_tok)
s2_pos  = len(tok_list) - 1 - tok_list[::-1].index(s_tok)  # last occurrence
end_pos = SEQ_LEN - 1
tok_labels = [model.tokenizer.decode([t]) for t in tok_list]
print(f"  Positions — IO={io_pos}('{tok_labels[io_pos].strip()}')  "
      f"S={s_pos}  S2={s2_pos}  END={end_pos}")

# ── Logit difference metric ───────────────────────────────────────────────────
def logit_diff(logits: torch.Tensor) -> float:
    """Average logit(IO_name) - logit(S_name) at the final token, over all prompts."""
    diffs = []
    for i, (io, s) in enumerate(NAME_PAIRS):
        io_id = model.to_tokens(" " + io,  prepend_bos=False)[0, 0].item()
        s_id  = model.to_tokens(" " + s,   prepend_bos=False)[0, 0].item()
        diffs.append((logits[i, -1, io_id] - logits[i, -1, s_id]).item())
    return float(np.mean(diffs))

# ── Baseline ──────────────────────────────────────────────────────────────────
print("\nComputing baseline...")
with torch.no_grad():
    clean_logits,     clean_cache     = model.run_with_cache(clean_tokens)
    corrupted_logits, corrupted_cache = model.run_with_cache(corrupted_tokens)
ld_clean     = logit_diff(clean_logits)
ld_corrupted = logit_diff(corrupted_logits)
ld_range     = ld_clean - ld_corrupted
print(f"  Clean LD:     {ld_clean:+.3f}  (positive → model prefers IO name)")
print(f"  Corrupted LD: {ld_corrupted:+.3f}  (negative → model prefers swapped name)")
print(f"  LD range:     {ld_range:.3f}  (denominator for recovery metric)")

def recovery(ld_patched: float) -> float:
    """Fraction of logit-diff range recovered. 0 = no effect, 1 = full recovery."""
    return (ld_patched - ld_corrupted) / (ld_range + 1e-8)

# ── Experiment 1: Residual stream patching ────────────────────────────────────
# For each (layer, position): inject the *clean* residual stream value at that
# single (layer, pos) into the otherwise *corrupted* forward pass.
# High recovery → the information at that (layer, pos) is causally necessary.
print(f"\n[1/2] Residual stream patching ({N_LAYERS} layers × {SEQ_LEN} positions)...")
t0 = time.time()
resid_grid = np.zeros((N_LAYERS, SEQ_LEN))

for layer in range(N_LAYERS):
    hook_name   = f"blocks.{layer}.hook_resid_pre"
    clean_resid = clean_cache[hook_name]         # (N_PROMPTS, SEQ_LEN, D_MODEL)

    for pos in range(SEQ_LEN):
        # Default-arg binding captures clean_resid and pos at loop time (not by ref).
        def patch_resid(value, hook, cr=clean_resid, p=pos):
            value[:, p, :] = cr[:, p, :]
            return value

        with torch.no_grad():
            patched = model.run_with_hooks(
                corrupted_tokens, fwd_hooks=[(hook_name, patch_resid)]
            )
        resid_grid[layer, pos] = recovery(logit_diff(patched))

print(f"  Done in {time.time() - t0:.1f}s")

# ── Experiment 2: Attention head patching ─────────────────────────────────────
# For each (layer, head): inject the *clean* per-head attention output z
# (at ALL positions) into the corrupted run.
# This tests whether the attention pattern computed by this head is causal.
print(f"\n[2/2] Attention head patching ({N_LAYERS} layers × {N_HEADS} heads)...")
t1 = time.time()
head_grid = np.zeros((N_LAYERS, N_HEADS))

for layer in range(N_LAYERS):
    hook_name = f"blocks.{layer}.attn.hook_z"
    clean_z   = clean_cache[hook_name]   # (N_PROMPTS, SEQ_LEN, N_HEADS, d_head)

    for head in range(N_HEADS):
        def patch_head(value, hook, cz=clean_z, h=head):
            value[:, :, h, :] = cz[:, :, h, :]   # patch all positions, this head
            return value

        with torch.no_grad():
            patched = model.run_with_hooks(
                corrupted_tokens, fwd_hooks=[(hook_name, patch_head)]
            )
        head_grid[layer, head] = recovery(logit_diff(patched))

print(f"  Done in {time.time() - t1:.1f}s")

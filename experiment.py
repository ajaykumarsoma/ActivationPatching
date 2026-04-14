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

# ── Plot 1: Residual stream patching heatmap ──────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(resid_grid, aspect="auto", cmap="RdBu",
               vmin=-0.3, vmax=1.0, origin="upper")
plt.colorbar(im, ax=ax,
             label="Logit-diff recovery  (0 = no effect,  1 = full recovery)")

# Mark key positions with colored x-tick labels
x_labels = list(tok_labels)   # copy
key_positions = {io_pos: "red", s_pos: "steelblue", s2_pos: "steelblue", end_pos: "gray"}
ax.set_xticks(range(SEQ_LEN))
xticklabels = ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
for tick, pos in zip(xticklabels, range(SEQ_LEN)):
    if pos in key_positions:
        tick.set_color(key_positions[pos])
        tick.set_fontweight("bold")

# Add a dashed vertical line for each key position
for pos, color in key_positions.items():
    ax.axvline(pos, color=color, linewidth=1.2, linestyle="--", alpha=0.55)

ax.set_yticks(range(N_LAYERS))
ax.set_yticklabels([f"L{i}" for i in range(N_LAYERS)])
ax.set_xlabel("Token position  (red = IO name, blue = S / S2 name, gray = END)", fontsize=11)
ax.set_ylabel("Layer  (resid_pre patched here)", fontsize=11)
ax.set_title(
    f"Residual Stream Patching — IOI Task  (GPT-2 Small, {N_PROMPTS} prompt pairs)\n"
    "Each cell: recovery of correct IO prediction when clean activation is injected at (layer, position)\n"
    f"Clean LD = {ld_clean:+.2f}  |  Corrupted LD = {ld_corrupted:+.2f}",
    fontsize=11,
)
plt.tight_layout()
p1 = os.path.join(PLOTS_DIR, "resid_stream_patching.png")
fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"\nSaved → {p1}")

# ── Plot 2: Attention head patching heatmap ───────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(head_grid, aspect="auto", cmap="RdBu",
               vmin=-0.3, vmax=1.0, origin="upper")
plt.colorbar(im, ax=ax, label="Logit-diff recovery  (0 = none,  1 = full)")

# Annotate cells with recovery values (only non-trivial ones)
for layer in range(N_LAYERS):
    for head in range(N_HEADS):
        v = head_grid[layer, head]
        if abs(v) > 0.07:
            color = "white" if abs(v) > 0.35 else "black"
            ax.text(head, layer, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

ax.set_xticks(range(N_HEADS))
ax.set_xticklabels([f"H{h}" for h in range(N_HEADS)])
ax.set_yticks(range(N_LAYERS))
ax.set_yticklabels([f"L{l}" for l in range(N_LAYERS)])
ax.set_xlabel("Attention head", fontsize=12)
ax.set_ylabel("Layer", fontsize=12)
ax.set_title(
    f"Attention Head Patching — IOI Task  (GPT-2 Small, {N_PROMPTS} prompt pairs)\n"
    "Each cell: recovery of IO prediction when clean attn output is injected for this head\n"
    "(all positions patched;  blue = causally important,  red = suppressive)",
    fontsize=11,
)
plt.tight_layout()
p2 = os.path.join(PLOTS_DIR, "attn_head_patching.png")
fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved → {p2}")

# ── Plot 3: Top causal heads bar chart ───────────────────────────────────────
head_scores = sorted(
    [(head_grid[l, h], l, h) for l in range(N_LAYERS) for h in range(N_HEADS)],
    reverse=True,
)
top_n = 8
top_scores = head_scores[:top_n]
labels = [f"L{l}H{h}" for _, l, h in top_scores]
values = [v          for v, _, _ in top_scores]
colors = ["#2563eb" if v > 0 else "#dc2626" for v in values]

fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.5)
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(1, color="green", linewidth=1.0, linestyle="--",
           label="Full recovery (1.0)", alpha=0.7)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
            f"{val:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_ylim(-0.1, max(values) + 0.15)
ax.set_ylabel("Logit-diff recovery", fontsize=11)
ax.set_xlabel("Attention head", fontsize=11)
ax.set_title(
    f"Top {top_n} Causal Attention Heads — IOI Task  (GPT-2 Small)\n"
    "Blue = restore IO prediction  |  recovery > 0.2 suggests causal involvement",
    fontsize=11,
)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
p3 = os.path.join(PLOTS_DIR, "top_causal_heads.png")
fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved → {p3}")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("EXPERIMENT COMPLETE")
print("=" * 60)
print(f"\nBaseline:  clean LD = {ld_clean:+.3f}  |  corrupted LD = {ld_corrupted:+.3f}")
print(f"\nTop 5 causal attention heads (recovery):")
for v, layer, head in head_scores[:5]:
    print(f"  L{layer}H{head}: {v:.3f}")
peak_resid = sorted(
    [(resid_grid[l, p], l, p) for l in range(N_LAYERS) for p in range(SEQ_LEN)],
    reverse=True,
)
print(f"\nTop 5 (layer, position) combinations in residual stream:")
for v, layer, pos in peak_resid[:5]:
    print(f"  L{layer} pos={pos} ('{tok_labels[pos].strip()}'): {v:.3f}")
print(f"\nPlots saved to {PLOTS_DIR}/")
print(f"  1. resid_stream_patching.png  — where in (layer, pos) is IO info stored")
print(f"  2. attn_head_patching.png     — which heads are causally responsible")
print(f"  3. top_causal_heads.png       — ranked bar chart of causal heads")

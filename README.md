# Activation Patching — Indirect Object Identification

Mechanistic interpretability experiment: **using activation patching (causal tracing) to identify which components of GPT-2 Small are causally responsible for the Indirect Object Identification (IOI) task**.

> *"Activation patching lets us ask: if the model had seen the clean input at this position, would it have produced the correct answer? Components where the answer is yes are causally necessary for the behaviour."*

This implements the core causal intervention technique used in Wang et al. 2022 ("Interpretability in the Wild") and Meng et al. 2022 (ROME).

---

## What Is Activation Patching?

Standard attention-pattern analysis (e.g. in [GPT2CircuitAnalysis](https://github.com/ajaykumarsoma/GPT2CircuitAnalysis)) is **correlational**: it shows *what* attention weights look like. Activation patching is **causal**: it shows *which* components causally determine the output.

The procedure for each candidate component:

```
1. Run model on clean prompt   → cache activations  → correct prediction
2. Run model on corrupted prompt                     → wrong prediction
3. Re-run corrupted prompt, but REPLACE activation
   at this component with the clean value
4. Measure: how much of the correct prediction is recovered?
```

**Recovery = 1.0** → this component *alone* is causally sufficient to restore the prediction.  
**Recovery ≈ 0.0** → this component carries no causal information for this task.

---

## Task — Indirect Object Identification (IOI)

```
Clean:     "When Mary and John went to the store, John gave a drink to ___"
            → correct answer: " Mary"  (indirect object)

Corrupted: "When John and Mary went to the store, Mary gave a drink to ___"
            → model now predicts " John"  (names swapped, so answer changes)
```

**Metric — Logit Difference (LD):**
```
LD = logit(" Mary") - logit(" John")   at the final token position
```
Clean: LD = +3.34 (model strongly prefers IO name)  
Corrupted: LD = −4.20 (model strongly prefers the swapped name)

---

## Results

### Experiment 1 — Residual Stream Patching

![Residual Stream Patching](plots/resid_stream_patching.png)

For each `(layer, position)`: patch the clean residual stream into the corrupted forward pass.

**Key finding:** The IO name position (pos=2, `" Mary"`) produces recovery >1.0 across **all early layers (L1–L5)**. This means:
- The IO name embedding is **causally necessary** to restore the correct prediction
- The information enters the residual stream at position 2 and is faithfully preserved through the early layers
- Recovery >1.0 (overcorrection) occurs because patching the clean IO embedding at pos=2 also carries the correct name's identity signal into the attention keys/queries of later layers

All other positions produce recovery near zero — the model's answer is determined almost entirely by which token occupies the IO name slot.

### Experiment 2 — Attention Head Patching

![Attention Head Patching](plots/attn_head_patching.png)

For each `(layer, head)`: patch the clean per-head attention output `z` (all positions) into the corrupted run.

**Key finding:** L9H9 (recovery=0.233) and L8H10 (recovery=0.149) are the strongest individual head contributors. These are late-layer heads, consistent with the "name mover" head role described in Wang et al. 2022 — heads that copy the IO name from its source position to the output position.

### Experiment 3 — Top Causal Heads

![Top Causal Heads](plots/top_causal_heads.png)

| Head | Recovery | Role hypothesis |
|---|---|---|
| L9H9 | 0.233 | Late-layer name mover candidate |
| L8H10 | 0.149 | Late-layer name mover candidate |
| L7H9 | 0.085 | Mid-layer information routing |
| L7H3 | 0.077 | Mid-layer information routing |
| L10H10 | 0.076 | Final-layer output head |

---

## Key Findings

| Finding | Status |
|---|---|
| IO name position (pos=2) is causally critical across early layers | ✅ Confirmed — recovery >1.0 |
| No single head provides >50% recovery alone | ✅ Confirmed — max head recovery = 0.23 |
| Late-layer heads (L8, L9) are most causally involved | ✅ Observed — consistent with name mover hypothesis |
| Exact circuit identification (which heads form a complete circuit) | ⚠️ Not established — requires path patching + larger dataset |

---

## Limitations and What I'd Do Differently

- **Only 3 IOI prompt pairs.** Wang et al. 2022 used 50+ carefully balanced templates across multiple name-pair combinations. With N=3, the averaged results are noisy and individual head recovery values are not reliable enough to identify a minimal circuit.

- **Activation patching, not path patching.** This experiment patches at the level of *residual stream positions* and *attention head outputs*. Path patching (Goldowsky-Dill et al. 2023) is strictly more precise: it isolates individual information *paths* rather than all information flowing through a component, and is needed to cleanly separate overlapping head contributions.

- **GPT-2 Small, not Medium.** Wang et al. identified the IOI circuit in GPT-2 Medium (345M). The specific head indices found here (L9H9, L8H10) should not be compared directly to their findings without validation on a larger dataset.

- **Recovery >1.0 is an artefact.** The residual stream at pos=2 carries the name identity signal in both the token embedding and early MLP outputs. Patching only that position injects the clean name's full contextual representation, which provides *more* signal than was present in the original clean run's compressed residual stream, causing apparent over-recovery.

- **Next step: per-position head patching.** The head patching here patches all positions simultaneously. Patching only the IO source position would give cleaner attribution.

---

## How to Run

```bash
git clone https://github.com/ajaykumarsoma/ActivationPatching.git
cd ActivationPatching
python -m venv venv && source venv/bin/activate
pip install torch transformer_lens matplotlib numpy

python experiment.py
# Runs on CPU (~21 seconds on Apple M4)
# GPT-2 Small weights cached after first run (~500MB)
# Saves 3 plots to plots/
```

---

## Code Structure

```
ActivationPatching/
├── experiment.py   # Full pipeline: load → prompt → patch → plot
└── plots/          # Generated outputs (3 PNG files)
```

---

## References

- Wang et al. (2022) — [Interpretability in the Wild: a Circuit for IOI in GPT-2 Small](https://arxiv.org/abs/2211.00593)
- Meng et al. (2022) — [Locating and Editing Factual Associations in GPT (ROME)](https://arxiv.org/abs/2202.05262)
- Goldowsky-Dill et al. (2023) — [Localizing Model Behaviour with Path Patching](https://arxiv.org/abs/2304.05969)
- Elhage et al. (2021) — [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- Neel Nanda — [TransformerLens](https://github.com/neelnanda-io/TransformerLens)

---

## Related Projects

| Project | How it connects |
|---|---|
| [GPT2CircuitAnalysis](https://github.com/ajaykumarsoma/GPT2CircuitAnalysis) | Correlational attention-pattern analysis — this project adds the causal layer |
| [ToyModelsOfSuperposition](https://github.com/ajaykumarsoma/ToyModelsOfSuperposition) | Shows *why* circuits are hard to find: polysemanticity means components serve multiple roles |
| [MinimalTransformer](https://github.com/ajaykumarsoma/MinimalTransformer) | From-scratch implementation showing how the residual stream is constructed |

---

*Experiment verified on Apple M4 MacBook Air (CPU), April 2026. Runtime ~21 seconds (`python experiment.py`).*

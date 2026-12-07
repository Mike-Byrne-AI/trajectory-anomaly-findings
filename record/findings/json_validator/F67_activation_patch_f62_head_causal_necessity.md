### F67 — The F62 binding head is CAUSALLY NECESSARY: activation-patching upgrades attention-mass correlation to necessity

**TP-43 (BP8). Eval-only** (no training, no GPU, no API, no `model.py` change — D-3) on the matched F61/F63
binding backbones at 3 inits `outputs/binding_{rigid,loose}_d192_l4_seed_{1337,1338,1339}` and their F61/F63
probe heads. F62 found, by attention-MASS **correlation**, that predictive-necessity gates the STRENGTH of a
pre-existing Layer-0 tag-reading head (rigid ~0.43 mass / 48.9× enrichment vs loose ~0.092 / 6.5× at the ref
site; F63: that 48.9× is the top of a 20.9×–48.9× init-spread, the init-robust quantity being the 5.4×–7.5×
amplification RATIO; head INDEX init-specific, always Layer 0). Mass is not necessity: a head can place
attention mass on the tag span without that mass *carrying* the tag to the payload prediction (it could route
via the MLP or a backup head). This finding **knocks the head out** and measures the effect.

**Question.** Is the F62-identified head causally necessary for the rigid binding, or is its tag-attention mass
epiphenomenal (the binding carried elsewhere)?

**Method (`tools/patch_binding_head.py`).** A forward hook on the chosen `block.attn` recomputes the block's
attention output from the module's OWN captured input (= `ln1(x)`) — byte-identical to `model.py:38-49` and to
`attention_attribution.recompute_attention_outputs` — and ZEROES or MEAN-SUBSTITUTES the selected head's
`(head_dim,)` slice of `att @ v` at the query column **before** the output projection, then returns the patched
block output so the rest of the forward proceeds on the intervened residual stream. The intervention lives
entirely in the hook (no `model.py` change, D-3). Two readouts are recomputed under the patch at **ref_pos**
(the query column both readouts consume — the LM predicts the payload char at ref_pos+1 FROM the hidden at
ref_pos, and F61's frozen probe reads the hidden AT ref_pos; **never ref_pos-1**, the tag-independent opener —
the TP-36/F62 query-site lesson encoded in the tool):
- **(1)** per-byte LM payload surprisal at ref_pos+1 (the `eval_binding_gate._graded_payload_surprisal`
  quantity; F61 anchor rigid 0.014 / loose 1.395 ≈ log K).
- **(2)** frozen K-way tag-decode at ref_pos (`binding_probe.decode_metrics`; F61 rigid AUROC 1.000 / loose
  0.654 / floor 0.490).

The head is **re-derived per backbone** as the top-enrichment Layer-0 head via `attention_attribution._binding_rows`
(F63: index is init-specific). split-seed 42 (F58); 600 val docs/arm.

**No-op faithfulness gate (the load-bearing pre-flight).** Under an IDENTITY intervention the patched forward
reproduces the true forward to **diff 0.00e+00** (< atol 1e-5) on every backbone — both the recompute-vs-true
TP-39 invariant and the identity-hook end-to-end check. So any knock-out effect is the intervention, not a
recompute artifact. (Asserted as a passing test on a fresh random model AND printed before every number.)

**Result — RIGID knock-out (mean-substitution; the binding's causal carrier), 3 inits:**

| seed | F62 head (enrich) | payload surprisal WITH → KO | decode AUROC WITH → KO | control-head KO (decode / surprisal) |
|---|---|---|---|---|
| 1337 | L0H1 (48.9×) | 0.014 → **4.32** | 1.000 → **0.205** | 1.000 / 0.014 (no-op) |
| 1338 | L0H2 (20.9×) | 0.046 → **2.14** | 1.000 → **0.754** | 1.000 / 0.050 (no-op) |
| 1339 | L0H5 (31.5×) | 0.013 → **3.90** | 1.000 → **0.368** | 1.000 / 0.013 (no-op) |

**The three controls all pass:**
- **Head-specific.** Knocking out a low-enrichment Layer-0 CONTROL head (L0H5 1.06× / L0H3 1.17× / L0H3 1.60×)
  is a **near-perfect no-op** every seed (decode stays 1.000; surprisal stays ≈ baseline). Ablating *any* head
  does NOT break the binding — only the F62 head.
- **Rigid-specific.** The SAME knock-out on the LOOSE backbone (whose head carries only the weak 4.1×–6.5×
  trace) barely moves the already-weak readouts: decode Δ −0.005 / −0.045 / −0.042 (0.656→0.652, 0.553→0.508,
  0.622→0.580), payload surprisal unchanged (≈ log K). Little to destroy, because predictive pressure never
  built a load-bearing head there (F61/F62).
- **Intervention-robust.** ZEROING reproduces mean-substitution on seed 1337 rigid (KO surprisal 4.33, decode
  0.238 vs mean's 4.32 / 0.205); the control-head zero-ablation is still effectively a no-op (decode 1.000,
  surprisal 0.014→0.031). The necessity verdict does not depend on the substitution choice.

**Verdict — CONFIRM: the F62 head is causally necessary for the rigid binding.** Removing it destroys both the
LM's own payload prediction (surprisal 0.013–0.046 → 2.1–4.3 nats) and the linear tag-decode (AUROC 1.000 →
0.21–0.75), every init; the effect is head-specific, rigid-specific, and intervention-robust. This upgrades
F62 from *attention-mass correlation* to *causal necessity*: the predictive-necessity-amplified Layer-0
tag-reading head doesn't just attend to the tag — its write at ref_pos **carries** the tag to the payload
prediction. The mechanistic correlate of F61's strength gate (D-20 leg b / D-21) is now causal, not
correlational.

**Init-stability (the F63 axis, reused).** Necessity is **qualitatively init-stable** (CONFIRM all 3 seeds,
head always Layer 0: L0H1/L0H2/L0H5); the **magnitude is seed-sensitive and tracks head strength** — the
weaker 20.9× head (seed 1338) gives the mildest decode collapse (0.754), the stronger 48.9×/31.5× heads the
deepest (0.205/0.368). Exactly F62/F63's stable-verdict / seed-sensitive-magnitude pattern.

**Honest caveats / nuances.**
1. **Mean- and zero-substitution OVER-disrupt** — rigid KO surprisal overshoots log K (to 2.1–4.3 > 1.386) and
   decode falls *below* the floor/chance band (0.21–0.38 < 0.490). The ablation does NOT cleanly "revert to the
   loose/uninformed level": replacing the head's tag-specific write with a tag-agnostic mean (or zero) leaves
   the downstream MLP/heads — tuned to the real head's output geometry — emitting a *confidently wrong* payload.
   The overshoot beyond log K / below floor is off-distribution disruption, **not** extra information. The
   NECESSITY claim is unaffected (the readouts collapse from their WITH levels); the overshoot magnitude is not
   load-bearing. (Glass-castle calibration: my pre-registered sub-prediction "surprisal → ~log K, decode →
   floor band" was directionally right but the "reverts to loose level" framing was miscalibrated — it
   overshoots; the CONFIRM direction was correct, the clean-revert magnitude was not.)
2. **Necessary, not proven SOLE carrier.** At the weak-head seed 1338 readout (2) only falls to 0.754 (still
   well above floor 0.490) while readout (1) collapses catastrophically (0.046→2.14) — a residual linear decode
   survives, consistent with F62 caveat (3) that the binding is more distributed than F54's single coref head.
   The head is necessary; whether it is the *sole* carrier needs a cumulative ablation of the F62 tail (open).
3. **Content-addressing confound carried open** (F62 caveat 1): the tag is the first field, so "the F62 head" is
   not separated from a first-key positional head. This finding patches the head AS IDENTIFIED by F62; necessity
   is conditional on that identification. The F54-Arm-C-style decoy (TP-45) closes it.
4. Backbone + probe seeds reuse F61/F63's (n=3 inits, same corpus / K=4 / 1-byte / 55 B separation; the program's
   single magnitude corner, TP-44 frontier).

**Confidence.**
- `verified` (these runs): the per-seed knock-out table; the diff-0.0 faithfulness gate; head-specificity
  (control no-op), rigid-specificity (loose no-op), intervention-robustness (zero ≈ mean).
- `probable`: that the F62 head is the PRIMARY causal carrier (readout (1) collapses catastrophically every
  seed) — but "sole carrier" is `open` (seed-1338 residual decode 0.754; distributed tail).
- `open`: content-addressing identity of the patched head (→ TP-45); cumulative ablation of the F62 tail.

**Relation to prior findings.** Upgrades **F62** (the attention-mass correlation this knock-out makes causal);
reuses **F63**'s 3 matched inits + per-backbone head re-derivation; cites **F61** (the matched corpus + the
0.014-vs-1.395 anchor + the 1.000/0.654/floor-0.490 decode this intervenes on), **F54** (the single-head coref
attribution precedent the method descends from), **F58** (split-seed 42 discipline). Extends the causal-floor
discipline of **D-21** to a knock-out; grounds **D-20** leg (b) at the level of causal necessity. Append-only —
F62/F61/F63/F54 untouched.

**Dated note — 2026-12-07 (before publication): other heads.** One low-enrichment control head per seed was knocked out here,
so the sentence that no other head breaks the binding is a statement about those control heads. F122 later knocked out every
head alone in the seed-1338 model read here (`outputs/binding_rigid_d192_l4_seed_1338`) and found two first-layer heads each
necessary alone: L0H1 +2.04 and L0H2 +2.09 nats (B 1.34).

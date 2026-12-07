### F99 — The realism arm's "frame" is CONVERTER-IMPOSED: `convert_real_traces.py` renders real Claude Code logs into the synthetic corpus's own `[user]` / `[claude]` / `[tool_use:NAME]` / `[tool_result:NAME]` tag literals, so F77's "the model predicts the literal frame at 0.009 nats on real data" partly measures the project's renderer; what is genuinely real in the MARKER channel is block ORDER and tool NAMES — re-scopes F77/F78, strengthens F79/F92/F95

**Arm**: `findings/realism_transfer/`. Scope finding — **code reading, no run**. Append-only: F77, F78, F79,
F80, F92, F95 are NOT edited. Nothing here touches the private corpora (`data/realism_check/`,
`data/real_*.jsonl`, gitignored); the fact is in a committed tool.

> **Verdict: FRAME-BY-CONSTRUCTION.** The bracket-tag bytes the realism arm calls the "structural frame" do
> not exist in `~/.claude/projects/*.jsonl`; the converter writes them, using the same literals the synthetic
> training corpus uses. A model trained on that frame predicting that frame on re-rendered real logs is
> expected by construction. The non-trivial content of the structural claim is **block ORDER** (which block type
> follows which — real) and **tool NAMES** (real, OOD). F78's marker-channel shuffle delta is a genuine
> real-trace measurement of order; F79/F95's finding that ≥59% of it is reproduced by a ≤12-byte n-gram is, if
> anything, easier to understand once part of the "grammar" being matched is the renderer's.

---

#### The converter fact [verified — read this session]

`tools/convert_real_traces.py`:
- `:35-36` — `BLOCK_USER = "[user]"`, `BLOCK_CLAUDE = "[claude]"`.
- `:121` — text blocks become `f"{tag} {text}"` with `tag ∈ {BLOCK_CLAUDE, BLOCK_USER}` by role.
- `:124` — `tool_use` blocks become `f"[tool_use:{name}] {_stringify_input(...)}"`; the input is re-serialised as
  compact JSON *"matching the synthetic `[tool_use:view] {"path": "foo.py"}` style"* (docstring of
  `_stringify_input`, `:41-43`).
- `:128` — `tool_result` blocks become `f"[tool_result:{name}] {_result_text(...)}"`.
- Docstring `:1-16`: the output is *"the `[user] / [claude] / [tool_use:NAME] / [tool_result:NAME]` tagged text
  trace that `src.dataset` / `src.eval` consume"*; fidelity choices (real tool names kept, `thinking` dropped,
  sidechains excluded) were a user decision on 2026-06-22.

These are the tag literals of `synthetic_v1` / `synthetic_v1_aug` (the LM's training frame; synthetic tool names
`bash` / `view` / `str_replace`). The raw logs carry roles and tool names as JSON fields; the brackets, the
words `user`/`claude`/`tool_use`/`tool_result`, the colon and the newline-before-`[` block separator are all
renderer output.

#### What this re-scopes

- **F77** — *"The model predicts the literal CC-trace frame (`[user]`/`[claude]`/`[tool_use:`/`[tool_result:`)
  at median 0.009 nats on real data ≈ 0.003 on synthetic — a ~600× gap below content"* (F77 lines 33–34). The
  MARKER bucket (1.24 % of bytes) is (i) renderer-emitted frame bytes identical to training and (ii) the
  tool-NAME span, measured by F92 at **23.42 % of marker bytes** (13,889 / 59,315) and OOD (F77's
  `marker:tool_use` mean 2.600 against median 0.054). Part (i) predicting at the synthetic rate is not transfer;
  it is the same bytes. F77's two load-bearing readings survive in narrowed form: **(a)** the differential
  degradation (marker Δ ≪ content Δ) holds, with (i) contributing zero degradation by construction and the
  real degradation living in (ii) and in order; **(b)** "content novelty dominates the session metric" is
  untouched — content bytes are real.
- **F78** — the marker-channel shuffle delta (+0.349, 20/20) permutes REAL blocks, so it measures real block
  ORDER and is a genuine real-trace result. Its *interpretation* was already deflated by F79 (≥52 % local) and
  F95 (≥59 % with the backoff floor; real traces carry ≤~7.9 bytes of context the synthetic fit corpus has seen).
  This finding adds that the local statistics being matched include the renderer's own grammar (`]\n[`,
  `[tool_result:` after `[tool_use:`), which is one reason a ≤12-byte model reproduces most of the signal.
- **F80** — untouched: the in-distribution content null is about content bytes. Its marker "control" (+0.09,
  14/14) certifies that the real-trained LM learned the frame — which, per this finding, is the renderer's
  frame; the review's existing caveat (the control is itself beaten 3× by the n-gram floor) already reads it
  as "learned the LOCAL frame".
- **F89 / F92 / F95** — unaffected or strengthened (F92's frame-only mask removes exactly the (ii) span; its
  arm-(a) result, that the name span carries ~4 % of the signal, means ~96 % of the marker signal lives on the
  renderer-imposed frame bytes' ORDER).

#### What is and is not claimed

- **Claimed**: any sentence of the form *"the model recognizes the real Claude Code frame"* or *"trajectory
  structure transfers to real traces"* must become *"the renderer reproduces the training frame; the model's
  structural signal on real traces is block-order predictability, and ≥59 % of that is ≤12-byte-local"*.
- **Not claimed**: that F77/F78 were wrong about what they measured. F77 explicitly treated tool-name novelty as
  part of the real shift and F78 named the name-span caveat (OQ1); neither named the frame half, and
  `docs/RESULTS.md` §4 and `PROJECT_NARRATIVE.md` carry "structure transfers" without the qualifier.
- **Unpriced**: the nats split between (i) and (ii) inside the 0.009 median. F92's 23.42 % bounds (ii) in
  BYTES, not in surprisal mass.

**Why it matters**: the realism arc is the project's mission result and the first thing an outside reader would
quote. Stated as written in RESULTS §4 it over-claims by exactly the construction this finding names; stated
as re-scoped it is consistent with every later finding in the arm and with the project's own content-novelty
law. It also sharpens G-2 and G-8: a second-population corpus rendered through the same converter inherits the
same frame, so cross-population replication tests order and content, not frame recognition.

**Context**: 2026-10-09; `tools/convert_real_traces.py` read in full; F77 lines 1–60, F78 lines 1–60, F92 lines
30–50, F95 lines 1–20 read; no corpus opened, no model run. Surfaced during the writeup-readiness review that
also produced F97/F98.

**Status**: noted; proposes a **frame-alphabet control** (CPU, eval-only, G-22-adjacent, needs the owner-local
`real_v1` corpus): re-render the same 20 traces with a never-trained tag alphabet (e.g. `<<U>>`, `<<A>>`,
`<<T:name>>`, `<<R:name>>`), re-run `tools/realism_decompose.py` and `realism_recover.py` with the marker mask
pointed at the new tags. Pre-registered expectations: the marker **median** rises from 0.009 toward content
levels (the frame bytes are now OOD — confirms (i) dominated the 0.009); the marker-channel **shuffle delta**
is the informative number — if it collapses, the model's order knowledge was carried by the trained frame
literals (local n-gram, per F79/F95); if it survives at a comparable fraction of the n-gram floor, order
knowledge is frame-independent. Either branch is a one-line amendment to RESULTS §4. No decision touched.

**Confidence**: the converter fact `[verified]`; "(i) predicting at the synthetic rate is expected by
construction" `[verified]` (it follows from the literals being identical); the (i)/(ii) split in nats
`[unpriced]`; the frame-alphabet control's branches `[imagined]`.

**Open**: (1) the frame-alphabet control. (2) Whether `synthetic_v1`'s `\n[` block separator and the
`[tool_use:X]\n[tool_result:X]` pairing — the exact patterns F42 credited the transformer with learning — are
the components of the +0.349 that the ≤12-byte floor reproduces (a per-pattern decomposition of the F95 floor
would show it). (3) Whether any external corpus for G-8 should be rendered through a DIFFERENT frame than the
training frame on purpose, so that frame recognition and order recognition are never conflated again.

**Extends/refines** (append-only, none edited): **F77** (frame claim re-scoped to order + names), **F78**
(interpretation narrowed; measurement stands), **F79 / F92 / F95** (strengthened), **F80** (marker control
re-read), **F42** (the block-transition patterns it credited are renderer grammar on real traces too).
Relates to `docs/RESULTS.md` §4 and `PROJECT_NARRATIVE.md` (flagged in the 2026-10-09 dated note, not edited),
and to goldprints **G-2 / G-8 / G-22** (the frame variable should enter their designs).

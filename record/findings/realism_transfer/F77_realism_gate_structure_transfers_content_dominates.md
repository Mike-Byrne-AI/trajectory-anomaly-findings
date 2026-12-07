### F77 — Realism gate (TP-24): trajectory STRUCTURE transfers to real CC traces; CONTENT novelty dominates the session metric and dilutes the structural signal

**Observation**: The first-ever test of the project's deepest unverified assumption — does anything the model
learned on SYNTHETIC traces (F1–F76) bear on REAL Claude Code session traces? Ran `tools/realism_check.py`
(TP-24, zero-training, eval-only) on 20 real traces converted from the user's own `~/.claude/projects/*`
session logs, with `synthetic_v1` as the in-distribution reference. All three pre-registered directions hold —
but the **magnitude inverts the naive read**, and a byte-bucket decomposition (`tools/realism_decompose.py`)
shows why.

Whole-session gate (lm_v1aug_seed_1337):

| Readout | Real (n=20) | Synthetic ref | Pre-reg (F2/F31/F42) |
|---|---|---|---|
| mean surprisal | 4.973 nats | 0.181 | shifts higher/wider ✓ |
| median surprisal | 5.393 | 0.010 | (≈540×) |
| top-K on block boundaries | 0/20 | (0/8) | most OFF — content-novelty ✓ |
| shuffle delta sign | 19/20 positive | 17/17 (TP-24 cal) | stays positive ✓ |
| shuffle delta size | **+0.006 nats** | +0.145 (cal) | (~24× weaker, dwarfed by std 3.12) |

Naively this reads as "weak transfer / model is lost." The structure-vs-content decomposition refutes that
reading. Bucketing every real byte by whether it is a structural `[tag]` MARKER vs block CONTENT
(lm_v1aug_seed_1337; median is the honest center — means are tail-inflated):

| bucket | %bytes | mean | **median** |
|---|---|---|---|
| MARKER (structural frame) | 1.24% | 2.030 | **0.009** |
| CONTENT (body) | 98.76% | 5.010 | **5.426** |
| marker:claude | 0.15% | 0.317 | 0.007 |
| marker:tool_result | 0.58% | 2.015 | 0.006 |
| marker:tool_use | 0.49% | 2.600 | 0.054 |
| content:tool_result | 58.96% | 5.076 | 5.472 |

The model predicts the literal CC-trace frame (`[user]`/`[claude]`/`[tool_use:`/`[tool_result:`) at median
**0.009 nats on real data ≈ 0.003 on synthetic** — a ~600× gap below content. The 27× whole-session mean shift
is **entirely content novelty** (98.76% of bytes, median 5.43; the worst bucket is `content:tool_result` —
real file-dumps/command output the synthetic sandbox never contained). The format-convention confound (the
real-vs-synthetic hedge) is isolated to tool NAMES (`Bash`/`Read` vs synthetic `bash`/`view`): `marker:tool_use`
mean 2.600 against median 0.054 — [probable] tail-driven by the OOD name bytes — but that is <0.5% of bytes and
does not touch the content story, so a separate tool-name-normalization run was unnecessary (the decomposition
subsumes it).

**Checkpoint robustness** — re-ran the decomposition on `run_003` (the F1/F2-canonical weak/overfit LM,
best-val 2.535). The *direction* reproduces but the magnitude is LM-quality-dependent. The robust quantity is
DIFFERENTIAL degradation (synthetic→real Δmedian):

| | marker (structure) | content |
|---|---|---|
| lm_v1aug (best-val 0.266) | 0.003 → 0.009 (**Δ +0.006**) | 0.012 → 5.43 (**Δ +5.4**) |
| run_003 (best-val 2.535) | 0.551 → 0.816 (**Δ +0.27**) | 2.07 → 3.25 (**Δ +1.18**) |

Both checkpoints: structure degrades far less than content off-distribution (marker Δ ≪ content Δ). The
*absolute* "frame predicted at ~0" is specific to the well-trained LM (run_003 barely learned even synthetic
structure, so it can't show ~0 anywhere); the *differential* (structure transfers, content doesn't) is robust.

**Context**: Eval-only, no training, no API. Checkpoints `outputs/lm_v1aug_seed_1337/checkpoint.pt` (primary)
and `outputs/run_003/checkpoint.pt` (robustness). Real traces: `data/realism_check/real_v1.jsonl` (20 sessions,
gitignored — user data), produced by new `tools/convert_real_traces.py` (faithful conversion: real tool names
kept, `thinking` blocks dropped, sidechains excluded — user decision 2026-06-22; mixed sample across all
`~/.claude/projects/*` EXCEPT trajectory-anomaly itself, shuffle-eligible ≥4 tool blocks, rendered 22.7–384 KB).
New analysis tool `tools/realism_decompose.py` (byte-bucket structure-vs-content decomposition; reuses the
gate's verified loader + `_boundary_byte_spans`). Raw report at `outputs/realism_check_report.txt` (gitignored).

**Why it matters**: This is the MISSION-question gate, and the honest verdict is the OPPOSITE of "weak
transfer." The trajectory GRAMMAR the model learned in the synthetic sandbox transfers cleanly to real traces;
what does NOT transfer is content prediction, exactly the **F2/F31 content-novelty signature confirmed on real
data** (top-K 0/20 on boundaries; surprise lives in novel code/file-dumps). The near-dead whole-session shuffle
delta (+0.006) is then the **F49/F59 dilution lesson reproduced on real data**: shuffle perturbs exactly the
structural transitions, which are ~1% of bytes at ~0 surprisal, so a real signal is buried under the 99%
content mass at ~5 nats. So at this scale the project's pessimistic pole holds — the model is a content-novelty
detector — but the structural signal it does carry is genuine and generalizes; it is the session-level
*aggregation* (whole-doc mean) that destroys it, not the representation. This neither validates nor invalidates
the in-distribution synthetic AUROCs (F1–F76 stand on their own terms — hedge 2); it bounds what a whole-session
surprisal score can do on real traces.

**Status**: acted on — TP-24 gate RUN (build was done 2026-06-08; user supplied data 2026-06-23). Differential
transfer (structure transfers, content doesn't) is **[probable]** — robust across 2 checkpoints and coherent
with F2/F31/F49, but n=20 is below the F6 noise floor, qualitative by the gate's contract (NO AUROC), single
corpus, single anomaly seed. New arm `realism_transfer/`. No prior finding edited.

**Open question**: (1) The 20 real traces are a mixed sample skewed toward the user's own dev/research
workflows (markdown, Python, PowerShell, findings files) — a different real population (e.g. heavy
web/JS sessions) could shift the content distribution further; the structure claim should hold (the frame is
fixed) but is untested there. (2) Tool-name novelty is bounded here but a richer real tool vocabulary would
inflate `marker:tool_use` more — still <1% of bytes. (3) Whether the structural signal is RECOVERABLE on real
data with a non-diluting readout (per-position / marker-restricted surprisal, the F49→F59 move) is the obvious
next test — the decomposition shows the signal is present; this gate never tried to read it out. (4) `n=20`
below F6; a per-trace AUROC is explicitly out of scope (gate contract). (5) New tools
`convert_real_traces.py` / `realism_decompose.py` are currently untested (data-prep / analysis utilities, not
in the suite). Cites F2/F31 (content-novelty mechanism), F42 (shuffle byte-local transition signal), F49/F59
(mean-dilution / per-position re-read), F6 (small-n floor), TP-24 (the gate).

**Dated note — 2026-12-07 (before publication): later findings.** Read this with F79, F95, F99 and the F112-addendum. F99: the
bracket-tag frame bytes (`[user]`, `[claude]`, `[tool_use:NAME]`, `[tool_result:NAME]`) are written by this project's
converter and do not occur in the raw logs, so the low surprisal on the frame partly measures the renderer; what is real in
the marker channel is block order and tool names. F79, F95 and the F112-addendum: a same-locality n-gram floor reproduces at
least 52 %, then at least 59 %, then at least 63 % of the real marker signal, so what transfers is largely a local
block-transition detector, not a non-local grammar. The control F99 proposes, which would separate recognising the tags from
recognising their order, has not been run.

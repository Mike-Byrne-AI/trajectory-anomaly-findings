### F124 — Resample ablation of every head alone in the ten rigid binding-backbone models (pre-registered read, CPU): the heads necessary alone are the mean-ablation heads in **13 of 15** model-gap units, and in the two others resampling finds MORE: in seed 1340's mix model at 235 B, where mean ablation found no single necessary head (F123), the first-layer head L0H4 and the last-layer head L3H4 are each necessary alone; in seed 1341's mix model at 55 B its relay reader L3H3 is. Every head that mean ablation calls necessary passes the same-tag control (14 of 14), and 13 of 14 move at least half of the answers to the donor's letter. Mean ablation understates the relay readers' cost 1.9 to 4.5 times and the first-layer heads' 1.1 to 1.7 times.

**Status**: pre-registered read. `config/backbone_followup_reads_frozen.json` (sha256 `54d7653e…`) was written at 06:35:22 UTC on
2026-12-04 and the first unit file at 06:36:43 UTC; the frozen file was NOT committed before the read (it records `git_dirty: true`
over commit `9fae56e`), so the order rests on those times and on the tool refusing `--freeze` when any read exists. Read once, on
CPU, 15 units; the agreement gate passed on all 15. Tool `tools/backbone_followup_reads.py` (`--stage resample`, `--verdict`,
`--extract`); tracked extract `results/backbone_followup_reads.json`; unit files in gitignored `outputs/backbone_followups/resample/`.
Item H2 of `docs/BACKBONE_FOLLOWUPS_2026-12-04.md`. 2026-12-04.

**Why it was run.** Every route class of the backbone release (F108, F110, F119, F122, F123) rests on mean ablation: a head's write at
the query replaced by its average over the documents. A model can be hurt by an average that is far from anything it ever sees, or
can recover from an average that still points the right way; the outside readers of the backbone plan's phase F named this as their
main doubt. Resample ablation replaces the write by what the same head writes in another held-out document, which is a value the
model does see.

**Design, as frozen.**
- Models: the ten rigid models, the six the package ships (`mix/1337..1339`, `one-gap-55/1337..1339`) and the four fresh seeds of F123
  (`mix/1340`, `mix/1341`, `one-gap-55/1340`, `one-gap-55/1341`). Units: each model at its deciding gaps (mix 55 and 235 B; one-gap
  55 B), 15 in all, on the held-out documents of the stored phase A / F123 sweeps.
- Gate: the ids of the documents, their count, the intact surprisal and every head's mean-ablation cost must equal the stored sweep's
  (atol / rtol 1e-5), or the unit is not read.
- Per head, alone, at the query: five draws of donors (`random.Random(20261204 + draw)`), each document's donor drawn three ways:
  ANY (another document at random), OTHER (another document with another tag), SAME (another document with the same tag, the
  control). Read: the mean rise in surprisal at the answer with ANY donors (and its range over the draws), the same with SAME
  donors, and the share of documents whose top prediction (over all bytes, not only a–d) is the OTHER donor's letter ("follow";
  the a–d version would read at least as high).
- Thresholds: phase A's, unchanged. NECESSARY if the ANY rise is at least 0.5 B, PARTIAL from 0.15 B, B = ln 4 minus the intact
  surprisal. A unit AGREES when its resample-necessary set equals its mean-ablation-necessary set. The control passes when a
  necessary head's SAME rise is under 0.15 B.

**Observation, the gate.** 15 of 15 pass; the largest difference from the stored mean-ablation costs is 0.0.

**Observation, the units.** Mean = the stored mean-ablation cost; resample = the mean ANY rise over the five draws, with its range;
follow = the share of documents answered with the OTHER donor's letter, mean over the draws. Nats; n = held-out documents.

| model, gap | n | B | head | mean | resample (range) | follow | mean / resample reading |
|---|---|---|---|---|---|---|---|
| mix/1337, 235 | 241 | 1.376 | L3H5 | 1.956 | 4.770 (4.431–5.008) | 1.000 | NECESSARY / NECESSARY |
| mix/1337, 55 | 259 | 1.378 | L3H5 | 2.588 | 5.032 (4.757–5.209) | 1.000 | NECESSARY / NECESSARY |
| mix/1338, 235 | 241 | 1.368 | L3H1 | 1.885 | 4.474 (4.218–4.676) | 1.000 | NECESSARY / NECESSARY |
| mix/1338, 55 | 259 | 1.372 | L3H1 | 0.914 | 4.134 (3.866–4.285) | 1.000 | NECESSARY / NECESSARY |
| mix/1339, 235 | 241 | 1.371 | L2H0 | 1.031 | 3.480 (3.207–3.775) | 0.906 | NECESSARY / NECESSARY |
| mix/1339, 55 | 259 | 1.375 | L2H0 | 0.726 | 3.243 (3.033–3.348) | 0.945 | NECESSARY / NECESSARY |
| mix/1340, 235 | 241 | 1.355 | L0H4 | 0.240 | 0.850 (0.767–1.000) | 0.401 | PARTIAL / **NECESSARY** |
| mix/1340, 235 | 241 | 1.355 | L3H4 | 0.346 | 0.787 (0.729–0.847) | 0.277 | PARTIAL / **NECESSARY** |
| mix/1340, 55 | 259 | 1.376 | L0H4 | 1.650 | 2.845 (2.732–2.928) | 0.923 | NECESSARY / NECESSARY |
| mix/1341, 235 | 241 | 1.370 | L3H3 | 1.057 | 3.111 (2.852–3.353) | 0.927 | NECESSARY / NECESSARY |
| mix/1341, 55 | 259 | 1.378 | L3H3 | 0.478 | 3.159 (2.973–3.347) | 0.980 | PARTIAL / **NECESSARY** |
| one-gap-55/1337, 55 | 600 | 1.372 | L0H1 | 4.303 | 5.201 (4.954–5.366) | 1.000 | NECESSARY / NECESSARY |
| one-gap-55/1338, 55 | 600 | 1.340 | L0H1 | 2.037 | 3.230 (3.145–3.316) | 0.658 | NECESSARY / NECESSARY |
| one-gap-55/1338, 55 | 600 | 1.340 | L0H2 | 2.090 | 2.374 (2.323–2.495) | 0.427 | NECESSARY / NECESSARY |
| one-gap-55/1339, 55 | 600 | 1.373 | L0H5 | 3.891 | 5.046 (4.801–5.193) | 0.998 | NECESSARY / NECESSARY |
| one-gap-55/1340, 55 | 600 | 1.366 | L0H4 | 4.709 | 4.980 (4.739–5.141) | 1.000 | NECESSARY / NECESSARY |
| one-gap-55/1341, 55 | 600 | 1.373 | L0H0 | 2.778 | 4.752 (4.528–4.888) | 0.818 | NECESSARY / NECESSARY |
| one-gap-55/1341, 55 | 600 | 1.373 | L3H0 | 0.013 | 0.265 (0.239–0.281) | 0.095 | not / PARTIAL |

Every other head of every unit reads NOT-NECESSARY by both ablations. Every head read NECESSARY by resampling clears 0.5 B in each of
its five draws (the lowest draw is 1.08 times the threshold).

**Observation, the counts.**
- Agreement: 13 of 15 units. The two that do not agree are both stricter under resampling: `mix/1340` at 235 B (mean: none
  necessary, L0H4 and L3H4 partial; resample: both necessary) and `mix/1341` at 55 B (mean: none, L3H3 partial; resample: L3H3).
- Control: 14 of 14 mean-necessary heads; the largest SAME-donor rise of any head in any unit is 0.013 nats.
- Follow at least one half: 13 of 14. The exception is `one-gap-55/1338`'s L0H2 (0.427); its other head L0H1 moves 0.658. F122
  found these two carry the tag jointly (alone, each moves the answer for some tag pairs and never for others).
- Ratio of the resample cost to the mean cost, over the 14 mean-necessary heads: 1.06 to 1.72 for the first-layer heads (seven
  heads), 1.94 to 4.52 for the layer-2 and layer-3 readers (seven heads).

**The guesses written at the freeze, scored.** R1, every unit agrees (about 0.7): wrong, 13 of 15. R2, every mean-necessary head
passes the same-donor control (about 0.8): right. R3, every mean-necessary head moves at least half the answers to an OTHER donor's
letter (about 0.6, with F122's pair named as the risk): wrong, 13 of 14, the risk named.

**Interpretation.**
- `[verified]` No route class of the release is overturned by the change of ablation: every head that mean ablation called necessary
  is necessary under resampling, the answer follows the donor's letter where one head carries the tag, and a donor with the same tag
  changes nothing. Mean ablation was not inventing carriers here.
- `[verified]` It was missing some. Where mean ablation found a head only PARTIAL, a donor's write could make it necessary: the
  relay reader of `mix/1341` at 55 B, and two heads of `mix/1340` at 235 B. F123's description of that model at 235 B ("a direct
  head and later heads that back each other up at 235 B (each alone PARTIAL, together NECESSARY)") is a mean-ablation statement; replaced by another
  document's write, L0H4 and L3H4 are each necessary alone, and each moves only part of the answers (0.40, 0.28), so the tag is
  carried by both in part.
- `[probable]` Why the readers' ratio is larger: a reader's average write still points at no letter in particular and later layers
  recover part of the answer from elsewhere, while another document's write points at a wrong letter (the readers' resample rises,
  3.1 to 5.0 nats, exceed B, so the right letter then gets less than a one-in-four share). This is the usual reason resample ablation is preferred to mean ablation, and it
  was not tested here beyond the numbers above.

**What this qualifies.** Nothing below is edited.
- F123's reading of seed 1340 at 235 B as BOTH, its heads "each alone PARTIAL, together NECESSARY": true by mean ablation. Under resampling two heads are
  each necessary alone at 235 B. The cell's class (BOTH) is the one-head rule's, which uses mean ablation, and is unchanged.
- F122's counts of heads necessary alone ("one necessary head in 30, none in 6, TWO in 1"): mean-ablation counts. At the deciding
  gaps of the six shipped models, the only release models read here, resampling names the same heads; the two units that change are
  F123's fresh models.
- The `binding-backbone` package's README sentence "has no single necessary head at `235`" (of `mix/1340`) is a mean-ablation
  statement; the plan's H5 says so in the folder.

**Open.**
- Resampling at the other gaps (119, 167 B), at shifted documents (F122's shift sweep), at byte 12, and on the record's remaining
  eleven release models: not read.
- Whether the PARTIAL L3H0 of `one-gap-55/1341` under resampling (0.265, 0.19 B) does anything a knock-out of its set would show.

**Verifier**: none added. `tests/test_backbone_followup_reads.py` holds the tool's pure pieces (the donor rule, the gap ladder, the
gap classes, the model list).

**Dated note — 2026-12-07 (before publication): who read.** The outside readers of the backbone plan's phase F named above
were two new Claude (Opus) sessions, not people.

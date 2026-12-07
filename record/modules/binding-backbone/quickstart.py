"""Quick start for the binding backbone: which attention head carries a fact across 235 bytes, and what it carries.

Run it from anywhere:  python quickstart.py   (it finds the package beside it)
CPU is enough. It needs Python 3.11 or later and torch 2.0 or later. On the desktop CPU it was built on, shared with
other work, three runs took 55 to 59 seconds.

The task: every document in the corpus opens with a tag, one of the letters A to D at byte 8, and ends with an
answer, the same letter in lower case. Between them is random filler, so the byte before the answer sits 23, 55,
119, 167 or 235 bytes after the tag (the document's separation). The model in `binding_backbone/backbone/`
(`mix/1337` in `binding_backbone/models.json`) was trained on those documents and predicts the answer almost
perfectly. On the documents its training run held out, this script

  0. checks the task on every document of the corpus and measures the model's size and baseline,
  1. knocks out each of its 24 attention heads alone, at every separation, and finds the one that matters,
  2. shows the route the tag takes to that head, with every head knocked out alone at the byte the route passes,
  3. swaps what a head writes for what it writes in a document with another tag, for all twelve ordered pairs of
     tags, to see whether the tag's value travels that route,
  4. changes only what the head the answer depends on reads at that byte, to see which writes there it reads,
  5. renames that byte, to see where that head's attention goes then and when the byte's own content wins,
  6. moves every document later in the model's window, to see whether the route follows the document,
  7. knocks out every head of a second model, trained on one separation only, to see which head it needs, and
  8. checks every number it can against "the record": the research project these models come from, whose own
     measurements on them are copied under `binding_backbone/record/` (`README.md` there explains them).

Surprisal at the answer is in nats: near 0 when the model knows the answer, ln 4 = 1.386 when it is guessing among
the four letters, more than that when it is confidently wrong. The tools are in `binding_backbone/heads.py`.

What this is not: parts 0 to 6 are one model, trained once with one seed, on one synthetic task. Five more models
are inside the package: the same recipe with two other seeds, and three trained with one separation only. In each
the answer depends on other heads, so L3H5 below is this model's head, not the recipe's. Part 7 reads one of the
five; `python -m binding_backbone.contrast` reads all six.
"""
import math
import statistics
import sys
import textwrap
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))         # the package folder beside this file

import torch

from binding_backbone import (KnockOuts, corpus_matches_training_run, load, mean_attention, model_row, models,
                              read_corpus, read_record, top_keys)
from binding_backbone.contrast import read_gap, record_rows

GUESSING = math.log(4)
FAR, NEAR = 235, 55                 # the separations the record's result files cover
OTHER = "one-gap-55/1337"           # the second model, read in part 7: trained on the 55 byte separation only


def agrees(here, recorded):
    """Within 1e-5 of the record's number, relative (or 1e-5 nats for a number below 1)."""
    return abs(here - recorded) <= 1e-5 * max(1.0, abs(recorded))


def name(head):
    return f"L{head[0]}H{head[1]}"


def heads_of(groups):              # a record set {"layer": [heads]} as [(layer, head)]
    return [(int(layer), head) for layer, heads in groups.items() for head in heads]


def up(value):                     # rounded up to four decimals, never down
    return f"{math.ceil(value * 1e4) / 1e4:.4f}"


def twelve_pairs(s, run):
    """{(a document's tag, its donor's tag): [(answered with the donor's letter, the answer given), ...]} over the
    twelve ordered pairs of tags, which three donor rules give between them: the next letter, the previous one and
    two letters on. `run(donors)` returns the log-probabilities at the answer when each document gets its donor's
    value."""
    d, pairs = documents[s], {}
    letters = list(d.by_tag())
    for rule in ("next", "previous", {t: letters[(i + 2) % len(letters)] for i, t in enumerate(letters)}):
        donors = d.donors(rule)
        said = run(donors).argmax(dim=-1)
        hit = said == d.answers[donors]
        for i, own in enumerate(d.tags):
            pairs.setdefault((own, d.tags[int(donors[i])]), []).append((bool(hit[i]), chr(int(said[i]))))
    return pairs


def spread_of(pairs):
    """The share of documents that answer with the donor's letter: in the pair of tags where it is lowest, in the
    median pair, in the highest, and over the documents of all pairs pooled."""
    share = sorted(sum(hit for hit, _ in v) / len(v) for v in pairs.values())
    pooled = sum(hit for v in pairs.values() for hit, _ in v) / sum(len(v) for v in pairs.values())
    return share[0], statistics.median(share), share[-1], pooled


def moved(pairs):
    """The pairs of tags in which at least one document answers with the donor's letter: documents that do / all."""
    some = [f"{own} given {given}'s {n}/{len(v)}" for (own, given), v in sorted(pairs.items())
            if (n := sum(hit for hit, _ in v))]
    return "none" if not some else ", ".join(some) if len(some) <= 4 else f"{len(some)} of the twelve pairs"


# ---- the model, the documents it never trained on, the record's result files
model, tokenizer, documents = load()
probes = {sep: KnockOuts(model, d.ids, d.query) for sep, d in documents.items()}
record = {sep: read_record(sep) for sep in (FAR, NEAR)}
layers, heads = len(model.blocks), model.blocks[0].attn.n_heads
TAG = documents[FAR].tag_pos

# ---- 0. the task, checked on every document of the corpus; the model's size; the baseline
corpus = read_corpus()
seps = sorted(documents)


def follows_task(doc):
    raw = doc["tokens"].encode("utf-8")
    tag, answer = raw[TAG:TAG + 1], raw[doc["ref_pos"] + 1:doc["ref_pos"] + 2]
    return (tag in (b"A", b"B", b"C", b"D") and answer == tag.lower() and doc["ref_pos"] + 1 == len(raw) - 3
            and doc["ref_pos"] - TAG in seps)


task_holds = all(follows_task(doc) for doc in corpus)
same_corpus = corpus_matches_training_run()
weights = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in model.classifier_head.parameters())
text = documents[FAR].texts[0]
unused = sum(p.numel() for p in model.classifier_head.parameters())
print("0. The task: every document opens with a tag, a letter A to D at byte 8, and ends with the answer, the same")
print(f"   letter in lower case. The byte before the answer is {', '.join(map(str, seps[:-1]))} or {seps[-1]} bytes "
      f"after the tag.")
print(f"   Checked on all {len(corpus)} documents of the corpus: {task_holds}")
print(f"       {text[:43]} ... {text[text.rindex(',') + 1:]}")
print(f"   The model: {layers} layers of {heads} attention heads, {weights:,} weights (the input and output embedding "
      f"is one shared")
print(f"   matrix, counted once; a {unused}-weight classification layer the language model never uses is left out). "
      f"It reads")
print("   up to the byte before the answer and predicts the next byte.")
print("   Held-out documents, never trained on: "
      + ", ".join(f"{len(documents[s])} at {s}" + (" bytes" if s == seps[0] else "") for s in seps) + ".")
print(f"   The corpus is the one the model's training run names: {same_corpus}")
print("   Surprisal at the answer with nothing knocked out (the baseline), nats: "
      + ", ".join(f"{probes[s].surprisal():.4f}" for s in seps) + ",")
print(f"   so the model knows the answer. Guessing among the four letters would read {GUESSING:.4f} (ln 4).")
print()

# ---- 1. every head knocked out alone, at the byte before the answer, at every separation
sweep = {s: probes[s].sweep() for s in seps}
print("1. Each head knocked out alone at the byte before the answer: surprisal at the answer, nats")
print("   Knocked out means: what the head writes at that byte is replaced by its average over the documents of that")
print("   separation, and the rest of the model runs as usual. This is mean ablation; `replace=\"zero\"` in heads.py")
print("   writes zeros instead, a zero ablation.")
for s in seps:
    print(f"   {s} bytes (baseline {probes[s].surprisal():.4f})".ljust(32)
          + "".join(f"{f'H{h}':>8s}" for h in range(heads)))
    for layer in range(layers):
        print(f"      L{layer}".ljust(32) + "".join(f"{sweep[s][layer, h]:8.4f}" for h in range(heads)))
tops = {s: max(sweep[s], key=sweep[s].get) for s in seps}
carrier = tops[FAR]
rise = {s: max(abs(v - probes[s].surprisal()) for k, v in sweep[s].items() if k != carrier) for s in seps}
alone = len(set(tops.values())) == 1 and all(rise[s] < 0.1 * (sweep[s][carrier] - probes[s].surprisal())
                                             for s in seps)
low, high = min(sweep[s][carrier] for s in seps), max(sweep[s][carrier] for s in seps)
print(f"   {'One head matters at every separation' if alone else 'The largest'}: {name(carrier)}, {low:.4f} to "
      f"{high:.4f} nats; every other head stays")
print(f"   within {up(max(rise.values()))} of the baseline.")
picks, right = {}, {}
for s in seps:
    logp = probes[s].log_probs(carrier)
    said = logp.argmax(dim=-1)
    right[s] = float((said == documents[s].answers).double().mean())
    picks[s] = " ".join(Counter(chr(int(said[i])) for i in idx).most_common(1)[0][0]
                        for idx in documents[s].by_tag().values())
mixed = [s for s in seps if len(set(picks[s].split())) > 1]
print(f"   With {name(carrier)} knocked out, the answer the model gives most often for documents tagged A, B, C and D "
      f"is")
print("     " + ", ".join(f"{picks[s]} at {s}" + (" bytes" if s == seps[0] else "") for s in seps) + ",")
print("   right on " + ", ".join(f"{right[s]:.3f}" for s in seps) + " of them. So the answer stops following the tag"
      + (f" (at {', '.join(map(str, mixed))} bytes," if mixed else ","))
print(("   not entirely), " if mixed else "   ")
      + "and a confident wrong letter is what puts the surprisal above ln 4.")
readers = [(r["layer"], r["head"]) for r in record[FAR]["named"]["readers"]]
print(f"   The record named {' and '.join(name(r) for r in readers)} as readers at {FAR} bytes, from attention alone; "
      f"knocked out, {'only ' + name(carrier) if carrier in readers else name(carrier) + ', not named,'} matters.")
print()

# ---- 2. the route: where the carrying head looks, and who puts the tag there
q = {s: documents[s].query for s in seps}
A = {s: mean_attention(model, probes[s].x) for s in (FAR, NEAR)}         # (layers, heads, from, to)
L, H = carrier
looks = {s: top_keys(A[s], L, H, q[s], k=2) for s in (FAR, NEAR)}       # where the carrier looks
slot = looks[FAR][0][0]                                    # the byte it looks at most
mass = A[FAR][:L, :, slot, TAG]                            # from that byte, every lower head's attention to the tag
copier = divmod(int(mass.flatten().argmax()), heads)       # the lower head that looks at the tag most from there
elsewhere = max((p for p in range(TAG + 1, q[FAR]) if p != slot),     # the copier's next favourite byte for the tag
                key=lambda p: float(A[FAR][copier][p, TAG]))
marks = {TAG: "tag", slot: str(slot), looks[FAR][1][0]: str(looks[FAR][1][0])}
print(f"2. The route, from attention averaged over the documents (bytes 0 to 43 of the document above)")
print(("      " + "".join(f"{p:<10d}" for p in range(0, 44, 10))).rstrip())
print("      " + text[:44])
print("      " + "".join("^" if p in marks else " " for p in range(44)).rstrip())
label_line = [" "] * 50
for p, word in marks.items():
    label_line[p:p + len(word)] = word
print("      " + "".join(label_line).rstrip())
for s in (FAR, NEAR):
    seen = ", ".join(f"byte {p} {documents[s].texts[0][p]!r} {m:.3f}" for p, m in looks[s])
    print(f"   {name(carrier)} at the byte before the answer, {s} bytes: {seen}")
print(f"   {name(carrier)}'s attention on the tag itself (byte {TAG}), from the byte before the answer, "
      f"at {FAR} bytes: {float(A[FAR][L, H, q[FAR], TAG]):.6f} on average.")
print(f"   The same at {NEAR} bytes: {float(A[NEAR][L, H, q[NEAR], TAG]):.6f}.")
print(f"   At byte {slot}, the head in a layer below {name(carrier)} that looks most at the tag: {name(copier)}, "
      f"{float(mass[copier]):.3f} of its attention")
at_slot = probes[FAR].sweep(at=slot)               # every head knocked out alone at the byte the route passes
print(f"   Each head knocked out alone at byte {slot} instead of at the byte before the answer: surprisal at the "
      f"answer, nats")
print(" " * 32 + "".join(f"{f'H{h}':>8s}" for h in range(heads)))
print(f"   {FAR} bytes, knocked out at byte {slot} (baseline {probes[FAR].surprisal():.4f})")
for layer in range(layers):
    print(f"      L{layer}".ljust(32) + "".join(f"{at_slot[layer, h]:8.4f}" for h in range(heads)))
slot_top = max(at_slot, key=at_slot.get)
slot_rise = max(abs(v - probes[FAR].surprisal()) for k, v in at_slot.items() if k != slot_top)
slot_alone = slot_rise < 0.1 * (at_slot[slot_top] - probes[FAR].surprisal())
print(f"   Knocked out at byte {slot}, {'only ' if slot_alone else ''}{name(slot_top)} "
      f"{'matters' if slot_alone else 'matters most'}"
      + (", the head that looks most at the tag from there" if slot_top == copier else "")
      + "; every other head")
print(f"   stays within {up(slot_rise)} of the baseline.")
hop = {FAR: (at_slot[copier], probes[FAR].surprisal(copier, at=elsewhere)),
       NEAR: (probes[NEAR].surprisal(copier, at=slot), probes[NEAR].surprisal(copier, at=elsewhere))}
worse = [f"{s} bytes" for s in (FAR, NEAR) if hop[s][0] > GUESSING]
print(f"   {name(copier)} knocked out at byte {slot}: {hop[FAR][0]:.4f} at {FAR} bytes, {hop[NEAR][0]:.4f} at {NEAR}"
      + (f" (worse than guessing at {' and '.join(worse)})." if worse else "."))
print(f"   {name(copier)} knocked out at byte {elsewhere}, where it also looks at the tag "
      f"({float(A[FAR][copier][elsewhere, TAG]):.3f}): {hop[FAR][1]:.4f} and {hop[NEAR][1]:.4f}.")
print(f"   So at {FAR} bytes the tag takes two attention hops: {name(copier)} copies it into byte {slot}, the "
      f"{text[slot]} of {text[slot - 1:slot + 3]}, and {name(carrier)}")
print(f"   attends to byte {slot} from the byte before the answer. Part 3 tests how much of the tag byte {slot} "
      f"carries at each")
print(f"   distance, and part 4 what {name(carrier)} reads there.")
print(f"   The record's files hold no knock-outs at byte {slot} or {elsewhere}, so these rows are not checked against "
      f"anything.")
print()

# ---- 3. the swap: give each document what a head writes in a document with another tag
same_prefix = all(len({doc["tokens"][:slot + 1] for doc in corpus if doc["tag"] == tag}) == 1 for tag in "ABCD")


def tag_spread(at):
    """{head: how far apart the four tags' average outputs of that head lie at byte `at`}, at 235 bytes."""
    outs, groups = probes[FAR].outputs(at), list(documents[FAR].by_tag().values())
    spread = {}
    for layer, out in outs.items():
        for head in range(heads):
            means = torch.stack([out[idx, head].mean(dim=0) for idx in groups])
            spread[layer, head] = float(torch.cdist(means, means).max())
    return spread


# A control is the head, other than the one under test, whose output at the same byte differs most from tag to tag,
# among the heads whose output there can still reach the answer (below the reader's layer, at byte 12).
spread = {slot: tag_spread(slot), q[FAR]: tag_spread(q[FAR])}
controls = (max((h for h in spread[slot] if h != copier and h[0] < L), key=spread[slot].get),
            max((h for h in spread[q[FAR]] if h != carrier), key=spread[q[FAR]].get))
rows = [("first hop", copier, slot), ("reader", carrier, None), ("control", controls[0], slot),
        ("control", controls[1], None)]


print("3. The swap. A knock-out shows the answer needs a head; it cannot show what the head carries. Here each "
      "document")
print("   gets, at one byte, what the same head writes there in a held-out document with another tag. This is")
print("   interchange patching (resample ablation with a chosen donor).")
print(f"   Bytes 0 to {slot} are the same in every document with the same tag (all {len(corpus)} checked: "
      f"{same_prefix}), so at byte {slot}")
print("   the swap writes exactly the other tag's value. There are twelve ordered pairs of tags (A given B's, A given")
print("   C's, ..., D given C's); three donor rules give them all: the next letter, the previous one, two letters on.")
print("   Columns: the share of documents whose most likely answer is the donor's letter, in the pair of tags where")
print("   it is lowest, in the median pair, in the highest, and over the documents of all pairs pooled.")
print(" " * 46 + f"{'lowest':>8s}{'median':>8s}{'highest':>8s}{'pooled':>8s}")
partial, stats = [], {}
for role, head, at in rows:
    where = f"at byte {at}" if at is not None else "before the answer"
    for s in seps:
        pairs = twelve_pairs(s, lambda donors: probes[s].log_probs(head, at=at, donors=donors))
        stats[role, head, s] = spread_of(pairs)
        for (own, given), v in sorted(pairs.items()) if role != "control" else ():
            if sum(hit for hit, _ in v) < len(v):
                rest = Counter(a for hit, a in v if not hit).most_common()
                partial.append(f"{role} {name(head)} at {s} bytes, {own} given {given}'s: {sum(hit for hit, _ in v)} "
                               f"of {len(v)} answer {given.lower()}, the rest " + ", ".join(f"{a} {n}" for a, n in rest))
        print(f"   {role:9s} {name(head)} {where:18s}{s:>4d} bytes"
              + "".join(f"{v:8.3f}" for v in stats[role, head, s]))
tested = [v for (role, _, _), v in stats.items() if role != "control"]
held = [v for (role, _, _), v in stats.items() if role == "control"]
follows = all(median >= 0.9 for _, median, _, _ in tested)
ignored = all(highest <= 0.05 for _, _, highest, _ in held)
print("   A control is the head whose output at the same byte differs most from tag to tag, after the head under test. "
      "At")
print(f"   {FAR} bytes the four tags' average outputs lie up to {spread[slot][controls[0]]:.3f} apart for "
      f"{name(controls[0])} at byte {slot} ({spread[slot][copier]:.3f} for {name(copier)}) and up to")
print(f"   {spread[q[FAR]][controls[1]]:.3f} for {name(controls[1])} before the answer "
      f"({spread[q[FAR]][carrier]:.3f} for {name(carrier)}). At byte {slot} the control comes from the layers below "
      f"{name(carrier)}'s:")
print(f"   layer {L} is the last, so what its heads write at byte {slot} cannot reach the answer." if L == layers - 1
      else f"   the reader in layer {L} cannot see what its own layer writes at byte {slot}.")
if follows and ignored:
    print(f"   So {name(copier)} and {name(carrier)} carry the tag's value, which a knock-out cannot show: given another "
          f"tag's value, the model")
    print(f"   answers with that tag's letter on at least {min(v[1] for v in tested):.3f} of the documents in the median "
          f"pair at every distance and on at")
    print(f"   least {min(v[3] for v in tested):.3f} of all pairs pooled, while the same swap on a control does so on "
          f"at most {max(v[2] for v in held):.3f} in any pair.")
else:
    print("   The answer does not follow every swap the rows above make; read the rows, not a summary.")
if partial:
    print("   Not every pair follows fully:")
    for line in partial:
        print(f"     {line}")
print("   The result files under binding_backbone/record/ hold no swaps, so nothing here checks these rows against a")
print("   stored number.")
print()

# ---- 4. what the reading head reads at byte 12: only the value it computes there changes
lower = f"layers 0 to {L - 1}" if L > 1 else "layer 0"
below = [(m, h) for m in range(L) for h in range(heads)]              # every attention head below the reader's layer
patches = ([(f"{name(copier)}'s own write", {"heads": [copier]})]
           + [(f"the MLP of layer {m} alone", {"mlps": [m]}) for m in range(L)]
           + [(f"the MLPs of {lower} together", {"mlps": list(range(L))}),
              (f"every attention head of {lower} together", {"heads": below}),
              (f"the whole residual stream at byte {slot}", {"residual": True})])
read_pairs = {(label, s): twelve_pairs(s, lambda donors: probes[s].path_patch(carrier, slot, donors, **kw))
              for label, kw in patches for s in (FAR, NEAR)}
read = {key: spread_of(pairs) for key, pairs in read_pairs.items()}
print(f"4. What the reading head reads at byte {slot}. Part 3's swap of {name(copier)} changes everything computed "
      f"from what it writes")
print(f"   at byte {slot}. Here one thing changes: the value {name(carrier)} computes at byte {slot} from the residual "
      f"stream there (the")
print(f"   embedding of byte {slot} plus everything the layers below {name(carrier)}'s wrote at byte {slot}). "
      f"{name(carrier)}'s attention and every")
print("   other head stay as they are. Each row computes that value from the document's own residual stream plus, for "
      "the")
print("   parts listed, their write in the donor document minus their write in this one; the last row computes it "
      "from")
print("   the donor's whole residual stream. This is path patching. Donors and columns as in part 3: the share of")
print("   documents whose most likely answer is the donor's letter, over the twelve ordered pairs of tags.")
print((" " * 49 + f"{f'{FAR} bytes':^32s}{f'{NEAR} bytes':^32s}").rstrip())
print(" " * 49 + f"{'lowest':>8s}{'median':>8s}{'highest':>8s}{'pooled':>8s}" * 2)
for label, _ in patches:
    print(f"   {label:46s}" + "".join(f"{v:8.3f}" for s in (FAR, NEAR) for v in read[label, s]))
direct, mlps_all, heads_all, whole = (patches[0][0], patches[L + 1][0], patches[L + 2][0], patches[L + 3][0])


def two_hops(s):
    """The first head's swap moves the answer; its own write handed to the reader does not, in any pair of tags, and
    neither do the writes of every attention head below the reader; the MLPs' writes together do, in every pair."""
    return (stats["first hop", copier, s][1] >= 0.9 and read[direct, s][2] <= 0.05 and read[heads_all, s][2] <= 0.05
            and read[mlps_all, s][0] >= 0.9 and read[whole, s][0] >= 0.9)


if two_hops(FAR):
    print(f"   So at {FAR} bytes the tag takes two attention hops with the MLPs at byte {slot} between them: "
          f"{name(copier)} copies it")
    print(f"   into byte {slot}, the MLPs there re-code what {name(copier)} wrote, and {name(carrier)} picks up their "
          f"writes from the byte before")
    print(f"   the answer. Swapping what {name(copier)} writes moves the answer (part 3), but handing {name(carrier)} "
          f"only {name(copier)}'s write")
    print(f"   from the donor gives the donor's letter on at most {read[direct, FAR][2]:.3f} of the documents in any pair "
          f"of tags, and the MLPs'")
    print(f"   writes together on at least {read[mlps_all, FAR][0]:.3f} in every pair."
          + (f" The same holds at {NEAR} bytes." if two_hops(NEAR) else ""))
else:
    print("   These rows do not fit one route; read the rows, not a summary.")
print("   Which single MLP's write is enough depends on the pair of tags. The pairs in which one MLP's write alone "
      "gives")
print("   the donor's letter in at least one document (documents that do / documents in the pair):")
for m in range(L):
    label = patches[1 + m][0]
    for s in (FAR, NEAR):
        print(f"     {label if s == FAR else '':28s}{s:>4d} bytes: {moved(read_pairs[label, s])}")
print("   The result files under binding_backbone/record/ hold no path patches, so nothing here checks these rows")
print("   against a stored number.")
print()

# ---- 5. the rename: the byte the reading head reads, changed in every document
was = {documents[s].texts[i][slot] for s in (FAR, NEAR) for i in range(len(documents[s]))}
new, digit = chr(ord(text[slot]) + 1), "9"
capitals = sorted(documents[FAR].by_tag())                 # the letters a tag can be
renamed, answers = {}, {}
for s in (FAR, NEAR):
    d = documents[s]
    for ch in (new, digit, *capitals):
        ids = d.ids.clone()
        ids[:, slot] = ord(ch)
        with torch.no_grad():
            said = model(ids[:, : d.query + 1])[0][:, -1].argmax(dim=-1)
        answers[s, ch] = said
        if ch == new:
            A_new = mean_attention(model, ids[:, : d.query + 1])
            renamed[s, ch] = (float((said == d.answers).double().mean()), top_keys(A_new, L, H, q[s], k=1)[0],
                              float(A_new[L, H, q[s], slot]), ids)


def still_right(s, ch):
    return float((answers[s, ch] == documents[s].answers).double().mean())


def echo(s, ch):
    """Among the documents whose tag is not `ch`: the share that answer with `ch` in lower case."""
    others = torch.tensor([tag != ch for tag in documents[s].tags])
    return float((answers[s, ch][others] == ord(ch.lower())).double().mean())


def given(s, ch):
    """The answers the model gives most often, with the number of documents."""
    if still_right(s, ch) == 1.0:
        return "the document's own"
    return ", ".join(f"{chr(a)} {n}" for a, n in Counter(answers[s, ch].tolist()).most_common(3))


print(f"5. The rename. Byte {slot}, the {text[slot]} of {text[slot - 1:slot + 3]}, becomes {new!r} in every held-out "
      f"document at {FAR} and {NEAR} bytes;")
print("   nothing else changes and nothing is knocked out.")
for s in (FAR, NEAR):
    right, (p, m), left, _ids = renamed[s, new]
    print(f"   {s} bytes: right on {right:.3f} of the documents; {name(carrier)}, from the byte before the answer, "
          f"puts {m:.3f} of its")
    print(f"      attention on byte {p} {documents[s].texts[0][p]!r} and {left:.3f} on byte {slot} {new!r}")
moved = {renamed[s, new][1][0] for s in (FAR, NEAR)}
if all(renamed[s, new][0] >= 0.99 for s in (FAR, NEAR)) and len(moved) == 1 and slot not in moved and was == {text[slot]}:
    p = moved.pop()
    before = {s: probes[s].surprisal(copier, at=p) for s in (FAR, NEAR)}
    after = {s: KnockOuts(model, renamed[s, new][3], documents[s].query) for s in (FAR, NEAR)}
    there = {s: after[s].surprisal(copier, at=p) for s in (FAR, NEAR)}
    here = {s: after[s].surprisal(copier, at=slot) for s in (FAR, NEAR)}
    plain = {s: after[s].surprisal() for s in (FAR, NEAR)}
    print(f"   After the rename, with nothing knocked out, the surprisal at the answer is {plain[FAR]:.4f} at {FAR} bytes "
          f"and {plain[NEAR]:.4f} at {NEAR}.")
    print(f"   {name(copier)} knocked out at byte {p}: {before[FAR]:.4f} and {before[NEAR]:.4f} before the rename, "
          f"{there[FAR]:.4f} and {there[NEAR]:.4f} after it;")
    print(f"      knocked out at byte {slot} after the rename: {here[FAR]:.4f} and {here[NEAR]:.4f}.")
    took_over = all(there[s] > GUESSING and before[s] < probes[s].surprisal() + 0.01 and abs(here[s] - plain[s]) < 0.01
                    for s in (FAR, NEAR))
    print(textwrap.fill(
        f"So the answer does not need byte {slot} to be {text[slot]!r}: renamed to {new!r}, {name(carrier)} attends to "
        f"byte {p}, the {text[p]} of {text[p - 1:p + 3]}, and the answer stays right."
        + (f" The copy at byte {p} has taken over: {name(copier)} is now needed there and no longer at byte {slot}."
           if took_over else ""), width=113, initial_indent="   ", subsequent_indent="   "))
else:
    print("   These rows do not fit one sentence; read the rows.")
print(f"   Not every byte will do. Byte {slot} renamed to each letter a tag can be, and to a digit. Columns: the share "
      f"of")
print("   documents still right; for a capital, the share of the documents with another tag that answer with that")
print("   capital's own letter in lower case (echo); and the answers given most often, with the number of documents.")
print(" " * 16 + f"{f'{FAR} bytes':<44s}{f'{NEAR} bytes'}")
print(f"   {f'byte {slot}':13s}" + (f"{'right':>5s}{'echo':>8s}   {'answers given':28s}" * 2).rstrip())
for ch in (*capitals, digit):
    cells = ""
    for s in (FAR, NEAR):
        cells += f"{still_right(s, ch):5.3f}" + (f"{echo(s, ch):8.3f}" if ch in capitals else " " * 8)
        cells += f"   {given(s, ch):28s}"
    print(f"   {ch!r:13s}{cells}".rstrip())
echoes = {ch: [echo(s, ch) for s in (FAR, NEAR)] for ch in capitals}
wins = [ch for ch in capitals if min(echoes[ch]) >= 0.9]
loses = [ch for ch in capitals if max(echoes[ch]) <= 0.1]
partly = [ch for ch in capitals if ch not in wins and ch not in loses]
most = {s: Counter(answers[s, digit].tolist()).most_common(1)[0] for s in (FAR, NEAR)}     # (byte, documents)
one_letter = (most[FAR][0] == most[NEAR][0] and all(most[s][1] >= 0.9 * len(documents[s]) for s in (FAR, NEAR)))
if wins and all(statistics.median(echoes[ch][i] for ch in capitals) >= 0.5 for i in range(2)):
    clauses = ([f"{' and '.join(loses)} there changes nothing"] if loses else []) \
        + ([f"{' and '.join(partly)} is echoed by {min(min(echoes[ch]) for ch in partly):.3f} to "
            f"{max(max(echoes[ch]) for ch in partly):.3f} of them"] if partly else []) \
        + ([f"the digit {digit} makes {chr(most[FAR][0])} the answer of nearly every document"] if one_letter else [])
    said = (f"So what byte {slot} holds can win over the tag copied into it: with {' or '.join(wins)} there, at least "
            f"{min(min(echoes[ch]) for ch in wins):.3f} of the documents with another tag answer with that letter.")
    if clauses:
        said += (" It is not a plain echo of the byte: " + ", ".join(clauses[:-1])
                 + (", and " if len(clauses) > 1 else "") + clauses[-1] + ".")
    print(textwrap.fill(said, width=113, initial_indent="   ", subsequent_indent="   "))
else:
    print("   These rows do not fit one sentence; read the rows.")
print("   The result files under binding_backbone/record/ hold no renamed documents, so nothing here checks these rows")
print("   against a stored number.")
print()

# ---- 6. the shift: every document moved k bytes later in the model's window
window = model.config["seq_len"]
MOVES = [(NEAR, 1), (NEAR, window - 1 - q[NEAR]), (FAR, window - 1 - q[FAR])]     # the last two: the longest that fit


def necessary(probe, costs):
    """The heads whose knock-out alone costs at least half of what the model has learned (ln 4 minus the baseline)."""
    baseline = probe.surprisal()
    return [head for head, s in costs.items() if s - baseline >= 0.5 * (GUESSING - baseline)]


def right_on(d):
    """The share of the documents `d` whose most likely next byte, read up to the byte before the answer, is right."""
    with torch.no_grad():
        said = model(d.ids[:, : d.query + 1])[0][:, -1].argmax(dim=-1)
    return float((said == d.answers).double().mean())


print("6. The shift. Every document above starts at byte 0 of what the model reads. In training it could start")
print("   anywhere: the corpus was read as one stream, its documents joined by a blank line, in windows of "
      f"{window} bytes.")
print("   Here every held-out document is moved k bytes later, by putting in front of it the end of the five held-out")
print("   documents that follow it, joined the same way; it is cut after its answer. The tag is then at byte "
      f"{TAG} + k and")
print(f"   byte {slot} at {slot} + k. Columns: the share of documents right; the baseline; {name(carrier)} knocked out "
      f"alone; the heads")
print("   whose knock-out alone costs at least half of ln 4 minus the baseline; " + name(carrier) + "'s attention, from "
      "the byte before")
print(f"   the answer, on byte {slot} + k; and the share right with k spaces in front instead, which training never "
      f"showed.")
print(" " * 22 + f"{'right':>7s}{'baseline':>10s}{f'{name(carrier)} out':>10s}   {'necessary alone':17s}"
      f"{f'on {slot} + k':>9s}{'right, spaces':>15s}")
shift_rows = []
for s, k in [(NEAR, 0), (FAR, 0)] + MOVES:
    d = documents[s].shifted(k)
    probe = probes[s] if k == 0 else KnockOuts(model, d.ids, d.query)
    costs = sweep[s] if k == 0 else probe.sweep()
    looks_at = float(mean_attention(model, probe.x)[L, H, d.query, slot + k]) if k else float(A[s][L, H, q[s], slot])
    behind_spaces = right_on(documents[s].shifted(k, fill="spaces")) if k else None
    shift_rows.append((s, k, right_on(d), necessary(probe, costs), looks_at, behind_spaces))
    print(f"   {f'{s} bytes, k = {k}':19s}{shift_rows[-1][2]:7.3f}{probe.surprisal():10.4f}{costs[carrier]:10.4f}   "
          f"{' '.join(name(h) for h in shift_rows[-1][3]) or 'none':17s}{looks_at:9.3f}"
          + (f"{behind_spaces:15.3f}" if k else ""))
longest = {s: max(k for s_, k in MOVES if s_ == s) for s in (FAR, NEAR)}
print(f"   k = {longest[NEAR]} at {NEAR} bytes and k = {longest[FAR]} at {FAR} are the longest moves that fit the "
      f"{window} bytes.")
if all(right >= 0.99 and heads_ == [carrier] for _, _, right, heads_, _, _ in shift_rows):
    behind = [r[5] for r in shift_rows if r[1]]
    print(f"   So at these moves the route follows the document, not the place in the window: the model is right on at "
          f"least")
    print(f"   {min(r[2] for r in shift_rows):.3f} of the documents, {name(carrier)} is the one head necessary alone, and "
          f"it looks at byte {slot} + k (at least")
    print(f"   {min(r[4] for r in shift_rows):.3f} of its attention)."
          + (f" Behind spaces the same documents are right on as few as {min(behind):.3f}, so what stands in front"
             if min(behind) < 0.9 else ""))
    if min(behind) < 0.9:
        print("   of a document matters to this model, and not only the document.")
else:
    print("   These rows do not fit one sentence; read the rows.")
print("   The result files under binding_backbone/record/ hold no moved documents, so nothing here checks these rows")
print("   against a stored number.")
print()

# ---- 7. the same task in a model trained on one separation only
this_row, other_row = model_row(), model_row(OTHER)
model_one, _, documents_one = load(OTHER)
one = read_gap(model_one, documents_one[NEAR])               # every head alone, and where each looks
on_tag = float(A[NEAR][L, H, q[NEAR], TAG])                  # the head of parts 1 to 6: its attention on the tag


def trained(row):
    t = row["training"]
    return f"{t['trained_on_documents']:,} documents, {t['steps']:,} steps"


def distances(row):
    gaps = row["gaps"]
    return f"{gaps[0]} bytes only" if len(gaps) == 1 else ", ".join(map(str, gaps[:-1])) + f" and {gaps[-1]} bytes"


print(f"7. Another recipe. The model above was trained on documents of five separations. `{OTHER}`, also inside")
print(f"   the package, learned the same task with the same seed from documents with always {NEAR} bytes between the")
print(f"   tag and the answer. Each of its heads knocked out alone at the byte before the answer, on the "
      f"{one['n_docs']} documents its")
print("   training run held out: surprisal at the answer, nats.")
print(f"   {OTHER} at {NEAR} bytes (baseline {one['baseline']:.4f})")
print(" " * 32 + "".join(f"{f'H{h}':>8s}" for h in range(heads)))
for layer in range(layers):
    print(f"      L{layer}".ljust(32) + "".join(f"{one['baseline'] + one['rise'][layer, h]:8.4f}" for h in range(heads)))
direct = one["necessary"][0] if len(one["necessary"]) == 1 else None
if (direct is not None and direct[0] == 0 and one["most"][direct][0] == TAG and L >= 2
        and one["tag"][direct] > 10 * on_tag):
    others = max(abs(v) for head, v in one["rise"].items() if head != direct)
    print(f"   Its answer needs {name(direct)}, a head of layer {direct[0]}: {one['baseline'] + one['rise'][direct]:.4f} "
          f"nats with it knocked out, every other head within")
    print(f"   {up(others)} of the baseline. From the byte before the answer {name(direct)} looks at the tag itself more "
          f"than at any")
    print(f"   other byte: {one['tag'][direct]:.3f} of its attention. The model above, read at the same {NEAR} bytes "
          f"(part 1), needs")
    print(f"   {name(carrier)}, a head of layer {L}, which puts {on_tag:.6f} of its attention on the tag and "
          f"{looks[NEAR][0][1]:.3f} on byte {looks[NEAR][0][0]}.")
    print("   So the same task at the same distance is done two ways: this model looks straight back at the tag, and the")
    print(f"   one above relays it through byte {slot}. The two were trained differently in more than one way: "
          f"{distances(other_row)}")
    print(f"   ({trained(other_row)}) against {distances(this_row)}")
    print(f"   ({trained(this_row)}). Nothing here says which of those differences decides the route.")
else:
    print("   These rows do not fit one sentence; read the rows.")
inside = models(in_package=True)
by_recipe = {}
for row in inside:
    need = row["claim"]["every_head_alone"][str(NEAR)]["necessary_alone"]
    by_recipe.setdefault(row["recipe"], []).append(f"{row['name']} {' and '.join(need) or 'none'}")
print(f"   The package's list of models, `models()`, names the heads necessary alone at {NEAR} bytes in each of the "
      f"{len(inside)} models")
print("   inside it:")
for found in by_recipe.values():
    print(f"     {', '.join(found)}")
print("   `python -m binding_backbone.contrast` measures all of them and checks that list.")
print()

# ---- 8. every knock-out the record's files hold for the model of parts 0 to 6, measured here and compared
verdicts = [same_corpus] + [probes[s].n_docs == record[s]["n_docs"] for s in (FAR, NEAR)]


def check(label, here, recorded):
    verdicts.append(agrees(here, recorded))
    print(f"     {label:47s}{here:8.4f}{recorded:9.4f}{here - recorded:+10.1e}")


def listed(group):
    return " + ".join(name(h) for h in group) if len(group) <= 3 else f"{len(group)} heads"


print("8. Against the record (binding_backbone/record/c235_s1337.json and c55_s1337.json; for part 7, "
      "a55_s1337.json)")
print(f"   {'':49s}{'here':>8s}{'record':>9s}{'gap':>10s}")
for s in (FAR, NEAR):
    iv = record[s]["interventions"]
    singles = {tuple(map(int, key.split(":"))): row["s"] for key, row in iv["members"].items()}
    others = {head: v for head, v in singles.items() if head != carrier}
    print(f"   {s} bytes")
    check("nothing knocked out", probes[s].surprisal(), record[s]["with"]["s"])
    check(f"{name(carrier)} alone, the head the sweep found", sweep[s][carrier], singles[carrier])
    if len(others) <= 2:
        for head, v in others.items():
            check(f"{name(head)} alone, the other named reader", sweep[s][head], v)
    for key, what in (("direct", "named as looking straight at the tag"), ("R", "the named readers"),
                      ("U", "every named head"), ("control", "the record's control")):
        if key in iv and not (key == "U" and iv["U"]["groups"] == iv["R"]["groups"]):
            group = heads_of(iv[key]["groups"])
            check(f"{what}: {listed(group)}", probes[s].surprisal(*group), iv[key]["s"])
    if len(others) > 2:
        ok = [agrees(sweep[s][head], v) for head, v in others.items()]
        verdicts.extend(ok)
        print(f"     each of the other {len(others)} named heads alone: {sum(ok)} of {len(ok)} agree, largest gap "
              f"{max(abs(sweep[s][head] - v) for head, v in others.items()):.1e}")
stored, compared = record_rows(OTHER, NEAR, one["probe"])
ok = [agrees(here, there) for _, here, there in compared]
verdicts.extend(ok + [stored["n_docs"] == one["n_docs"]])
print(f"   {OTHER}, {NEAR} bytes")
print(f"     every knock-out the file holds ({len(compared)}: nothing, each named head alone, each set): {sum(ok)} of "
      f"{len(ok)} agree,")
print(f"     largest gap {max(abs(here - there) for _, here, there in compared):.1e}")
full = probes[FAR].surprisal(carrier, shortcut=False)
verdicts.append(agrees(full, sweep[FAR][carrier]))
print(f"   The hooks recompute attention as the model does: largest difference "
      f"{max(probes[s].recompute_gap for s in seps):.1e} (the record's")
print(f"   faithfulness field: {record[FAR]['faithfulness']}). The sweep computes the byte before the answer alone; "
      f"rerunning the whole")
print(f"   model for {name(carrier)} moves its number by {full - sweep[FAR][carrier]:+.1e}.")
print("   A control is, for each layer of the named heads that has a head not named, the head there that the record")
print("   found paying the least attention to the tag and to the bytes holding its copies: knocking it out shows what")
print("   removing heads chosen to play no part does.")
print("   Parts 0 to 6 are one model, trained once with one seed, on one synthetic task, and part 7 is one more.")
print("   `python -m binding_backbone.contrast` reads all six models inside the package and checks all nine of the")
print("   record's result files.")
agree = all(verdicts)
print(f"every comparison with the record's files above holds (within 1e-5 nats, or 1e-5 relative above one nat): {agree}")
sys.exit(0 if agree else 1)

"""The contrast: one task, two training recipes, and which attention heads the answer needs in each.

    python -m binding_backbone.contrast

Every model of this release learned the same task: a tag, one of the letters A to D at byte 8 of a document, decides
the answer, the same letter in lower case, some bytes later. A "one-gap-55" model was trained on documents with
always 55 bytes between the tag and the answer; a "mix" model on documents with five distances, 23 to 235 bytes. Three
seeds of each recipe are inside the package. This script reads all six at the same 55 bytes, on the documents each
training run held out:

  1. the 24-head table of a one-gap model beside a mix model's: each head knocked out alone at the byte before the
     answer, and how much each head looks at the tag from there,
  2. the same for all six models, in one row per head the answer needs, and the mix models again at 235 bytes,
  3. every knock-out the research record stored for these models (nine files under `binding_backbone/record/`),
     measured here and compared.

A head is knocked out by replacing what it writes at one byte with its average over the documents (mean ablation).
B is what the model knows: ln 4, the surprisal of a guess among four letters, minus the model's surprisal at the
answer with nothing knocked out. The record's rule, fixed before these models were read: a head is necessary alone
when its knock-out costs at least half of B, and not necessary under 0.15 of B.

CPU is enough. `main()` returns 0 when every comparison of part 3 holds.
"""
import math
import sys

from binding_backbone.files import load, read_record
from binding_backbone.heads import KnockOuts, mean_attention
from binding_backbone.registry import models

GUESSING = math.log(4)
NECESSARY, NOT_NECESSARY = 0.5, 0.15          # shares of B: the record's thresholds
NEAR, FAR = 55, 235
PAIR = ("one-gap-55/1337", "mix/1337")        # the two models whose 24-head tables part 1 prints
SETS = (("direct", "the head named as looking at the tag"), ("R", "the named readers together"),
        ("U", "every named head together"), ("control", "the control"),
        ("control_direct", "the one-head control of the direct head"),
        ("control_R", "the one-head control of the readers"), ("control_U", "the one-head control of all named"))


def name(head):
    return f"L{head[0]}H{head[1]}"


def agrees(here, recorded):
    """Within 1e-5 of the record's number, relative (or 1e-5 nats for a number below 1)."""
    return abs(here - recorded) <= 1e-5 * max(1.0, abs(recorded))


def read_gap(model, d):
    """Every head knocked out alone at the byte before the answer of the documents `d`, and where the heads look
    from there. A dict: `baseline` (surprisal with nothing knocked out), `B`, `rise` {(layer, head): nats above the
    baseline}, `tag` {(layer, head): attention on the tag}, `most` {(layer, head): (byte, attention)} the byte each
    head attends to most, `necessary` and `partial` (lists of heads, by the record's thresholds), `learned`
    (B at least half of ln 4: a model that has not learned the link is not classed) and `probe`."""
    probe = KnockOuts(model, d.ids, d.query)
    baseline = probe.surprisal()
    B = GUESSING - baseline
    rise = {head: s - baseline for head, s in probe.sweep().items()}
    A = mean_attention(model, probe.x)[:, :, d.query, : d.query + 1]         # (layers, heads, key position)
    tag = {head: float(A[head[0], head[1], d.tag_pos]) for head in rise}
    most = {head: (int(A[head[0], head[1]].argmax()), float(A[head[0], head[1]].max())) for head in rise}
    learned = B >= 0.5 * GUESSING
    necessary = [h for h, r in rise.items() if learned and r >= NECESSARY * B]
    partial = [h for h, r in rise.items() if learned and NOT_NECESSARY * B <= r < NECESSARY * B]
    return {"n_docs": len(d), "baseline": baseline, "B": B, "rise": rise, "tag": tag, "most": most,
            "necessary": necessary, "partial": partial, "learned": learned, "probe": probe}


def read_models(names=None, gaps=(NEAR, FAR), device="cpu"):
    """{model name: {gap: read_gap(...)}} for the models inside the package (or `names`), at each of `gaps` the
    model's corpus holds. The documents are the ones each model's training run held out."""
    out = {}
    for row in models(in_package=True):
        if names is not None and row["name"] not in names:
            continue
        model, _, documents = load(row["name"], device=device)
        out[row["name"]] = {gap: dict(read_gap(model, documents[gap]), documents=documents[gap])
                            for gap in gaps if gap in documents}
    return out


def what_byte(d, position):
    """A short description of one byte of the documents `d`."""
    if position == d.tag_pos:
        return "the tag"
    seen = {text[position] for text in d.texts}
    return repr(seen.pop()) if len(seen) == 1 else "filler"


def record_rows(model_name, separation, probe):
    """[(what was knocked out, surprisal here, surprisal in the record's file)] for every knock-out the record's
    file of this model at this separation holds: nothing, each named head alone, and each set."""
    record = read_record(separation, model_name)
    iv = record["interventions"]
    rows = [("nothing", probe.surprisal(), record["with"]["s"])]
    for key, row in iv["members"].items():
        head = tuple(int(v) for v in key.split(":"))
        rows.append((f"{name(head)} alone", probe.surprisal(head), row["s"]))
    for key, _ in SETS:
        if key in iv:
            group = [(int(layer), head) for layer, heads in iv[key]["groups"].items() for head in heads]
            rows.append((key, probe.surprisal(*group), iv[key]["s"]))
    return record, rows


def _table(read, value, width=8, digits=4):
    """The lines of one 24-head table: a header row, then one row per layer."""
    heads = sorted(read[value])
    layers, per_layer = sorted({l for l, _ in heads}), sorted({h for _, h in heads})
    lines = ["      " + "".join(f"{f'H{h}':>{width}s}" for h in per_layer)]
    for layer in layers:
        lines.append(f"  L{layer}  " + "".join(f"{read[value][layer, h]:{width}.{digits}f}" for h in per_layer))
    return lines


def _side_by_side(left, right, wide=62):
    return [f"   {a.ljust(wide)}{b}".rstrip() for a, b in zip(left, right)]


def main(argv=None, out=print, reads=None):
    """Print the three parts and return 0 when every comparison with the record's files holds, 1 when one does not.
    `out` takes each line; `reads` is what `read_models()` returned, when the caller already has it."""
    reads = read_models() if reads is None else reads
    one, mix = (reads[n][NEAR] for n in PAIR)
    rows = {r["name"]: r for r in models(in_package=True)}

    out(f"1. One task, two training recipes, both read {NEAR} bytes after the tag")
    out("   Each head knocked out alone at the byte before the answer: the rise in surprisal at the answer, nats.")
    out(f"   {PAIR[0]}: trained on {NEAR} bytes only. {PAIR[1]}: trained on "
        + ", ".join(str(g) for g in rows[PAIR[1]]["gaps"][:-1]) + f" and {rows[PAIR[1]]['gaps'][-1]} bytes.")
    heading = [f"{n} ({r['n_docs']} documents, baseline {r['baseline']:.4f}, B {r['B']:.4f})"
               for n, r in zip(PAIR, (one, mix))]
    for line in _side_by_side([heading[0]] + _table(one, "rise"), [heading[1]] + _table(mix, "rise")):
        out(line)
    out("   The same heads' attention on the tag (byte 8), from the byte before the answer, averaged over the documents:")
    for line in _side_by_side(_table(one, "tag"), _table(mix, "tag")):
        out(line)
    out("")

    out(f"2. Three seeds of each recipe. A head is necessary alone when its knock-out costs at least {NECESSARY} of B.")
    out("   Columns: the rise in surprisal with that head knocked out (nats), that rise as a share of B, the head's")
    out("   attention on the tag from the byte before the answer, and the byte it attends to most from there.")
    out(f"   {'':17s}{'documents':>10s}{'baseline':>10s}{'B':>8s}   {'head':6s}{'rise':>8s}{'of B':>7s}{'on the tag':>12s}"
        f"   looks most at")
    claims_hold = True
    for gap in (NEAR, FAR):
        out(f"   at {gap} bytes")
        for model_name, by_gap in reads.items():
            if gap not in by_gap:
                continue
            r = by_gap[gap]
            lead = f"   {model_name:17s}{r['n_docs']:10d}{r['baseline']:10.4f}{r['B']:8.4f}   "
            listed = [(h, "") for h in r["necessary"]] + [(h, "  (partial)") for h in r["partial"]]
            if not listed:
                out(lead + ("no head is necessary alone" if r["learned"] else "has not learned the link"))
            for i, (head, note) in enumerate(listed):
                position, mass = r["most"][head]
                out((lead if i == 0 else " " * len(lead))
                    + f"{name(head):6s}{r['rise'][head]:8.4f}{r['rise'][head] / r['B']:7.2f}{r['tag'][head]:12.4f}"
                    + f"   byte {position} ({what_byte(r['documents'], position)}) {mass:.3f}{note}")
            claim = rows[model_name]["claim"]["every_head_alone"][str(gap)]
            claims_hold &= (claim["necessary_alone"] == [name(h) for h in r["necessary"]]
                            and claim["partial"] == [name(h) for h in r["partial"]])
    out(f"   The package's list of models (`models()`) names the same heads for every row above: {claims_hold}")
    near = {n: by_gap[NEAR] for n, by_gap in reads.items()}
    ones = {n: r for n, r in near.items() if rows[n]["recipe"] == "one-gap-55"}
    mixes = {n: r for n, r in near.items() if rows[n]["recipe"] == "mix"}
    one_heads = [(r, h) for r in ones.values() for h in r["necessary"]]
    mix_heads = [(r, h) for r in mixes.values() for h in r["necessary"]]
    tag_pos = one["documents"].tag_pos
    split = (bool(one_heads) and bool(mix_heads) and all(r["necessary"] for r in ones.values())
             and all(len(r["necessary"]) == 1 for r in mixes.values())
             and all(h[0] == 0 and r["most"][h][0] == tag_pos for r, h in one_heads)
             and all(h[0] >= 2 and r["most"][h][0] > tag_pos for r, h in mix_heads)
             and min(r["tag"][h] for r, h in one_heads) > 10 * max(r["tag"][h] for r, h in mix_heads))
    if split:
        low, high = min(r["tag"][h] for r, h in one_heads), max(r["tag"][h] for r, h in one_heads)
        two = [n for n, r in ones.items() if len(r["necessary"]) > 1]
        after = sorted({r["most"][h][0] for r, h in mix_heads})
        out(f"   So at the same {NEAR} bytes the two recipes need different heads. Every one-gap model needs a head of "
            f"layer 0")
        out(f"   that looks at the tag itself more than at any other byte ({low:.3f} to {high:.3f} of its attention)"
            + (f"; {', '.join(two)}" if two else "."))
        if two:
            out(f"   needs {len(ones[two[0]]['necessary'])} such heads, each of them alone.")
        out(f"   Every mix model needs one head of layer 2 or 3 that puts at most "
            f"{max(r['tag'][h] for r, h in mix_heads):.4f} of its attention on the tag;")
        out(f"   it looks most at a byte after the tag (byte {', '.join(map(str, after[:-1]))} or {after[-1]}, by seed)."
            if len(after) > 1 else f"   it looks most at byte {after[0]}, after the tag.")
    else:
        out("   These rows do not fit one sentence; read the rows.")
    out("")

    out("3. Against the record: every knock-out its nine result files hold for these models, measured here")
    out(f"   {'':17s}{'file':>18s}{'documents':>11s}{'knock-outs':>12s}{'largest gap':>13s}   agree")
    verdicts = [claims_hold]
    for model_name, by_gap in reads.items():
        for gap in sorted(int(k) for k in rows[model_name]["record"]):
            r = by_gap[gap]
            record, compared = record_rows(model_name, gap, r["probe"])
            same_documents = record["n_docs"] == r["n_docs"]
            ok = same_documents and all(agrees(here, stored) for _, here, stored in compared)
            verdicts.append(ok)
            file_name = rows[model_name]["record"][str(gap)].split("/")[-1]
            out(f"   {model_name:17s}{file_name:>18s}{r['n_docs']:11d}{len(compared):12d}"
                f"{max(abs(here - stored) for _, here, stored in compared):13.1e}   {ok}")
    out("   A knock-out here is nothing knocked out, each head the file knocked out alone, or one of its sets of heads.")
    agree = all(verdicts)
    out(f"every comparison with the record's files above holds (within 1e-5 nats, or 1e-5 relative above one nat): "
        f"{agree}")
    return 0 if agree else 1


if __name__ == "__main__":
    sys.exit(main())

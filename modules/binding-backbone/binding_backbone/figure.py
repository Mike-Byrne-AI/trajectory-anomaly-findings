"""The package's figure: two training recipes read at the same 55 bytes.

    python -m binding_backbone.figure          # draws binding_backbone/figure.svg again

Two 24-head tables as heat maps: each head knocked out alone at the byte before the answer, in a model trained on
one distance and in a model trained on five. Under each, the route the tag takes in that model. Every number drawn
is one that `python -m binding_backbone.contrast` prints, in the same digits. The SVG is written out here by hand,
so the package needs no plotting library; a test draws it again from the models and holds it to the file.
"""
import sys
from pathlib import Path

from binding_backbone.contrast import NEAR, PAIR, name, read_models
from binding_backbone.registry import models

PATH = Path(__file__).resolve().parent / "figure.svg"
WIDTH, HEIGHT = 880, 440
PANEL, CELL_W, CELL_H = 430, 58, 30
DARK = (8, 48, 107)                               # the colour of the largest rise; no rise is white
INK, RED, ORANGE, BLUE, GREY = "#222222", "#c0392b", "#e67e22", "#2980b9", "#ececec"


def _colour(share):
    return "#" + "".join(f"{round(255 + (c - 255) * share):02x}" for c in DARK)


def _text(x, y, words, size=11, anchor="start", weight="normal", fill=INK):
    words = words.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{fill}">{words}</text>')


def _arrow(x_from, x_to, y, lift, colour):
    """A curve from one byte of the strip to an earlier one, with a head at the earlier byte."""
    return (f'<path d="M {x_from:g} {y:g} Q {(x_from + x_to) / 2:g} {y - lift:g} {x_to:g} {y:g}" fill="none" '
            f'stroke="{colour}" stroke-width="1.8" marker-end="url(#head-{colour[1:]})"/>')


def _panel(x0, model_name, read, trained_on, top):
    """One model: its title, the 24 cells, and the route under them."""
    rise = {head: float(f"{v:.4f}") for head, v in read["rise"].items()}        # the digits the contrast prints
    out = [_text(x0, 28, f"{model_name}: trained on {trained_on}", size=14, weight="bold"),
           _text(x0, 46, f"{read['n_docs']} held-out documents at {NEAR} bytes, baseline {read['baseline']:.4f}, "
                         f"B {read['B']:.4f} nats")]
    gx, gy = x0 + 34, 70
    layers, heads = sorted({l for l, _ in rise}), sorted({h for _, h in rise})
    out += [_text(gx + CELL_W * (h + 0.5), gy - 6, f"H{h}", anchor="middle") for h in heads]
    out += [_text(x0 + 4, gy + CELL_H * (l + 0.5) + 4, f"L{l}") for l in layers]
    for (layer, head), value in sorted(rise.items()):
        share = min(1.0, max(0.0, value / top))
        x, y = gx + CELL_W * head, gy + CELL_H * layer
        needed = (layer, head) in read["necessary"]
        out.append(f'<rect x="{x + 1:g}" y="{y + 1:g}" width="{CELL_W - 2}" height="{CELL_H - 2}" '
                   f'fill="{_colour(share)}" stroke="{RED if needed else "#bbbbbb"}" '
                   f'stroke-width="{2.5 if needed else 0.5}"/>')
        out.append(_text(x + CELL_W / 2, y + CELL_H / 2 + 4, f"{value:.4f}", anchor="middle",
                         fill="#ffffff" if share > 0.55 else INK))
    # the route: the document's bytes 0 to the answer as a strip, and where the necessary head looks from the query
    d = read["documents"]
    sx, sy, per_byte = x0 + 8, 330, 380 / (d.query + 2)
    at = lambda byte: sx + per_byte * (byte + 0.5)
    out.append(f'<rect x="{sx:g}" y="{sy}" width="380" height="14" fill="{GREY}" stroke="#bbbbbb" stroke-width="0.5"/>')
    head = read["necessary"][0]
    byte, mass = read["most"][head]
    relay = byte != d.tag_pos                     # the head looks at a later byte, not at the tag
    marks = [(d.tag_pos, ORANGE, ("the tag", f"byte {d.tag_pos}"), "end" if relay else "middle")] \
        + ([(byte, BLUE, (f"byte {byte}", "a copy of the tag"), "start")] if relay else []) \
        + [(d.query, INK, (f"byte {d.query}", "before the answer"), "end")]
    for position, colour, lines, anchor in marks:                               # labels left of, right of or under a mark
        out.append(f'<rect x="{at(position) - 3:g}" y="{sy - 2}" width="6" height="18" fill="{colour}"/>')
        x = at(position) + {"end": 3, "start": -3, "middle": 0}[anchor]
        out += [_text(x, sy + 32 + 14 * i, line, anchor=anchor) for i, line in enumerate(lines)]
    out.append(_arrow(at(d.query), at(byte), sy - 4, 110, RED))
    if not relay:
        out += [_text(x0 + 198, 252, f"{name(head)}, in layer {head[0]}, looks from the byte before the answer",
                      anchor="middle"),
                _text(x0 + 198, 266, f"straight at the tag: {read['tag'][head]:.4f} of its attention", anchor="middle")]
    else:
        out.append(_arrow(at(byte), at(d.tag_pos), sy - 4, 26, BLUE))
        out += [_text(x0 + 198, 252, f"{name(head)}, in layer {head[0]}, looks from the byte before the answer",
                      anchor="middle"),
                _text(x0 + 198, 266, f"at byte {byte}: {mass:.3f} of its attention, and {read['tag'][head]:.4f} on "
                                     f"the tag", anchor="middle"),
                _text(at(byte) + 14, sy - 20, "a head of layer 0 copies the tag there", fill=BLUE)]
    return out


def svg(reads=None):
    """The figure as SVG text. `reads` is what `contrast.read_models()` returned, when the caller has it."""
    reads = read_models(names=PAIR, gaps=(NEAR,)) if reads is None else reads
    rows = {r["name"]: r for r in models(in_package=True)}
    pair = [reads[n][NEAR] for n in PAIR]
    top = max(float(f"{v:.4f}") for read in pair for v in read["rise"].values())
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" '
           f'height="{HEIGHT}" font-family="Helvetica, Arial, sans-serif">',
           "<title>One task, two training recipes: which head the answer needs 55 bytes after the tag</title>",
           "<defs>"]
    for colour in (RED, BLUE):
        out.append(f'<marker id="head-{colour[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                   f'markerHeight="7" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{colour}"/></marker>')
    out += ["</defs>", f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>']
    for i, (model_name, read) in enumerate(zip(PAIR, pair)):
        gaps = rows[model_name]["gaps"]
        trained_on = (f"{gaps[0]} bytes only" if len(gaps) == 1
                      else ", ".join(map(str, gaps[:-1])) + f" and {gaps[-1]} bytes")
        out += _panel(24 + PANEL * i, model_name, read, trained_on, top)
    out += [_text(WIDTH / 2, 212, "Each head knocked out alone at the byte before the answer: the rise in surprisal "
                                  "at the answer, in nats.", anchor="middle"),
            _text(WIDTH / 2, 226, "Outlined in red: necessary alone (the rise is at least half of B, what the model "
                                  "knows).", anchor="middle"),
            _text(WIDTH / 2, 420, f"The strip under each table is one document, byte 0 on the left and the answer on the "
                                  f"right; the byte before the answer is {NEAR} bytes after the tag.", anchor="middle",
                  fill="#555555"),
            "</svg>"]
    return "\n".join(out) + "\n"


def main():
    PATH.write_text(svg(), encoding="utf-8", newline="\n")
    print(f"wrote {PATH.name} beside figure.py ({PATH.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

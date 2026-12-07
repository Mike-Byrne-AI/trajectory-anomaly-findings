"""binding_backbone/contrast.py, and the claim each model inside the package is shipped with.

The registry (`models.json`) says, for every model and every gap in its corpus, which heads are necessary alone. These
tests measure that again with the package's own knock-outs, so a registry row that drifts from its model fails here.
They are skipped when the models are not inside the package."""
import math

import pytest

from binding_backbone import KnockOuts, load, models
from binding_backbone import contrast, registry

INSIDE = models(in_package=True)
PRESENT = all((registry.HERE / r["checkpoint"]).is_file() and (registry.HERE / r["corpus"]).is_file() for r in INSIDE)
pytestmark = pytest.mark.skipif(not PRESENT, reason="the models and corpora are not inside the package")
BY_NAME = {r["name"]: r for r in INSIDE}
ONE_GAP = [n for n, r in BY_NAME.items() if r["recipe"] == "one-gap-55"]
MIX = [n for n, r in BY_NAME.items() if r["recipe"] == "mix"]


@pytest.fixture(scope="module")
def reads():
    return contrast.read_models()


def names(heads):
    return [contrast.name(h) for h in heads]


def test_the_contrast_prints_its_three_parts_and_agrees_with_the_record(reads):
    lines = []
    assert contrast.main(out=lines.append, reads=reads) == 0
    text = "\n".join(lines)
    assert lines[0].startswith("1. ") and any(l.startswith("2. ") for l in lines) and any(l.startswith("3. ") for l in lines)
    assert lines[-1].endswith("True") and "names the same heads for every row above: True" in text
    assert "do not fit one sentence" not in text                       # the summary sentence was earned by the rows
    assert sum("True" in l and ".json" in l for l in lines) == 9         # nine result files, every one agrees
    assert max(len(l) for l in lines) <= 120


def test_every_knock_out_of_the_nine_record_files_is_reproduced(reads):
    compared = 0
    for model_name, by_gap in reads.items():
        for gap in sorted(int(k) for k in BY_NAME[model_name]["record"]):
            record, rows = contrast.record_rows(model_name, gap, by_gap[gap]["probe"])
            assert record["n_docs"] == by_gap[gap]["n_docs"]
            assert rows[0][0] == "nothing" and len(rows) == 1 + len(record["interventions"]["members"]) + sum(
                key in record["interventions"] for key, _ in contrast.SETS)
            for what, here, stored in rows:
                assert contrast.agrees(here, stored), (model_name, gap, what, here, stored)
            compared += len(rows)
    assert compared == 156


def test_the_two_recipes_need_different_heads_at_the_same_55_bytes(reads):
    for model_name in ONE_GAP:                                         # direct: first-layer heads that look at the tag
        r = reads[model_name][55]
        assert r["learned"] and r["necessary"] and not r["partial"]
        for head in r["necessary"]:
            assert head[0] == 0 and r["most"][head][0] == 8 and r["tag"][head] > 0.2
            assert r["rise"][head] > 1.5 * r["B"]
    for model_name in MIX:                                             # relay: one later head that does not
        for gap in (55, 235):
            r = reads[model_name][gap]
            assert len(r["necessary"]) == 1 and not r["partial"]
            (head,) = r["necessary"]
            assert head[0] >= 2 and r["tag"][head] < 0.001 and 8 < r["most"][head][0] < 30
    assert {m: names(reads[m][55]["necessary"]) for m in ONE_GAP} == {
        "one-gap-55/1337": ["L0H1"], "one-gap-55/1338": ["L0H1", "L0H2"], "one-gap-55/1339": ["L0H5"]}
    assert {m: names(reads[m][235]["necessary"]) for m in MIX} == {
        "mix/1337": ["L3H5"], "mix/1338": ["L3H1"], "mix/1339": ["L2H0"]}


def test_seed_1338_has_two_heads_each_necessary_alone(reads):
    """The lead of the release's finding: in one-gap-55/1338 two first-layer heads each cost more than B alone, and
    together more than either."""
    r = reads["one-gap-55/1338"][55]
    one, two = r["rise"][0, 1], r["rise"][0, 2]
    assert one == pytest.approx(2.037, abs=2e-3) and two == pytest.approx(2.090, abs=2e-3)
    assert min(one, two) > r["B"] > 0.5 * math.log(4)
    both = r["probe"].surprisal((0, 1), (0, 2)) - r["baseline"]
    assert both == pytest.approx(4.793, abs=2e-3) and both > max(one, two)
    others = [v for head, v in r["rise"].items() if head not in ((0, 1), (0, 2))]
    assert max(others) < 0.15 * r["B"]                                 # every other head: not necessary


@pytest.mark.parametrize("row", INSIDE, ids=[r["name"] for r in INSIDE])
def test_each_model_needs_the_heads_its_row_names_at_every_gap(row, reads):
    """Every gap of the model's corpus, not only the two the contrast prints."""
    model, _, documents = load(row["name"])
    assert sorted(documents) == row["gaps"] == sorted(int(g) for g in row["claim"]["every_head_alone"])
    for gap, d in documents.items():
        claim = row["claim"]["every_head_alone"][str(gap)]
        if gap in reads[row["name"]]:
            r = reads[row["name"]][gap]
        else:
            probe = KnockOuts(model, d.ids, d.query)
            baseline = probe.surprisal()
            B = contrast.GUESSING - baseline
            rise = {head: s - baseline for head, s in probe.sweep().items()}
            r = {"learned": B >= 0.5 * contrast.GUESSING,
                 "necessary": [h for h, v in rise.items() if v >= contrast.NECESSARY * B],
                 "partial": [h for h, v in rise.items() if contrast.NOT_NECESSARY * B <= v < contrast.NECESSARY * B]}
        assert r["learned"] == claim["learned"]
        assert names(r["necessary"]) == claim["necessary_alone"] and names(r["partial"]) == claim["partial"], gap


# ---- the figure (binding_backbone/figure.svg): drawn again from the models and held to the file in the package

def pieces(text):
    """An SVG's text as (everything that is not a number or a colour, the decimal numbers, the colours)."""
    import re
    token = re.compile(r"-?\d+\.\d+|#[0-9a-f]{6}")
    found = token.findall(text)
    return (token.sub("@", text), [float(t) for t in found if not t.startswith("#")],
            [[int(t[i:i + 2], 16) for i in (1, 3, 5)] for t in found if t.startswith("#")])


def test_the_figure_in_the_package_is_the_one_the_models_draw(reads):
    from binding_backbone import figure
    drawn = figure.svg(reads)
    assert figure.PATH.is_file(), "run `python -m binding_backbone.figure`"
    stored = figure.PATH.read_text(encoding="utf-8")
    (shape, numbers, colours), (shape_, numbers_, colours_) = pieces(drawn), pieces(stored)
    assert shape == shape_                                             # the same drawing and the same words
    assert max(abs(a - b) for a, b in zip(numbers, numbers_)) <= 2e-4  # a last digit may differ on another machine
    assert max(abs(a - b) for one, two in zip(colours, colours_) for a, b in zip(one, two)) <= 2


def test_every_number_in_the_figure_is_one_the_contrast_prints(reads):
    import re
    from binding_backbone import figure
    lines = []
    contrast.main(out=lines.append, reads=reads)
    printed = set(re.findall(r"-?\d+\.\d+", "\n".join(lines)))
    words = " ".join(re.findall(r"<text[^>]*>([^<]*)</text>", figure.svg(reads)))
    drawn = re.findall(r"-?\d+\.\d+", words)
    assert len(drawn) == 2 * 24 + 2 * 2 + 3                            # two tables, two baselines and Bs, three shares
    assert set(drawn) <= printed, sorted(set(drawn) - printed)
    for model_name in contrast.PAIR:                                   # the cells are the table of part 1, row by row
        r = reads[model_name][contrast.NEAR]
        assert all(f"{r['rise'][layer, head]:.4f}" in drawn for layer in range(4) for head in range(6))

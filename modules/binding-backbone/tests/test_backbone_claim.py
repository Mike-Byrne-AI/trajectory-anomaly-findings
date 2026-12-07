"""The shipped model against the claims the quick start prints and the record's result files.

Each margin below sits well inside what was measured on the shipped weights (the measured value is in the comment),
so the quick start's words cannot drift from the weights unnoticed. Skipped when the model, corpus and record files
are not inside the package."""
import math

import pytest
import torch

from binding_backbone import (KnockOuts, checkpoint_path, corpus_path, load, mean_attention, read_corpus,
                              read_record, record_path, top_keys)

TAG = 8
SEPARATIONS = (23, 55, 119, 167, 235)

PRESENT = checkpoint_path().is_file() and corpus_path().is_file() and all(record_path(s).is_file() for s in (235, 55))
pytestmark = pytest.mark.skipif(not PRESENT, reason="the model, corpus and record files are not inside the package")


def agrees(here, recorded):
    return abs(here - recorded) <= 1e-5 * max(1.0, abs(recorded))


def heads_of(groups):
    return [(int(layer), head) for layer, heads in groups.items() for head in heads]


@pytest.fixture(scope="module")
def setup():
    model, _, documents = load()
    probes, sweeps = {}, {}

    def get(sep):
        if sep not in probes:
            probes[sep] = KnockOuts(model, documents[sep].ids, documents[sep].query)
            sweeps[sep] = probes[sep].sweep()
        return documents[sep], probes[sep], sweeps[sep]

    return model, get


def test_the_task_holds_on_every_document():
    corpus = read_corpus()
    assert len(corpus) == 6000
    for doc in corpus:
        raw = doc["tokens"].encode("utf-8")
        assert raw[TAG:TAG + 1] in (b"A", b"B", b"C", b"D")
        assert doc["ref_pos"] + 1 == len(raw) - 3                        # the answer, then `"}`
        assert raw[doc["ref_pos"] + 1:doc["ref_pos"] + 2] == raw[TAG:TAG + 1].lower()
        assert doc["ref_pos"] - TAG in SEPARATIONS


@pytest.mark.parametrize("sep", SEPARATIONS)
def test_one_head_carries_the_tag(setup, sep):
    _, get = setup
    _, probe, sweep = get(sep)
    carrier = max(sweep, key=sweep.get)
    assert carrier == (3, 5)
    assert sweep[carrier] > math.log(4)                          # worse than guessing among the four (1.68 to 2.60)
    assert max(v for k, v in sweep.items() if k != carrier) < 0.02
    assert max(v for k, v in sweep.items() if k != carrier) - probe.surprisal() < 0.003     # measured 0.0005 at most
    assert probe.surprisal() < 0.02


@pytest.mark.parametrize("sep", SEPARATIONS)
def test_without_the_carrier_the_answer_stops_following_the_tag(setup, sep):
    _, get = setup
    d, probe, _ = get(sep)
    right = float((probe.log_probs((3, 5)).argmax(dim=-1) == d.answers).double().mean())
    assert right < (0.7 if sep == 23 else 0.4)                    # measured 0.559 at 23 bytes, 0.243 to 0.285 elsewhere


@pytest.mark.parametrize("sep", [235, 55])
def test_every_recorded_knockout_reproduces(setup, sep):
    _, get = setup
    _, probe, sweep = get(sep)
    record = read_record(sep)
    assert probe.n_docs == record["n_docs"]
    assert agrees(probe.surprisal(), record["with"]["s"])
    for key, row in record["interventions"]["members"].items():
        layer, head = map(int, key.split(":"))
        assert agrees(sweep[layer, head], row["s"]), key
    for key in ("R", "U", "control", "direct"):
        if key in record["interventions"]:
            row = record["interventions"][key]
            assert agrees(probe.surprisal(*heads_of(row["groups"])), row["s"]), key


def test_the_shortcut_agrees_with_a_full_rerun(setup):
    _, get = setup
    _, probe, _ = get(235)
    assert probe.shortcut and probe.recompute_gap < 1e-5
    assert abs(probe.surprisal((3, 5)) - probe.surprisal((3, 5), shortcut=False)) < 1e-5
    assert abs(probe.surprisal((0, 1), at=12) - probe.surprisal((0, 1), at=12, shortcut=False)) < 1e-5   # 1e-6


def test_at_byte_twelve_only_the_first_hop_matters(setup):
    _, get = setup
    _, probe, _ = get(235)
    sweep = probe.sweep(at=12)
    assert max(sweep, key=sweep.get) == (0, 1) and sweep[0, 1] > math.log(4)            # measured 2.0287
    assert max(v for k, v in sweep.items() if k != (0, 1)) - probe.surprisal() < 0.005   # measured 0.0010
    assert all(abs(sweep[3, h] - probe.surprisal()) < 1e-5 for h in range(6))     # layer 3 cannot reach the answer


@pytest.mark.parametrize("sep", [235, 55])
def test_the_reading_head_reads_what_the_mlps_write_at_byte_twelve(setup, sep):
    _, get = setup
    d, probe, _ = get(sep)
    donors = d.donors("next")

    def share(**kw):
        logp = probe.path_patch((3, 5), 12, donors, **kw)
        return float((logp.argmax(dim=-1) == d.answers[donors]).double().mean())

    assert share(heads=[(0, 1)]) <= 0.05                                         # measured 0.000 at both
    assert share(heads=[(layer, head) for layer in range(3) for head in range(6)]) <= 0.05    # 0.000 at both
    assert share(mlps=[0, 1, 2]) >= 0.95                                         # measured 1.000 at both
    assert share(residual=True) >= 0.95                                          # measured 1.000 at both
    assert 0.1 <= share(mlps=[0]) <= 0.9                                 # measured 0.481 at 235, 0.344 at 55
    assert share(mlps=[1]) <= 0.05 and share(mlps=[2]) <= 0.05                   # measured 0.000 at both
    own, plain = torch.arange(len(d)), probe.log_probs()
    for kw in ({"residual": True}, {"heads": [(0, 1)]}, {"mlps": [0, 1, 2]}):
        logp = probe.path_patch((3, 5), 12, own, **kw)
        assert float((logp - plain).gather(1, d.answers[:, None]).abs().max()) < 1e-6           # measured 5e-8


@pytest.mark.parametrize("sep", [235, 55])
def test_with_byte_twelve_renamed_the_reader_attends_to_byte_28(setup, sep):
    model, get = setup
    d, _, _ = get(sep)
    assert all(text[12] == "f" and text[28] == "f" for text in d.texts)
    ids = d.ids.clone()
    ids[:, 12] = ord("g")
    x = ids[:, : d.query + 1]
    with torch.no_grad():
        right = float((model(x)[0][:, -1].argmax(dim=-1) == d.answers).double().mean())
    assert right >= 0.99                                                         # measured 1.000 at both
    position, mass = top_keys(mean_attention(model, x), 3, 5, d.query, k=1)[0]
    assert position == 28 and mass > 0.8                                 # measured 0.951 at 235, 0.911 at 55


def test_the_route_runs_through_byte_twelve(setup):
    model, get = setup
    d, probe, _ = get(235)
    A = mean_attention(model, d.ids[:, :-1])
    slot, mass = top_keys(A, 3, 5, 243, k=1)[0]
    assert slot == 12 and mass > 0.8
    assert float(A[3, 5, 243, TAG]) < 1e-3                       # the reader does not look at the tag itself
    assert int(A[:3, :, slot, TAG].flatten().argmax()) == 1      # at byte 12, L0H1 looks at the tag most
    assert probe.surprisal((0, 1), at=slot) > math.log(4)
    assert probe.surprisal((0, 1), at=9) < 0.02                  # the same head where nothing reads its copy


def swap_read(d, probe, head, at, rule):
    """Share of documents answering with the donor's letter, and that letter's mean probability."""
    donors = d.donors(rule)
    logp = probe.log_probs(head, at=at, donors=donors)
    wanted = d.answers[donors]
    return float((logp.argmax(dim=-1) == wanted).double().mean()), float(logp.exp().gather(1, wanted[:, None]).mean())


@pytest.mark.parametrize("sep", [23, 55, 235])
def test_a_swap_moves_the_answer_to_the_donors_letter(setup, sep):
    _, get = setup
    d, probe, _ = get(sep)
    share, p = swap_read(d, probe, (0, 1), 12, "next")
    assert share >= 0.9 and p >= 0.8           # measured 1.000 / 0.988, 0.954 / 0.881, 1.000 / 0.970
    share, p = swap_read(d, probe, (3, 5), d.query, "next")
    assert share >= 0.97 and p >= 0.95         # measured 1.000 and 0.990 at all three
    for control, at in (((2, 2), 12), ((3, 1), d.query), ((0, 3), 12), ((3, 0), d.query)):
        share, p = swap_read(d, probe, control, at, "next")
        assert share <= 0.05 and p <= 0.05     # measured 0.000 and 0.0022 at most


def test_the_quick_starts_controls_differ_from_tag_to_tag(setup):
    """The controls the quick start picks, by its rule: the head whose output differs most between tags after the
    head under test (below layer 3 at byte 12)."""
    _, get = setup
    d, probe, _ = get(235)
    groups = list(d.by_tag().values())

    def spread(at):
        out = probe.outputs(at)
        return {(layer, head): float(torch.cdist(*2 * [torch.stack([out[layer][i, head].mean(dim=0) for i in groups])]
                                                 ).max()) for layer in out for head in range(6)}

    at12, before = spread(12), spread(d.query)
    assert max((h for h in at12 if h != (0, 1) and h[0] < 3), key=at12.get) == (2, 2)
    assert at12[2, 2] > 0.8 * at12[0, 1]                   # measured 2.518 against 2.693
    assert max((h for h in before if h != (3, 5)), key=before.get) == (3, 1)


def test_no_other_head_moves_the_answer_when_swapped(setup):
    _, get = setup
    d, probe, _ = get(55)
    for at, carrier in ((12, (0, 1)), (d.query, (3, 5))):
        for layer in range(4):
            for head in range(6):
                if (layer, head) != carrier:
                    share, _ = swap_read(d, probe, (layer, head), at, "next")
                    assert share <= 0.05, (layer, head, at)          # measured 0.000 for all 46


def test_the_value_at_byte_twelve_depends_on_the_tag_alone():
    by_tag = {}
    for doc in read_corpus():
        by_tag.setdefault(doc["tag"], set()).add(doc["tokens"][:13])
    assert all(len(prefixes) == 1 for prefixes in by_tag.values()) and len(by_tag) == 4


def test_one_pairing_follows_only_partly_at_55_bytes(setup):
    _, get = setup
    d, probe, _ = get(55)
    logp = probe.log_probs((0, 1), at=12, donors=d.donors({"A": "D"}))
    said = logp.argmax(dim=-1)[d.by_tag()["A"]]
    share_d = float((said == ord("d")).double().mean())
    assert 0.2 <= share_d <= 0.6                                   # measured 31 of 82 = 0.378
    assert float((said == ord("a")).double().mean()) >= 0.4        # the rest keep their own letter: 51 of 82


def test_every_pairing_follows_at_235_bytes(setup):
    _, get = setup
    d, probe, _ = get(235)
    letters = list(d.by_tag())
    for rule in ("next", "previous", {t: letters[(i + 2) % 4] for i, t in enumerate(letters)}):
        share, _ = swap_read(d, probe, (0, 1), 12, rule)
        assert share >= 0.95                                       # measured 1.000 for every one of the twelve pairs


# ------------------------------------------------------------------------- the claims added with 0.4.0

def by_pair(d, run):
    """{(a document's tag, its donor's tag): (documents answering the donor's letter, documents)} over the twelve
    ordered pairs of tags, from the quick start's three donor rules."""
    letters, pairs = list(d.by_tag()), {}
    for rule in ("next", "previous", {t: letters[(i + 2) % 4] for i, t in enumerate(letters)}):
        donors = d.donors(rule)
        hit = run(donors).argmax(dim=-1) == d.answers[donors]
        for i, own in enumerate(d.tags):
            n, of = pairs.get((own, d.tags[int(donors[i])]), (0, 0))
            pairs[own, d.tags[int(donors[i])]] = (n + int(hit[i]), of + 1)
    return pairs


@pytest.mark.parametrize("sep", [235, 55])
def test_what_the_reader_reads_under_every_pair_of_tags(setup, sep):
    _, get = setup
    d, probe, _ = get(sep)

    def patched(**kw):
        return by_pair(d, lambda donors: probe.path_patch((3, 5), 12, donors, **kw))

    below = [(layer, head) for layer in range(3) for head in range(6)]
    for kw in ({"mlps": [0, 1, 2]}, {"residual": True}):                 # every document of every pair follows
        assert len(pairs := patched(**kw)) == 12 and all(n == of for n, of in pairs.values())
    for kw in ({"heads": [(0, 1)]}, {"heads": below}, {"mlps": [1]}):    # no document of any pair does
        assert all(n == 0 for n, _ in patched(**kw).values())
    # one MLP's write alone is enough for some pairs of tags and for no document of the others
    first = {pair: (n, of) for pair, (n, of) in patched(mlps=[0]).items() if n}
    third = {pair: (n, of) for pair, (n, of) in patched(mlps=[2]).items() if n}
    if sep == 235:
        assert first == {("B", "C"): (50, 50), ("C", "B"): (39, 64), ("D", "A"): (66, 66)}
        assert third == {("D", "B"): (66, 66)}
    else:
        assert first == {("B", "C"): (51, 51), ("D", "A"): (38, 63)}
        assert third == {("D", "B"): (50, 63)}


@pytest.mark.parametrize("sep", SEPARATIONS)
def test_the_swaps_under_every_pair_of_tags(setup, sep):
    _, get = setup
    d, probe, _ = get(sep)
    reader = by_pair(d, lambda donors: probe.log_probs((3, 5), donors=donors))
    assert len(reader) == 12 and all(n == of for n, of in reader.values())
    first_hop = by_pair(d, lambda donors: probe.log_probs((0, 1), at=12, donors=donors))
    short = {pair: (n, of) for pair, (n, of) in first_hop.items() if n < of}
    assert short == {55: {("A", "D"): (31, 82), ("C", "D"): (51, 63)},
                     119: {("A", "D"): (36, 44), ("C", "D"): (68, 71)}}.get(sep, {})
    for control, at in (((2, 2), 12), ((3, 1), None)):
        assert all(n == 0 for n, _ in by_pair(d, lambda donors: probe.log_probs(control, at=at, donors=donors)).values())


@pytest.mark.parametrize("sep", [235, 55])
def test_a_capital_at_byte_twelve_can_win_over_the_tag(setup, sep):
    model, get = setup
    d, _, _ = get(sep)

    def renamed(ch):
        ids = d.ids.clone()
        ids[:, 12] = ord(ch)
        with torch.no_grad():
            return model(ids[:, : d.query + 1])[0][:, -1].argmax(dim=-1)

    def echo(ch):                                     # among documents with another tag: the share answering `ch`
        others = torch.tensor([tag != ch for tag in d.tags])
        return float((renamed(ch)[others] == ord(ch.lower())).double().mean())

    assert echo("A") == 1.0 and echo("C") >= 0.95               # measured 1.000 and 1.000 at 235, 1.000 and 0.974 at 55
    assert echo("D") == 0.0 and bool((renamed("D") == d.answers).all())          # D there changes nothing
    assert 0.1 <= echo("B") <= 0.5                               # measured 0.346 at 235, 0.173 at 55
    assert float((renamed("9") == ord("b")).double().mean()) >= 0.95             # measured 234 of 241, 252 of 259
    for ch in "ghz":                                             # a lower-case letter there leaves every answer right
        assert bool((renamed(ch) == d.answers).all())


@pytest.mark.parametrize("sep, k", [(55, 1), (55, 192), (235, 12)])
def test_the_route_follows_a_document_moved_later(setup, sep, k):
    """The moves the quick start prints: 192 and 12 bytes are the longest that fit the model's 256 bytes."""
    model, get = setup
    d, _, _ = get(sep)
    moved = d.shifted(k)
    assert moved.ids.shape[1] - 1 <= model.config["seq_len"] and moved.query == d.query + k
    probe = KnockOuts(model, moved.ids, moved.query)
    baseline = probe.surprisal()
    assert baseline < 0.02 and bool((probe.log_probs().argmax(dim=-1) == moved.answers).all())
    costs = probe.sweep()
    learned = math.log(4) - baseline
    assert [head for head, s in costs.items() if s - baseline >= 0.5 * learned] == [(3, 5)]
    assert costs[3, 5] - baseline > 0.9 * learned                # measured 2.19, 1.31 and 3.28 nats above the baseline
    position, mass = top_keys(mean_attention(model, probe.x), 3, 5, moved.query, k=1)[0]
    assert position == 12 + k and mass > 0.85                    # measured 0.902, 0.976, 0.978
    spaces = d.shifted(k, fill="spaces")
    with torch.no_grad():
        right = float((model(spaces.ids[:, : spaces.query + 1])[0][:, -1].argmax(dim=-1) == spaces.answers
                       ).double().mean())
    assert right == 1.0 if k == 1 else right < 0.3               # measured 1.000, 0.000 and 0.207

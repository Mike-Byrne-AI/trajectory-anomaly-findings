"""binding_backbone/heads.py on small random models: attention, knock-outs, zero-ablation and swaps, the shortcut
(at the query and before it) and its fallback, path patches, and the argument checks."""
import math

import pytest
import torch

from binding_backbone.model import TinyTransformer
from binding_backbone.heads import (KnockOut, KnockOuts, REPLACE_MODES, attention_weights, head_outputs,
                                    head_outputs_at, mean_attention, top_keys)


def small_model(seed=0, **kw):
    torch.manual_seed(seed)
    cfg = dict(vocab_size=20, d_model=24, n_layers=3, n_heads=4, seq_len=32)
    cfg.update(kw)
    model = TinyTransformer(**cfg)
    model.eval()
    return model


def documents(n=6, length=17, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 20, (n, length), generator=g)


def attn_input(model, x, layer):
    seen = {}
    handle = model.blocks[layer].attn.register_forward_hook(lambda m, args, out: seen.update(x=args[0], out=out))
    with torch.no_grad():
        model(x)
    handle.remove()
    return seen["x"], seen["out"]


def surprisal_from(logits, ids, query):
    logp = torch.log_softmax(logits[:, query].double(), dim=-1)
    return float(-logp.gather(1, ids[:, query + 1][:, None]).mean())


def hand_patch(model, x, layer, head, column, rows):
    """The model's logits with one head's output at `column` set to `rows`, by a hook written out here in full."""
    def hook(attn, args, _out):
        y = head_outputs(attn, args[0])
        y[:, head, column, :] = rows
        return attn.proj(y.transpose(1, 2).reshape(y.shape[0], y.shape[2], -1))
    handle = model.blocks[layer].attn.register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits, _ = model(x)
    finally:
        handle.remove()
    return logits


def own_outputs(model, x, layer, head, at):
    """What one head writes at `at` in every document, from the attention input a hook records."""
    inp, _ = attn_input(model, x, layer)
    return head_outputs(model.blocks[layer].attn, inp)[:, head, at, :]


def test_attention_weights_are_causal_rows_that_sum_to_one():
    model, x = small_model(), documents()[:, :-1]
    inp, _ = attn_input(model, x, 1)
    w = attention_weights(model.blocks[1].attn, inp)
    assert w.shape == (6, 4, 16, 16)
    assert torch.allclose(w.sum(-1), torch.ones(6, 4, 16), atol=1e-6)
    assert float(w.detach().triu(1).abs().max()) == 0.0


@pytest.mark.parametrize("impl", ["manual", "fused"])
def test_head_outputs_rebuild_the_layer_output(impl):
    model, x = small_model(attn_impl=impl), documents()[:, :-1]
    for layer in range(3):
        inp, out = attn_input(model, x, layer)
        attn = model.blocks[layer].attn
        y = head_outputs(attn, inp)
        rebuilt = attn.proj(y.transpose(1, 2).reshape(6, 16, -1))
        assert torch.allclose(rebuilt, out, atol=1e-5)


def test_knockout_with_no_heads_changes_nothing():
    model, x = small_model(), documents()[:, :-1]
    with torch.no_grad():
        plain, _ = model(x)
        with KnockOut(model, [], 10, {}):
            same, _ = model(x)
    assert torch.equal(plain, same)


def test_knockout_moves_its_column_and_later_ones_only():
    model, x = small_model(), documents()[:, :-1]
    probe = KnockOuts(model, documents(), 10)
    with torch.no_grad():
        plain, _ = model(x)
        with KnockOut(model, [(1, 2)], 10, probe.means()):
            hit, _ = model(x)
    assert torch.equal(plain[:, :10], hit[:, :10])
    assert float((plain[:, 10] - hit[:, 10]).abs().max()) > 1e-4


def test_a_head_replaced_by_its_own_output_changes_nothing():
    """With one document, the mean over documents is that document's own output: the knock-out is a no-op."""
    model, ids = small_model(), documents(n=1)
    probe = KnockOuts(model, ids, 12)
    assert probe.surprisal((0, 1)) == pytest.approx(probe.surprisal(), abs=1e-6)
    assert probe.surprisal((2, 3), shortcut=False) == pytest.approx(probe.surprisal(), abs=1e-6)


def test_baseline_is_the_models_own_surprisal():
    model, ids = small_model(), documents()
    probe = KnockOuts(model, ids, 9)
    with torch.no_grad():
        logits, _ = model(ids[:, :-1])
    assert probe.surprisal() == surprisal_from(logits, ids, 9)
    assert probe.recompute_gap < 1e-5
    assert probe.n_docs == 6


def test_shortcut_equals_a_full_rerun():
    model, ids = small_model(seed=3), documents(seed=4)
    probe = KnockOuts(model, ids, 13)
    assert probe.shortcut and probe.shortcut_gap < 1e-5
    for heads in [[(0, 0)], [(1, 3)], [(2, 1)], [(0, 2), (2, 0)], [(0, 1), (1, 1), (2, 2)]]:
        assert probe.surprisal(*heads) == pytest.approx(probe.surprisal(*heads, shortcut=False), abs=1e-5)


def test_full_rerun_matches_a_hand_written_knockout():
    model, ids = small_model(seed=5), documents(seed=6)
    probe = KnockOuts(model, ids, 14, shortcut=False)
    assert not probe.shortcut
    inp, _ = attn_input(model, ids[:, :-1], 1)
    mean = head_outputs(model.blocks[1].attn, inp)[:, 2, 14, :].mean(dim=0)
    assert torch.allclose(probe.means()[1][2], mean, atol=1e-6)
    with torch.no_grad(), KnockOut(model, [(1, 2)], 14, probe.means()):
        logits, _ = model(ids[:, :-1])
    assert probe.surprisal((1, 2)) == surprisal_from(logits, ids, 14)


def test_knockout_at_an_earlier_position():
    model, ids = small_model(seed=7), documents(seed=8)
    probe = KnockOuts(model, ids, 15)
    inp, _ = attn_input(model, ids[:, :-1], 0)
    mean = head_outputs(model.blocks[0].attn, inp)[:, 3, 5, :].mean(dim=0)
    assert torch.allclose(probe.means(5)[0][3], mean, atol=1e-6)
    with torch.no_grad(), KnockOut(model, [(0, 3)], 5, {0: {3: mean}}):
        logits, _ = model(ids[:, :-1])
    assert probe.surprisal((0, 3), at=5) == pytest.approx(surprisal_from(logits, ids, 15), abs=1e-6)


def test_batches_give_the_same_numbers():
    model, ids = small_model(seed=9), documents(n=7, seed=10)
    whole, parts = KnockOuts(model, ids, 11), KnockOuts(model, ids, 11, batch_size=3)
    for heads in [(), ((1, 0),), ((0, 2), (2, 3))]:
        assert parts.surprisal(*heads) == pytest.approx(whole.surprisal(*heads), abs=1e-6)


def test_sweep_covers_every_head_once():
    model, ids = small_model(), documents()
    sweep = KnockOuts(model, ids, 10).sweep()
    assert list(sweep) == [(layer, head) for layer in range(3) for head in range(4)]
    assert all(math.isfinite(v) for v in sweep.values())


def test_a_model_laid_out_differently_falls_back_to_full_reruns():
    model, ids = small_model(seed=11), documents(seed=12)
    block = model.blocks[1]
    original = block.forward
    block.forward = lambda x: original(x) * 1.5          # no longer x + attn(ln1(x)) + mlp(ln2(...))
    probe = KnockOuts(model, ids, 12)
    assert not probe.shortcut
    with torch.no_grad(), KnockOut(model, [(2, 1)], 12, probe.means()):
        logits, _ = model(ids[:, :-1])
    assert probe.surprisal((2, 1)) == surprisal_from(logits, ids, 12)


def test_refusals():
    model, ids = small_model(), documents()
    with pytest.raises(ValueError):
        KnockOut(model, [(3, 0)], 4, {})
    with pytest.raises(ValueError):
        KnockOuts(model, ids, 10).surprisal((0, 9))
    with pytest.raises(ValueError):
        KnockOuts(model, ids, ids.shape[1] - 1)
    model.train()
    with pytest.raises(ValueError):
        KnockOuts(model, ids, 5)


def test_mean_attention_and_top_keys():
    model, x = small_model(), documents()[:, :-1]
    A = mean_attention(model, x, batch_size=4)
    assert A.shape == (3, 4, 16, 16)
    assert torch.allclose(A.sum(-1), torch.ones(3, 4, 16), atol=1e-5)
    inp, _ = attn_input(model, x, 2)
    assert torch.allclose(A[2], attention_weights(model.blocks[2].attn, inp).mean(dim=0), atol=1e-6)
    keys = top_keys(A, 2, 1, 9, k=4)
    assert len(keys) == 4 and all(0 <= p <= 9 for p, _ in keys)
    assert [m for _, m in keys] == sorted((m for _, m in keys), reverse=True)
    assert keys[0][1] == pytest.approx(float(A[2, 1, 9, :10].max()))


# ---- per-document outputs, zero-ablation, swaps and caller-supplied values

def test_head_outputs_at_gives_every_document():
    model, ids = small_model(seed=13), documents(n=5, seed=14)
    x = ids[:, :-1]
    out = head_outputs_at(model, x, 7, batch_size=2)
    assert sorted(out) == [0, 1, 2]
    for layer in range(3):
        assert out[layer].shape == (5, 4, 6)
        for head in range(4):
            assert torch.allclose(out[layer][:, head], own_outputs(model, x, layer, head, 7), atol=1e-6)
    probe = KnockOuts(model, ids, 12)
    assert torch.allclose(probe.outputs(7)[1], out[1], atol=1e-6)
    assert torch.equal(probe.means(7)[1], probe.outputs(7)[1].mean(dim=0))
    assert torch.equal(probe.means()[2], probe.outputs()[2].mean(dim=0))       # at the query, from the first pass
    assert torch.allclose(probe.outputs()[2][:, 3], own_outputs(model, x, 2, 3, 12), atol=1e-6)


@pytest.mark.parametrize("at", [5, 13])
def test_zero_ablation_matches_a_hand_computation(at):
    model, ids = small_model(seed=15), documents(seed=16)
    probe = KnockOuts(model, ids, 13)
    hand = surprisal_from(hand_patch(model, ids[:, :-1], 1, 2, at, torch.zeros(6)), ids, 13)
    assert probe.surprisal((1, 2), at=at, replace="zero") == pytest.approx(hand, abs=1e-5)
    assert probe.surprisal((1, 2), at=at, replace="zero", shortcut=False) == pytest.approx(hand, abs=1e-6)


@pytest.mark.parametrize("layer, head, at", [(0, 1, 4), (2, 3, 12), (1, 0, 12)])
def test_a_swap_matches_a_hand_computation(layer, head, at):
    model, ids = small_model(seed=17), documents(n=7, seed=18)
    x, donors = ids[:, :-1], torch.tensor([3, 0, 6, 1, 1, 2, 4])
    probe = KnockOuts(model, ids, 12)
    rows = own_outputs(model, x, layer, head, at)[donors]
    hand = torch.log_softmax(hand_patch(model, x, layer, head, at, rows)[:, 12].double(), dim=-1)
    assert torch.allclose(probe.log_probs((layer, head), at=at, donors=donors), hand, atol=1e-5)
    assert torch.allclose(probe.log_probs((layer, head), at=at, donors=donors.tolist(), shortcut=False), hand,
                          atol=1e-6)


def test_values_given_per_document_or_once_match_a_hand_computation():
    model, ids = small_model(seed=19), documents(n=7, seed=20)
    x, g = ids[:, :-1], torch.Generator().manual_seed(2)
    probe = KnockOuts(model, ids, 12, batch_size=3)
    each, once = torch.randn(7, 6, generator=g), torch.randn(6, generator=g)
    for v in (each, once):
        hand = torch.log_softmax(hand_patch(model, x, 1, 0, 9, v)[:, 12].double(), dim=-1)
        assert torch.allclose(probe.log_probs(values={(1, 0): v}, at=9), hand, atol=1e-6)
        assert torch.allclose(probe.log_probs((1, 0), values={(1, 0): v}, at=9), hand, atol=1e-6)
    mean = probe.means(9)[1][0]
    assert probe.surprisal(values={(1, 0): mean}, at=9) == probe.surprisal((1, 0), at=9)


@pytest.mark.parametrize("mode", ["mean", "zero", "donors", "values-once", "values-each"])
def test_the_shortcut_equals_a_full_rerun_for_every_mode(mode):
    model, ids = small_model(seed=21), documents(n=9, seed=22)
    probe = KnockOuts(model, ids, 14, batch_size=4)                    # three batches, the last one short
    assert probe.shortcut
    g = torch.Generator().manual_seed(0)
    kw = {"mean": {}, "zero": {"replace": "zero"}, "donors": {"donors": torch.randperm(9, generator=g)},
          "values-once": {"values": {(0, 2): torch.randn(6, generator=g), (2, 1): torch.randn(6, generator=g)}},
          "values-each": {"values": {(0, 2): torch.randn(9, 6, generator=g), (2, 1): torch.randn(9, 6, generator=g)}}}
    heads = [(0, 2), (2, 1)]
    fast, full = probe.log_probs(*heads, **kw[mode]), probe.log_probs(*heads, shortcut=False, **kw[mode])
    assert fast.shape == (9, 20)
    assert float((fast - full).abs().max()) < 1e-5
    assert float((fast - probe.log_probs()).abs().max()) > 1e-4         # the replacement did change something


@pytest.mark.parametrize("at", [3, 10])
def test_each_document_as_its_own_donor_changes_nothing(at):
    model, ids = small_model(seed=23), documents(seed=24)
    probe = KnockOuts(model, ids, 10)
    assert probe.surprisal((1, 1), at=at, donors=torch.arange(6)) == pytest.approx(probe.surprisal(), abs=1e-5)


def test_swaps_do_not_depend_on_the_batch_size():
    model, ids = small_model(seed=25), documents(n=7, seed=26)
    donors = torch.tensor([6, 5, 4, 3, 2, 1, 0])
    whole, parts = KnockOuts(model, ids, 11), KnockOuts(model, ids, 11, batch_size=3)
    for at in (11, 6):
        assert torch.allclose(parts.log_probs((1, 3), at=at, donors=donors),
                              whole.log_probs((1, 3), at=at, donors=donors), atol=1e-6)


def test_log_probs_are_what_surprisal_averages():
    model, ids = small_model(seed=27), documents(seed=28)
    probe = KnockOuts(model, ids, 10)
    for heads in [(), ((0, 1),)]:
        lp = probe.log_probs(*heads)
        assert lp.shape == (6, 20) and lp.dtype == torch.float64
        assert torch.allclose(lp.exp().sum(dim=-1), torch.ones(6, dtype=torch.float64))
        assert probe.surprisal(*heads) == float(-lp.gather(1, ids[:, 11][:, None]).mean())


def test_sweep_takes_a_replacement():
    model, ids = small_model(seed=29), documents(seed=30)
    probe = KnockOuts(model, ids, 10)
    donors = torch.tensor([1, 2, 3, 4, 5, 0])
    zero, swap = probe.sweep(replace="zero"), probe.sweep(donors=donors)
    assert list(zero) == list(swap) == [(layer, head) for layer in range(3) for head in range(4)]
    assert zero[1, 2] == probe.surprisal((1, 2), replace="zero")
    assert swap[2, 0] == probe.surprisal((2, 0), donors=donors)
    assert REPLACE_MODES == ("mean", "zero")


def test_knockout_takes_one_row_per_document_and_checks_it():
    model, x = small_model(seed=31), documents(n=4, seed=32)[:, :-1]
    rows = torch.randn(4, 6, generator=torch.Generator().manual_seed(1))
    with torch.no_grad(), KnockOut(model, [(1, 1)], 7, {1: {1: rows}}):
        logits, _ = model(x)
    assert torch.allclose(logits, hand_patch(model, x, 1, 1, 7, rows), atol=1e-6)
    with pytest.raises(ValueError, match="rows"):
        with torch.no_grad(), KnockOut(model, [(1, 1)], 7, {1: {1: rows}}):
            model(x[:3])
    with torch.no_grad():                                               # the failed block left no hook behind
        assert torch.equal(model(x)[0], small_model(seed=31)(x)[0])
    with pytest.raises(ValueError, match="no replacement"):
        KnockOut(model, [(1, 1)], 7, {1: {}})
    with pytest.raises(ValueError, match="shape"):
        KnockOut(model, [(1, 1)], 7, {1: {1: torch.zeros(5)}})
    with pytest.raises(ValueError, match="outside"):
        with torch.no_grad(), KnockOut(model, [(1, 1)], 40, {1: {1: rows}}):
            model(x)


def test_refusals_of_the_new_modes():
    model, ids = small_model(), documents()
    probe = KnockOuts(model, ids, 10)
    for kw, says in [
        (dict(replace="zeros"), "replace must be"),
        (dict(donors=torch.zeros(6)), "whole-number"),
        (dict(donors=torch.arange(5)), "one document index per document"),
        (dict(donors=torch.arange(6).reshape(2, 3)), "one document index per document"),
        (dict(donors=torch.tensor([0, 1, 2, 3, 4, 6])), "must lie in"),
        (dict(donors=torch.tensor([-1, 1, 2, 3, 4, 5])), "must lie in"),
        (dict(donors=torch.arange(6), replace="zero"), "one way"),
        (dict(values={(0, 1): torch.zeros(6)}, donors=torch.arange(6)), "one way"),
        (dict(values={(0, 2): torch.zeros(6)}), "list the same heads"),
        (dict(at=16), "outside"),
    ]:
        with pytest.raises(ValueError, match=says):
            probe.surprisal((0, 1), **kw)
    for values, says in [({(0, 1): torch.zeros(5)}, "shape"), ({(0, 1): torch.zeros(7, 6)}, "rows"),
                         ({(0, 1): torch.zeros(6, dtype=torch.long)}, "floating"),
                         ({(0, 1): torch.zeros(2, 6, 6)}, "shape"), ({(9, 1): torch.zeros(6)}, "no head"),
                         ({"L0H1": torch.zeros(6)}, "pairs")]:
        with pytest.raises(ValueError, match=says):
            probe.surprisal(values=values)
    with pytest.raises(ValueError):
        probe.outputs(16)
    with pytest.raises(ValueError):
        head_outputs_at(model, ids[:, :-1], 16)
    with pytest.raises(ValueError):
        head_outputs_at(model, ids[0], 3)
    model.train()
    with pytest.raises(ValueError):
        head_outputs_at(model, ids[:, :-1], 3)


# ---- the shortcut before the query, and the argument checks

@pytest.mark.parametrize("at", [0, 4, 9, 13])
@pytest.mark.parametrize("mode", ["mean", "zero", "donors", "values-each"])
def test_the_shortcut_before_the_query_equals_a_full_rerun(mode, at):
    model, ids = small_model(seed=41), documents(n=9, seed=42)
    probe = KnockOuts(model, ids, 13, batch_size=4)                    # three batches, the last one short
    assert probe.shortcut
    g = torch.Generator().manual_seed(at)
    for heads in [[(0, 1)], [(1, 3)], [(2, 0)], [(0, 2), (2, 1)], [(0, 0), (1, 1), (1, 2)]]:
        kw = {"mean": {}, "zero": {"replace": "zero"}, "donors": {"donors": torch.randperm(9, generator=g)},
              "values-each": {"values": {h: torch.randn(9, 6, generator=g) for h in heads}}}[mode]
        fast = probe.log_probs(*heads, at=at, **kw)
        full = probe.log_probs(*heads, at=at, shortcut=False, **kw)
        assert float((fast - full).abs().max()) < 1e-5, heads
        if heads[0][0] < 2 or at == 13:                                # a change in the last layer before the
            assert float((fast - probe.log_probs()).abs().max()) > 1e-6     # query cannot reach it
        else:
            assert float((fast - probe.log_probs()).abs().max()) < 1e-6


def test_a_replacement_after_the_query_is_refused():
    model, ids = small_model(), documents()
    probe = KnockOuts(model, ids, 10)
    for at in (11, 15):
        with pytest.raises(ValueError, match="cannot reach the answer"):
            probe.surprisal((0, 1), at=at)
        with pytest.raises(ValueError, match="cannot reach the answer"):
            probe.sweep(at=at)
        with pytest.raises(ValueError, match="cannot reach the answer"):
            probe.path_patch((1, 0), at, torch.arange(6), heads=[(0, 1)])
    assert probe.outputs(11)[0].shape == (6, 4, 6)                     # reading outputs there is still fine


def test_values_must_be_a_dict():
    model, ids = small_model(), documents()
    probe = KnockOuts(model, ids, 10)
    for values in (torch.zeros(6), [torch.zeros(6)]):
        with pytest.raises(ValueError, match=r"values must be a dict \{\(layer, head\): tensor\}"):
            probe.surprisal((0, 1), values=values)


def test_no_documents_are_refused():
    model, ids = small_model(), documents()
    with pytest.raises(ValueError, match="no documents"):
        KnockOuts(model, ids[:0], 5)
    with pytest.raises(ValueError, match="no documents"):
        head_outputs_at(model, ids[:0, :-1], 5)


# ---- path patches: what one head reads at one position

def no_hooks(model):
    return all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def by_hand(model, x, at, reader=None, read=None):
    """The whole model written out here, without the package's hooks or helpers. Returns the log-probabilities at
    every position and, at position `at`: the residual stream entering each block {layer: (documents, d_model)},
    each head's write {(layer, head): ...} and each MLP's write {layer: ...}. With `reader` = (layer, head), that
    head computes its value at `at` from the residual stream `read` (documents, d_model) instead of its own."""
    h = model.tok_emb(x) + model.pos_emb(torch.arange(x.shape[1]))
    n, length, width = h.shape
    resid, heads, mlps = {}, {}, {}
    for i, block in enumerate(model.blocks):
        a = block.attn
        resid[i] = h[:, at].clone()
        q, k, v = (t.view(n, length, a.n_heads, a.head_dim).transpose(1, 2)
                   for t in a.qkv(block.ln1(h)).chunk(3, dim=-1))
        if reader is not None and i == reader[0]:
            v = v.clone()
            v[:, reader[1], at] = a.qkv(block.ln1(read))[:, 2 * width:].view(n, a.n_heads, a.head_dim)[:, reader[1]]
        w = (q @ k.transpose(-2, -1)) / math.sqrt(a.head_dim)
        w = w.masked_fill(~torch.ones(length, length, dtype=torch.bool).tril(), float("-inf")).softmax(dim=-1)
        z = w @ v
        for hd in range(a.n_heads):
            heads[i, hd] = z[:, hd, at] @ a.proj.weight[:, hd * a.head_dim:(hd + 1) * a.head_dim].T
        h = h + a.proj(z.transpose(1, 2).reshape(n, length, width))
        m = block.mlp(block.ln2(h))
        mlps[i] = m[:, at].clone()
        h = h + m
    return torch.log_softmax(model.head(model.ln_f(h)).double(), dim=-1), resid, heads, mlps


@pytest.mark.parametrize("reader, at", [((2, 3), 5), ((1, 2), 5), ((2, 0), 12), ((1, 1), 0)])
def test_a_path_patch_matches_a_hand_computation(reader, at):
    model, ids = small_model(seed=43), documents(n=7, seed=44)
    x, donors, query = ids[:, :-1], torch.tensor([3, 0, 6, 1, 1, 2, 4]), 12
    probe = KnockOuts(model, ids, query, batch_size=3)
    with torch.no_grad():
        plain, resid, writes, mlps = by_hand(model, x, at)
    assert float((plain[:, query] - probe.log_probs()).abs().max()) < 1e-5     # the hand-written model is the model
    assert float((resid[2] - (resid[1] + sum(writes[1, h] for h in range(4)) + mlps[1])).abs().max()) < 1e-5
    layer = reader[0]
    below = [(l, h) for l in range(layer) for h in range(4)]
    cases = [({"residual": True}, resid[layer][donors]),
             ({"heads": [(0, 1)]}, resid[layer] + writes[0, 1][donors] - writes[0, 1]),
             ({"mlps": [0]}, resid[layer] + mlps[0][donors] - mlps[0]),
             ({"heads": below, "mlps": list(range(layer))},
              resid[layer] + sum(writes[c][donors] - writes[c] for c in below)
              + sum(mlps[m][donors] - mlps[m] for m in range(layer)))]
    for kw, read in cases:
        with torch.no_grad():
            hand = by_hand(model, x, at, reader, read)[0][:, query]
        for shortcut in (None, False):
            got = probe.path_patch(reader, at, donors, shortcut=shortcut, **kw)
            assert got.shape == (7, 20) and got.dtype == torch.float64
            assert float((got - hand).abs().max()) < 1e-5, (kw.keys(), shortcut)
    assert float((probe.path_patch(reader, at, donors, residual=True) - probe.log_probs()).abs().max()) > 1e-6


@pytest.mark.parametrize("reader, at", [((2, 3), 5), ((1, 0), 9), ((2, 1), 12)])
def test_every_document_its_own_donor_gives_the_baseline(reader, at):
    model, ids = small_model(seed=45), documents(n=7, seed=46)
    probe = KnockOuts(model, ids, 12, batch_size=3)
    own = torch.arange(7)
    for kw in ({"residual": True}, {"heads": (0, 2)}, {"mlps": 0}, {"heads": [(0, 0), (0, 3)], "mlps": [0]}):
        for shortcut in (None, False):
            got = probe.path_patch(reader, at, own, shortcut=shortcut, **kw)
            assert float((got - probe.log_probs()).abs().max()) < 1e-6, (kw, shortcut)


def test_path_patches_do_not_depend_on_the_batch_size():
    model, ids = small_model(seed=47), documents(n=7, seed=48)
    donors = torch.tensor([6, 5, 4, 3, 2, 1, 0])
    whole, parts = KnockOuts(model, ids, 11), KnockOuts(model, ids, 11, batch_size=2)
    for kw in ({"residual": True}, {"heads": [(0, 1), (1, 2)], "mlps": [1]}):
        assert torch.allclose(parts.path_patch((2, 2), 6, donors, **kw), whole.path_patch((2, 2), 6, donors, **kw),
                              atol=1e-6)


def test_a_path_patch_leaves_the_model_and_the_probe_as_they_were():
    model, ids = small_model(seed=49), documents(seed=50)
    probe = KnockOuts(model, ids, 10)
    stored = [[t.clone() for t in batch] for batch in probe._stored]
    before = probe.surprisal((1, 2), at=4)
    donors = torch.tensor([1, 2, 3, 4, 5, 0])
    probe.path_patch((2, 3), 4, donors, heads=[(0, 1)], mlps=[1])
    probe.path_patch((2, 3), 4, donors, residual=True, shortcut=False)
    with pytest.raises(ValueError):
        probe.path_patch((1, 3), 4, donors, mlps=[1])
    assert no_hooks(model)
    assert probe.shortcut
    assert all(torch.equal(a, b) for sa, sb in zip(stored, probe._stored) for a, b in zip(sa, sb))
    assert probe.surprisal((1, 2), at=4) == before
    with torch.no_grad():
        assert torch.equal(model(ids[:, :-1])[0], small_model(seed=49)(ids[:, :-1])[0])


def test_path_patch_refusals():
    model, ids = small_model(), documents()
    probe = KnockOuts(model, ids, 10)
    donors = torch.arange(6)
    for args, kw, says in [
        (((2, 1), 5, donors), {"heads": [(2, 0)]}, "cannot reach what L2H1 reads"),
        (((2, 1), 5, donors), {"mlps": [2]}, "the MLP of layer 2 cannot reach"),
        (((1, 1), 5, donors), {"heads": [(0, 1), (1, 0)], "mlps": [1]}, "layers below 1"),
        (((0, 1), 5, donors), {"mlps": [0]}, "cannot reach"),
        (((2, 1), 5, donors), {"residual": True, "heads": [(0, 1)]}, "list no heads or mlps"),
        (((2, 1), 5, donors), {}, "list the heads or mlps"),
        (((2, 1), 5, donors), {"mlps": [7]}, "no MLP in layer 7"),
        (((2, 1), 5, donors), {"mlps": ["first"]}, "layer numbers"),
        (((2, 1), 5, donors), {"heads": [(0, 9)]}, "no head L0H9"),
        (((3, 1), 5, donors), {"mlps": [0]}, "no head L3H1"),
        (((2, 1), 5, torch.arange(5)), {"mlps": [0]}, "one document index per document"),
        (((2, 1), 16, donors), {"mlps": [0]}, "outside"),
    ]:
        with pytest.raises(ValueError, match=says):
            probe.path_patch(*args, **kw)
    assert no_hooks(model)


def test_path_patch_refuses_a_model_laid_out_differently():
    model, ids = small_model(seed=51), documents(seed=52)
    block = model.blocks[1]
    original = block.forward
    block.forward = lambda x: original(x) * 1.5          # no longer x + attn(ln1(x)) + mlp(ln2(...))
    probe = KnockOuts(model, ids, 12)
    with pytest.raises(ValueError, match="do not add up"):
        probe.path_patch((2, 1), 6, torch.arange(6), mlps=[0])
    assert no_hooks(model)


# ---- an MLP's write replaced at one position (0.4.0)

def by_hand_mlps(model, x, at, writes):
    """The whole model written out here, the MLP of each layer in `writes` writing `writes[layer]` at position `at`
    (one vector for every document, or one row per document). Log-probabilities at every position."""
    h = model.tok_emb(x) + model.pos_emb(torch.arange(x.shape[1]))
    n, length, width = h.shape
    for i, block in enumerate(model.blocks):
        a = block.attn
        q, k, v = (t.view(n, length, a.n_heads, a.head_dim).transpose(1, 2)
                   for t in a.qkv(block.ln1(h)).chunk(3, dim=-1))
        w = (q @ k.transpose(-2, -1)) / math.sqrt(a.head_dim)
        w = w.masked_fill(~torch.ones(length, length, dtype=torch.bool).tril(), float("-inf")).softmax(dim=-1)
        h = h + a.proj((w @ v).transpose(1, 2).reshape(n, length, width))
        m = block.mlp(block.ln2(h))
        if i in writes:
            m = m.clone()
            m[:, at] = writes[i]
        h = h + m
    return torch.log_softmax(model.head(model.ln_f(h)).double(), dim=-1)


@pytest.mark.parametrize("layers", [[0], [1], [2], [0, 2], [0, 1, 2]])
@pytest.mark.parametrize("at", [0, 4, 12])
@pytest.mark.parametrize("mode", ["mean", "zero", "donors"])
def test_an_mlp_replacement_matches_a_hand_computation(mode, at, layers):
    query = 12
    model, ids = small_model(seed=61), documents(n=9, seed=62)
    probe = KnockOuts(model, ids, query, batch_size=4)                 # three batches, the last one short
    assert probe.shortcut
    with torch.no_grad():
        own = by_hand(model, ids[:, :-1], at)[3]                       # {layer: each document's MLP write at `at`}
        donors = torch.randperm(9, generator=torch.Generator().manual_seed(at))
        writes = {"mean": {m: own[m].mean(dim=0) for m in layers}, "zero": {m: torch.zeros(24) for m in layers},
                  "donors": {m: own[m][donors] for m in layers}}[mode]
        want = by_hand_mlps(model, ids[:, :-1], at, writes)[:, query]
    kw = {"mean": {}, "zero": {"replace": "zero"}, "donors": {"donors": donors}}[mode]
    fast = probe.log_probs(mlps=layers, at=at, **kw)
    full = probe.log_probs(mlps=layers, at=at, shortcut=False, **kw)
    assert fast.shape == (9, 20) and fast.dtype == torch.float64
    assert float((fast - want).abs().max()) < 1e-5 and float((full - want).abs().max()) < 1e-5
    reaches = layers[0] < 2 or at == query                             # the last layer's MLP before the query
    assert (float((want - probe.log_probs()).abs().max()) > 1e-6) == reaches     # cannot reach the answer
    assert probe.surprisal(mlps=layers, at=at, **kw) == float(-fast.gather(1, ids[:, query + 1][:, None]).mean())
    assert no_hooks(model)


@pytest.mark.parametrize("at", [3, 11])
def test_heads_and_mlps_replaced_together(at):
    """Heads and MLPs in one call, against the two hooks written out here: the head's by `hand_patch`'s recipe, the
    MLP's on the module's output."""
    model, ids = small_model(seed=63), documents(n=7, seed=64)
    x, query = ids[:, :-1], 11
    probe = KnockOuts(model, ids, query, batch_size=3)
    donors = torch.tensor([3, 4, 5, 6, 0, 1, 2])
    with torch.no_grad():
        mlp_rows = by_hand(model, x, at)[3][1][donors]
    head_rows = own_outputs(model, x, 0, 2, at)[donors]

    def mlp_hook(_module, _args, output):
        output = output.clone()
        output[:, at] = mlp_rows
        return output

    handle = model.blocks[1].mlp.register_forward_hook(mlp_hook)
    try:
        want = torch.log_softmax(hand_patch(model, x, 0, 2, at, head_rows)[:, query].double(), dim=-1)
    finally:
        handle.remove()
    for shortcut in (None, False):
        got = probe.log_probs((0, 2), mlps=[1], at=at, donors=donors, shortcut=shortcut)
        assert float((got - want).abs().max()) < 1e-5
    assert float((want - probe.log_probs((0, 2), at=at, donors=donors)).abs().max()) > 1e-6   # the MLP added something
    assert no_hooks(model)


def test_an_mlp_as_its_own_donor_and_a_single_layer_number():
    model, ids = small_model(seed=65), documents(seed=66)
    probe = KnockOuts(model, ids, 10)
    before = probe.surprisal()
    assert probe.surprisal(mlps=[0, 1, 2], at=6, donors=torch.arange(6)) == pytest.approx(before, abs=1e-5)
    assert probe.surprisal(mlps=1, at=6) == probe.surprisal(mlps=[1], at=6) == probe.surprisal(mlps=(1, 1), at=6)
    assert probe.surprisal(mlps=[]) == before and probe.surprisal() == before      # nothing listed: the model as it is
    assert probe.surprisal(mlps=[1]) != before                                     # at the query by default


def test_mlp_refusals():
    model, ids = small_model(), documents()
    probe = KnockOuts(model, ids, 10)
    for kw, says in [
        ({"mlps": [7]}, "no MLP in layer 7"),
        ({"mlps": [-1]}, "no MLP in layer -1"),
        ({"mlps": ["first"]}, "layer numbers"),
        ({"mlps": [0], "at": 11}, "cannot reach the answer"),
        ({"mlps": [0], "replace": "median"}, "replace must be one of"),
        ({"mlps": [0], "donors": torch.arange(5)}, "one document index per document"),
        ({"mlps": [0], "values": {(0, 1): torch.zeros(6)}}, "an MLP is replaced by its average"),
        ({"mlps": [0], "replace": "zero", "donors": torch.arange(6)}, "give one way"),
    ]:
        with pytest.raises(ValueError, match=says):
            probe.log_probs(**kw)
    assert no_hooks(model)
    laid_out_differently = small_model(seed=67)
    block = laid_out_differently.blocks[1]
    original = block.forward
    block.forward = lambda x: original(x) * 1.5
    with pytest.raises(ValueError, match="do not add up"):
        KnockOuts(laid_out_differently, ids, 10).surprisal(mlps=[0], at=4)
    assert no_hooks(laid_out_differently)

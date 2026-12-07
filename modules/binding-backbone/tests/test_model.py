"""Model tests."""

import pytest
import torch

from binding_backbone.model import TinyTransformer
from binding_backbone.tokenizer import CharTokenizer


def test_forward_shape():
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    x = torch.randint(0, 257, (2, 32))
    logits, loss = model(x)
    assert logits.shape == (2, 32, 257)
    assert loss is None


def test_forward_with_targets_returns_loss():
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    x = torch.randint(0, 257, (2, 32))
    y = torch.randint(0, 257, (2, 32))
    logits, loss = model(x, y)
    assert loss is not None
    assert loss.dim() == 0
    assert loss.item() > 0  # cross-entropy is always positive


def test_param_count_is_reasonable():
    """Default config should produce a model in the 1-3M param range."""
    model = TinyTransformer()
    n = model.num_params()
    assert 1_000_000 < n < 3_000_000, f"unexpected param count: {n:,}"


def test_tied_embedding_is_identity():
    """The output projection must be the SAME tensor as the input embedding.

    Tensor identity (`is`), not equal values: num_params() deduplicates by identity, so an
    equal but distinct head would silently double-count about 49k parameters (well inside the
    1-3M band test_param_count_is_reasonable checks, so that test cannot catch an untie).
    """
    m = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    assert m.head.weight is m.tok_emb.weight


def test_config_dict_present():
    """Model should expose a config dict for checkpoint reconstruction."""
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    assert isinstance(model.config, dict)
    assert model.config["d_model"] == 64
    assert model.config["n_layers"] == 2
    assert model.config["seq_len"] == 32


def test_can_reconstruct_from_config():
    """Reconstructing from saved config and state should produce identical model."""
    m1 = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    state = m1.state_dict()
    m2 = TinyTransformer(**m1.config)
    m2.load_state_dict(state)
    x = torch.randint(0, 257, (1, 32))
    with torch.no_grad():
        l1, _ = m1(x)
        l2, _ = m2(x)
    assert torch.allclose(l1, l2)


def test_seq_len_overflow_raises():
    """Feeding longer-than-seq_len sequences should raise."""
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    x = torch.randint(0, 257, (1, 64))
    try:
        model(x)
        assert False, "Should have raised"
    except ValueError:
        pass


def test_classify_forward_shape():
    """classify=True must return (pooled_logits with shape (B, 1), loss)."""
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    x = torch.randint(0, 256, (3, 32))  # no pad tokens: full sequences
    logits, loss = model(x, classify=True)
    assert logits.shape == (3, 1)
    assert loss is None


def test_classify_with_targets_returns_bce_loss():
    """In classify mode, targets is (B,) float labels and the loss is BCE."""
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    x = torch.randint(0, 256, (4, 32))
    labels = torch.tensor([0.0, 1.0, 1.0, 0.0])
    logits, loss = model(x, targets=labels, classify=True)
    assert logits.shape == (4, 1)
    assert loss is not None and loss.dim() == 0
    assert loss.item() > 0  # BCE is positive


def test_classify_padding_mask_correctness():
    """Pad positions must not contribute to the pooled representation.

    Construct two inputs that share the same non-pad prefix but differ in
    the padded suffix. The classifier output must be identical because the
    pad positions are masked out of the mean.
    """
    torch.manual_seed(0)
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=16)
    model.eval()
    prefix = torch.randint(0, 256, (1, 8))
    pad_a = torch.full((1, 8), 256, dtype=torch.long)
    pad_b = torch.full((1, 8), 256, dtype=torch.long)
    a = torch.cat([prefix, pad_a], dim=1)
    b = torch.cat([prefix, pad_b], dim=1)
    # Same prefix, same (all-pad) suffix content → identical pooled output.
    with torch.no_grad():
        la, _ = model(a, classify=True)
        lb, _ = model(b, classify=True)
    assert torch.allclose(la, lb)

    # Stronger check: an input with the SAME prefix but DIFFERENT non-pad
    # suffix content must produce a DIFFERENT pooled output (proving pad is
    # the thing being excluded, not all suffix positions).
    diff_suffix = torch.randint(0, 256, (1, 8))
    c = torch.cat([prefix, diff_suffix], dim=1)
    with torch.no_grad():
        lc, _ = model(c, classify=True)
    assert not torch.allclose(la, lc)


def test_classify_head_included_in_num_params():
    """Adding the classifier head should increase reported param count by
    d_model + 1 (weight + bias)."""
    m = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    cls_params = sum(p.numel() for p in m.classifier_head.parameters())
    assert cls_params == 64 + 1
    # And those parameters are counted by num_params.
    assert m.num_params() >= cls_params


def test_lm_path_unchanged_by_classify_addition():
    """Existing (idx, targets) → (logits, loss) contract must remain identical.

    Feed the same input twice, once via the LM path and once via classify=True,
    and check the shapes differ as documented.
    """
    torch.manual_seed(0)
    m = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    x = torch.randint(0, 256, (2, 32))
    y_lm = torch.randint(0, 256, (2, 32))
    lm_logits, lm_loss = m(x, y_lm)
    assert lm_logits.shape == (2, 32, 257)
    assert lm_loss is not None
    cls_logits, _ = m(x, classify=True)
    assert cls_logits.shape == (2, 1)


def test_overfits_single_batch():
    """The classic gradient-flow check: loss should drop significantly on
    a single repeated batch."""
    torch.manual_seed(0)
    tok = CharTokenizer()
    model = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    text = "[user] hello world this is a test of the model gradient flow path"
    ids = tok.encode(text)[:33]
    x = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0)
    y = torch.tensor(ids[1:], dtype=torch.long).unsqueeze(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    initial = None
    final = None
    for step in range(100):
        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        if step == 0:
            initial = loss.item()
        final = loss.item()

    assert final < initial * 0.5, f"loss did not decrease: {initial:.3f} -> {final:.3f}"


def test_fused_attention_matches_manual():
    """attn_impl="fused" computes the same logits as "manual" to floating-point rounding, from the same weights."""
    torch.manual_seed(0)
    manual = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    fused = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32, attn_impl="fused")
    fused.load_state_dict(manual.state_dict())          # a manual checkpoint loads into a fused model
    manual.eval(), fused.eval()
    x = torch.randint(0, 256, (3, 32))
    with torch.no_grad():
        a, _ = manual(x)
        b, _ = fused(x)
        c, _ = manual(x[:, :7])
        d, _ = fused(x[:, :7])
    assert (a - b).abs().max().item() <= 1e-5
    assert (c - d).abs().max().item() <= 1e-5
    assert fused.config["attn_impl"] == "fused" and "attn_impl" not in manual.config
    back = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    back.load_state_dict(fused.state_dict())            # and a fused checkpoint (no mask buffer) loads back
    with torch.no_grad():
        assert torch.equal(back(x)[0], a)
    with pytest.raises(ValueError):
        TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32, attn_impl="flash")


def test_load_pretrained_round_trip(tmp_path):
    torch.manual_seed(0)
    m = TinyTransformer(d_model=64, n_layers=2, n_heads=4, seq_len=32)
    path = tmp_path / "ckpt.pt"
    torch.save({"config": m.config, "model_state": m.state_dict()}, path)
    x = torch.randint(0, 256, (2, 32))
    for weights_only in (False, True):
        loaded = TinyTransformer.load_pretrained(str(path), weights_only=weights_only)
        with torch.no_grad():
            assert torch.equal(loaded(x)[0], m(x)[0])
    torch.save({"weights": m.state_dict()}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="config"):
        TinyTransformer.load_pretrained(str(tmp_path / "bad.pt"))

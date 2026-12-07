"""Tokenizer tests."""

import pytest

from binding_backbone.tokenizer import CharTokenizer


def test_ascii_round_trip():
    tok = CharTokenizer()
    text = "Hello, world! 123"
    assert tok.decode(tok.encode(text)) == text


def test_empty_string():
    tok = CharTokenizer()
    assert tok.encode("") == []
    assert tok.decode([]) == ""


def test_utf8_multibyte_round_trip():
    tok = CharTokenizer()
    text = "héllo — 你好"
    assert tok.decode(tok.encode(text)) == text


def test_decode_drops_pad():
    tok = CharTokenizer()
    text = "abc"
    ids = tok.encode(text) + [tok.PAD_ID, tok.PAD_ID]
    assert tok.decode(ids) == text


def test_encode_returns_bytes_in_range():
    tok = CharTokenizer()
    ids = tok.encode("Hello")
    for x in ids:
        assert 0 <= x < 256


def test_canonical_session_round_trip():
    """The canonical format with brackets and tags should round-trip cleanly."""
    tok = CharTokenizer()
    text = '[user] hi\n[claude] hello\n[tool_use:view] {"path": "foo.py"}'
    assert tok.decode(tok.encode(text)) == text


def test_vocab_size_constant():
    """VOCAB_SIZE matches what model.py expects (257)."""
    assert CharTokenizer.VOCAB_SIZE == 257
    assert CharTokenizer.PAD_ID == 256


def test_bytes_are_encoded_as_they_are():
    tok = CharTokenizer()
    text = "héllo"
    assert tok.encode(text.encode("utf-8")) == tok.encode(text)
    assert tok.encode(bytearray(b"ab")) == [97, 98]
    assert tok.encode(b"\xff\x00") == [255, 0]          # not valid UTF-8: still scored byte by byte


@pytest.mark.parametrize("bad", [123, None, [104, 105]])
def test_encode_refuses_other_types(bad):
    with pytest.raises(TypeError):
        CharTokenizer().encode(bad)

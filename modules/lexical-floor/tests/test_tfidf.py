"""lexical_floor.tfidf: the hashed TF-IDF analyzers, the on-disk store, the idf and unit-length invariants."""

import numpy as np
import pytest

from lexical_floor import tfidf


def test_word_analyzer_drops_json_punctuation_char_keeps_it():
    text = '{"file_path": "src/a.py", "n": 3}'
    words = tfidf.analyze(text, "word", (1, 1))
    assert words == ["file_path", "src", "a", "py", "n", "3"]
    assert not any(ch in " ".join(words) for ch in '{}":/,')
    chars = tfidf.analyze(text, "char", (3, 3))
    assert '{"f' in chars and '": ' in chars and "py\"" in chars
    assert tfidf.analyze("Ab cd", "word", (1, 2)) == ["ab", "cd", "ab cd"]
    assert tfidf.analyze("Ab", "char", (2, 3), lowercase=False) == ["Ab"]
    with pytest.raises(ValueError):
        tfidf.analyze("x", "bytes", (1, 1))


def test_hashing_is_stable_and_seeded():
    a = tfidf.hash_token("Exit", 1 << 16, seed=0)
    assert a == tfidf.hash_token("Exit", 1 << 16, seed=0) and 0 <= a < (1 << 16)
    assert tfidf.hash_token("Exit", 1 << 16, seed=1) != a or tfidf.hash_token("code", 1 << 16, seed=1) != tfidf.hash_token("code", 1 << 16, seed=0)
    cols, vals = tfidf.hashed_counts(["a", "b", "a", "c", "a"], 1 << 10)
    assert list(cols) == sorted(cols) and len(cols) == 3
    assert vals[list(cols).index(tfidf.hash_token("a", 1 << 10))] == 3.0
    assert cols.dtype == np.int32 and vals.dtype == np.float32
    c0, v0 = tfidf.hashed_counts([], 8)
    assert c0.size == 0 and v0.size == 0


def test_idf_monotone_in_df_and_smooth():
    df = np.array([0, 1, 5, 50, 100])
    idf = tfidf.idf_from_df(df, n_docs=100)
    assert all(idf[i] > idf[i + 1] for i in range(len(idf) - 1))
    assert abs(idf[-1] - (np.log(101 / 101) + 1.0)) < 1e-6 and idf[0] > 1.0
    assert idf.dtype == np.float32


def test_store_round_trip_df_and_transform_l2(tmp_path):
    dim = 1 << 14                                                   # large enough that the 7 test tokens do not collide
    docs = ["grep foo bar", "Exit code 1", "", "grep foo", "foo foo foo"]
    st = tfidf.CsrStore(tmp_path, "w1", dim=dim, meta={"analyzer": "word"})
    for d in docs:
        cols, vals = tfidf.vectorize_text(d, "word", (1, 1), dim)
        st.append(cols, vals)
    rd = st.finalize()
    assert rd.n_rows == 5 and rd.meta == {"analyzer": "word"} and rd.dim == dim
    assert rd.row(2)[0].size == 0                                   # the empty doc
    cols4, vals4 = rd.row(4)
    assert cols4.size == 1 and vals4[0] == 3.0                     # "foo" x3 -> one column, count 3
    df = tfidf.document_frequency(rd, [0, 1, 3, 4])
    assert df[tfidf.hash_token("foo", dim)] == 3 and df[tfidf.hash_token("exit", dim)] == 1 and df.sum() == 3 + 3 + 2 + 1
    idf = tfidf.idf_from_df(df, 4)
    indptr, indices, data = rd.rows([0, 2, 4])
    assert list(indptr) == [0, 3, 3, 4]
    vals = tfidf.transform_rows(indptr, indices, data, idf)
    norms = tfidf.l2_norms_check(indptr, vals)
    assert abs(norms[0] - 1.0) < 1e-6 and norms[1] == 0.0 and abs(norms[2] - 1.0) < 1e-6
    # sublinear tf: the count-3 cell equals 1 + log 3 before idf/l2
    raw = tfidf.transform_rows(np.array([0, 1]), rd.row(4)[0], rd.row(4)[1], np.ones(dim, np.float32))
    assert abs(raw[0] - 1.0) < 1e-6                                 # single cell rows normalise to 1
    # reopening in read mode gives the same rows
    again = tfidf.CsrStore(tmp_path, "w1", mode="r")
    assert again.nnz == rd.nnz and list(again.row(0)[0]) == list(rd.row(0)[0])


def test_store_rejects_misuse(tmp_path):
    with pytest.raises(ValueError):
        tfidf.CsrStore(tmp_path, "x", mode="w")
    st = tfidf.CsrStore(tmp_path, "x", dim=8)
    with pytest.raises(ValueError):
        st.append(np.array([1, 2]), np.array([1.0]))
    rd = st.finalize()
    with pytest.raises(RuntimeError):
        rd.append(np.array([1]), np.array([1.0]))
    assert rd.n_rows == 0 and rd.nnz == 0


def test_analyze_refuses_a_bad_ngram_range():
    for bad in [(0, 2), (4, 3), (3,), (2.0, 3), "34", None]:
        with pytest.raises(ValueError, match="n_range must be"):
            tfidf.analyze("abcdef", "char", bad)
    assert tfidf.analyze("abc", "char", (np.int64(2), 2)) == ["ab", "bc"]
    with pytest.raises(ValueError, match="unknown analyzer"):
        tfidf.analyze("abc", "byte", (1, 2))


def test_gather_index_equals_one_arange_per_row():
    rng = np.random.default_rng(0)
    for _ in range(50):
        lens = rng.integers(0, 6, size=int(rng.integers(1, 30)))
        starts = rng.integers(0, 100, size=len(lens))
        indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        want = np.concatenate([np.arange(s, s + k) for s, k in zip(starts, lens)]).astype(np.int64)
        got = tfidf.gather_index(starts, lens, indptr)
        assert got.dtype == np.int64 and np.array_equal(got, want)


def test_hashed_counts_equal_hashing_every_token_one_by_one():
    """The earlier implementation, verbatim: one hash_token call per token, then np.unique with counts."""
    def earlier(tokens, dim, seed=0):
        cols = np.fromiter((tfidf.hash_token(t, dim, seed) for t in tokens), dtype=np.int64)
        if cols.size == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        uniq, counts = np.unique(cols, return_counts=True)
        return uniq.astype(np.int32), counts.astype(np.float32)
    texts = ["", "a", "cat src/main.py", "é½ ünïcode ✓ text", "aaaa aaaa aaaa", "x" * 600]
    for t in texts:
        for dim, seed in ((1 << 18, 0), (7, 3), (1, 0)):
            toks = tfidf.analyze(t, "char", (3, 4))
            a, b = earlier(toks, dim, seed), tfidf.hashed_counts(toks, dim, seed)
            assert a[0].dtype == b[0].dtype and a[1].dtype == b[1].dtype
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])

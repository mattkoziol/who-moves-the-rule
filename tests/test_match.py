import numpy as np
import pandas as pd
from match import attention, calibrate, chunks, citations, section_acc


def test_chunks_cover_text_with_overlap():
    t = "x" * 2500
    c = chunks(t, size=1200, overlap=200)
    assert [len(s) for s in c] == [1200, 1200, 500]
    assert chunks("short", size=1200) == ["short"]
    assert chunks("") == []


def test_citations_only_known_sections():
    t = "We oppose § 141.61(c) and 40 CFR 141.903, and section 141.999 is fine; also 141.2."
    assert citations(t, r"14[12]\.\d{1,3}", {"141.61", "141.903", "141.2"}) == {"141.61", "141.903"}
    v = "Revise §§ 86.1811-27 and 1036.104(a)."
    assert citations(v, r"(?:86|1036)\.\d{1,4}(?:-\d{2})?", {"86.1811-27", "1036.104"}) == {"86.1811-27", "1036.104"}


def test_section_acc_counts_distinct_sections():
    scores = np.array([[0.9, 0.8, 0.1], [0.1, 0.2, 0.9]])
    secs = ["a", "a", "b"]
    assert section_acc(scores, secs, ["a", "a"], k=1) == 0.5
    assert section_acc(scores, secs, ["a", "a"], k=2) == 1.0


def test_calibrate_picks_lowest_threshold_with_precision():
    top = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    ok = np.array([True, True, False, False, False])
    assert calibrate(top, ok, precision=0.6) == 0.7


def test_attention_counts_campaign_once_by_type():
    m = pd.DataFrame({"comment_id": ["c1", "c2", "c3", "c3"], "para_id": ["p1", "p1", "p1", "p2"]})
    c = pd.DataFrame({"comment_id": ["c1", "c2", "c3"], "commenter": ["k1", "k1", "k2"],
                      "ctype": ["individual", "individual", "advocacy"], "dup_count": [5, 1, 1]})
    a = attention(m, c, ["p1", "p2", "p3"]).set_index("para_id")
    assert a.loc["p1", "attention"] == 2 and a.loc["p1", "att_individual"] == 1 and a.loc["p1", "att_advocacy"] == 1
    assert a.loc["p1", "people"] == 6  # commenter k1 counts once (largest copy count), plus k2
    assert a.loc["p3", "attention"] == 0


def test_comment_chunks_drop_repeats_and_cap():
    from match import comment_chunks
    letter = "Dear Administrator Regan, I support strong standards for clean cars and trucks now. " * 14
    text = (letter[:1000] + " Signed, Person ") * 50
    c = comment_chunks(text, cap=300_000)
    assert len(c) < 5
    assert len(comment_chunks("y" * 1_000_000, cap=300_000)) <= 300


def test_hybrid_rewards_distinctive_peaks():
    from match import hybrid
    flat = np.array([[0.50, 0.51, 0.50, 0.49]])
    peak = np.array([[0.20, 0.90, 0.20, 0.20]])
    h = hybrid(np.vstack([flat, peak]), np.vstack([flat, peak]))
    assert h.shape == (2, 4) and h[1].max() > h[0].max()
    assert h[1].argmax() == 1


def test_citation_attention_counts_commenters_per_section_by_type():
    from match import citation_attention
    cites = pd.DataFrame({"comment_id": ["c1", "c1", "c2", "c3"], "section": ["s1", "s2", "s1", "s1"]})
    c = pd.DataFrame({"comment_id": ["c1", "c2", "c3"], "commenter": ["k1", "k1", "k2"],
                      "ctype": ["regulated_industry", "regulated_industry", "advocacy"], "dup_count": [1, 1, 1]})
    p = pd.DataFrame({"para_id": ["p1", "p2", "p3"], "section": ["s1", "s1", "s3"]})
    a = citation_attention(cites, c, p).set_index("para_id")
    assert a.loc["p1", "cite_attention"] == 2 and a.loc["p2", "cite_regulated_industry"] == 1
    assert a.loc["p3", "cite_attention"] == 0


def test_pfas_placeholder_section_is_citable():
    from config import RULES
    t = "Proposed § 141.XX(b) should allow grandfathered data, and 40 CFR 141.61 is fine."
    assert citations(t, RULES["pfas"]["cfr"], {"141.XX", "141.61"}) == {"141.XX", "141.61"}


def test_embedding_store_embeds_only_new_texts_and_keeps_order(tmp_path):
    from match import EmbeddingStore
    calls = []

    def fake(texts, prefix):
        calls.append(list(texts))
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)

    s = EmbeddingStore(tmp_path, embed_fn=fake)
    a = s.get(["aa", "b"], "q: ")
    b = EmbeddingStore(tmp_path, embed_fn=fake).get(["b", "cccc", "aa"], "q: ")
    assert calls == [["aa", "b"], ["cccc"]]
    assert b[:, 0].tolist() == [1, 4, 2] and np.allclose(a[0], b[2])


def test_rule_scale_puts_rules_on_a_common_footing():
    from match import rule_scale
    small = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    big = small * 2 + 10
    assert np.allclose(rule_scale(small, small), rule_scale(big, big))


def test_random_baseline_is_averaged_over_many_draws():
    import numpy as np
    from match import random_section_acc
    secs = ["a", "a", "b", "b"]
    labels = ["a"] * 40
    mean, sd = random_section_acc(len(labels), secs, labels, k=1, draws=400, rng=np.random.default_rng(1))
    assert abs(mean - 0.5) < 0.03 and 0 < sd < 0.15
    mean3, _ = random_section_acc(len(labels), secs, labels, k=3, draws=50, rng=np.random.default_rng(1))
    assert mean3 == 1.0


def test_cluster_bootstrap_sd_resamples_whole_comments():
    import numpy as np
    from match import cluster_bootstrap_sd
    assert cluster_bootstrap_sd(np.ones(6, bool), ["a", "a", "b", "b", "c", "c"]) == 0.0
    # two comments, one always right and one always wrong: resampling comments, not passages, keeps them whole
    hits = np.array([True] * 10 + [False] * 10)
    groups = ["x"] * 10 + ["y"] * 10
    sd = cluster_bootstrap_sd(hits, groups, n=2000, rng=np.random.default_rng(0))
    assert 0.3 < sd < 0.4  # sd of the mean of 2 coin flips = 0.354; passage-level resampling would give ~0.11

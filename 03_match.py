import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from config import RULES
from match import (EmbeddingStore, calibrate, citations, cluster_bootstrap_sd, comment_chunks, hybrid, mask_citations,
                   random_section_acc, rule_scale, section_acc, section_hits)

# keep matches confident enough to be right this much more often than keeping every top match
PRECISION_GAIN = 0.10
np.seterr(all="ignore")  # macOS Accelerate emits spurious matmul warnings
rng = np.random.default_rng(0)


def ollama_embed(texts: list[str], prefix: str) -> np.ndarray:
    def batch(b):
        body = json.dumps({"model": "nomic-embed-text", "input": [prefix + t for t in b], "truncate": True})
        out = subprocess.run(["curl", "-sf", "localhost:11434/api/embed", "-d", "@-"], input=body,
                             capture_output=True, text=True, check=True).stdout
        return np.array(json.loads(out)["embeddings"], dtype=np.float32)

    with ThreadPoolExecutor(2) as ex:
        v = np.vstack(list(ex.map(batch, [texts[i:i + 64] for i in range(0, len(texts), 64)])))
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)


def precision_curve(top: np.ndarray, correct: np.ndarray) -> list[dict]:
    o = np.argsort(-top, kind="stable")
    prec = np.cumsum(correct[o]) / np.arange(1, len(o) + 1)
    return [{"coverage": round(q, 2), "precision": round(float(prec[max(int(q * len(o)) - 1, 0)]), 3)}
            for q in np.linspace(0.05, 1, 20)]


store = EmbeddingStore("data/raw/emb", ollama_embed)
paras = pd.read_parquet("data/paragraphs.parquet")
paras = paras[~paras.placeholder]
comments = pd.read_parquet("data/comments.parquet")
evals, state, pooled_top, pooled_ok, all_cites = {}, {}, [], [], []

for key, r in RULES.items():
    P = paras[paras.rule == key].reset_index(drop=True)
    secs = P["section"].tolist()
    known = set(secs)
    C = comments[(comments.rule == key) & comments.has_text]
    # one text per form-letter group and commenter: co-signed template letters from different orgs all stay
    reps = C.sort_values("n_chars", ascending=False).drop_duplicates(["campaign", "commenter"])
    ch = pd.DataFrame([(cid, c) for cid, t in zip(reps.comment_id, reps.text) for c in comment_chunks(t)],
                      columns=["comment_id", "chunk"])
    ch["cited"] = [citations(c, r["cfr"], known) for c in ch.chunk]
    cites = [(cid, s) for cid, t in zip(C.comment_id, C.text) for s in citations(t, r["cfr"], known)]
    all_cites.append(pd.DataFrame(cites, columns=["comment_id", "section"]).assign(rule=key))
    print(f"{key}: {len(P)} paragraphs, {len(reps)} comment texts, {len(ch):,} chunks, "
          f"{len(cites)} comment-section citations", flush=True)

    pe = store.get(P["text"].tolist(), "search_document: ")
    ce = store.get(ch["chunk"].tolist(), "search_query: ")
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2,
                            max_features=300_000).fit(pd.concat([P["text"], ch["chunk"]]))
    pt = tfidf.transform(P["text"])
    S = hybrid(ce @ pe.T, (tfidf.transform(ch["chunk"]) @ pt.T).toarray())
    all_top = S.max(axis=1)

    lab = ch[ch.cited.str.len() == 1]
    labels = [next(iter(s)) for s in lab.cited]
    masked = [mask_citations(c, r["cfr"]) for c in lab.chunk]
    s_emb = store.get(masked, "search_query: ") @ pe.T
    s_tf = (tfidf.transform(masked) @ pt.T).toarray()
    s_hy = hybrid(s_emb, s_tf)
    ev = {"n_labeled_chunks": len(lab), "n_labeled_comments": int(lab.comment_id.nunique()), "n_sections": len(known)}
    rand = {k: random_section_acc(len(labels), secs, labels, k, rng=rng) for k in (1, 3, 5)}
    ev["random"] = {f"acc@{k}": round(m, 3) for k, (m, _) in rand.items()}
    ev["random_sd"] = {f"acc@{k}": round(sd, 3) for k, (_, sd) in rand.items()}
    for name, s in [("tfidf", s_tf), ("embedding", s_emb), ("hybrid", s_hy)]:
        hits = {k: section_hits(s, secs, labels, k) for k in (1, 3, 5)}
        ev[name] = {f"acc@{k}": round(float(h.mean()), 3) for k, h in hits.items()}
        # spread from resampling whole comments: passages of one letter are not independent
        ev[f"{name}_sd"] = {f"acc@{k}": cluster_bootstrap_sd(h, lab.comment_id.values, rng=rng) for k, h in hits.items()}
    top = rule_scale(s_hy.max(axis=1), all_top)
    ok = np.array([secs[j] == l for j, l in zip(s_hy.argmax(axis=1), labels)])
    ev["curve"] = precision_curve(top, ok)
    pooled_top.append(top)
    pooled_ok.append(ok)
    evals[key] = ev
    print("  ", {k: v for k, v in ev.items() if k != "curve"}, flush=True)
    state[key] = (P, ch, S, rule_scale(all_top, all_top), top, ok)

base_precision = float(np.concatenate(pooled_ok).mean())
target = base_precision + PRECISION_GAIN
thr = calibrate(np.concatenate(pooled_top), np.concatenate(pooled_ok), target)
above = np.concatenate(pooled_top) >= thr
evals["pooled"] = {"threshold": round(thr, 3), "base_precision": round(base_precision, 3),
                   "target_precision": round(target, 3), "labeled_above": int(above.sum()),
                   "labeled_total": int(len(above)),
                   "precision_above": round(float(np.concatenate(pooled_ok)[above].mean()), 3)}
print("pooled:", evals["pooled"])

all_matches = []
for key, (P, ch, S, scaled, top, ok) in state.items():
    best = S.argmax(axis=1)
    keep = scaled >= thr
    m = pd.DataFrame({"rule": key, "comment_id": ch.comment_id[keep].values, "para_id": P.para_id.values[best[keep]],
                      "score": scaled[keep].round(3), "chunk": ch.chunk[keep].str[:600].values})
    m = m.sort_values("score", ascending=False).drop_duplicates(["comment_id", "para_id"])
    all_matches.append(m)
    sel = top >= thr
    evals[key].update({"chunks_matched": int(keep.sum()), "chunks_total": int(len(keep)),
                       "labeled_above": int(sel.sum()),
                       "precision_above": round(float(ok[sel].mean()), 3) if sel.any() else None})
    print(f"{key}: {keep.sum():,}/{len(S):,} chunks matched -> {len(m):,} comment-paragraph pairs, "
          f"{m.para_id.nunique()}/{len(P)} paragraphs; labeled above cutoff {sel.sum()}, "
          f"precision {evals[key]['precision_above']}")

pd.concat(all_matches, ignore_index=True).to_parquet("data/matches.parquet", index=False)
pd.concat(all_cites, ignore_index=True).drop_duplicates().to_parquet("data/citations.parquet", index=False)
Path("data/match_eval.json").write_text(json.dumps(evals, indent=1))

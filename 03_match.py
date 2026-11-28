import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from config import RULES
from match import calibrate, citations, comment_chunks, hybrid, mask_citations, section_acc

EMB_DIR = Path("data/raw/emb")
PRECISION = 0.35
np.seterr(all="ignore")  # macOS Accelerate emits spurious matmul warnings
rng = np.random.default_rng(0)


def embed(texts: list[str], prefix: str) -> np.ndarray:
    def batch(b):
        body = json.dumps({"model": "nomic-embed-text", "input": [prefix + t for t in b], "truncate": True})
        out = subprocess.run(["curl", "-sf", "localhost:11434/api/embed", "-d", "@-"], input=body,
                             capture_output=True, text=True, check=True).stdout
        return np.array(json.loads(out)["embeddings"], dtype=np.float32)

    batches = [texts[i:i + 64] for i in range(0, len(texts), 64)]
    with ThreadPoolExecutor(2) as ex:
        parts = list(ex.map(batch, batches))
    v = np.vstack(parts) if parts else np.zeros((0, 768), np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)


def cached_embed(name: str, texts: list[str], prefix: str) -> np.ndarray:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    f = EMB_DIR / f"{name}.npy"
    if f.exists():
        v = np.load(f)
        if len(v) == len(texts):
            return v.astype(np.float32)
    v = embed(texts, prefix)
    np.save(f, v.astype(np.float16))
    return v


def precision_curve(top: np.ndarray, correct: np.ndarray) -> list[dict]:
    o = np.argsort(-top, kind="stable")
    prec = np.cumsum(correct[o]) / np.arange(1, len(o) + 1)
    return [{"coverage": round(q, 2), "precision": round(float(prec[max(int(q * len(o)) - 1, 0)]), 3)}
            for q in np.linspace(0.05, 1, 20)]


paras = pd.read_parquet("data/paragraphs.parquet")
comments = pd.read_parquet("data/comments.parquet")
evals, state, pooled_top, pooled_ok, all_cites = {}, {}, [], [], []

for key, r in RULES.items():
    P = paras[paras.rule == key].reset_index(drop=True)
    secs = P["section"].tolist()
    known = set(secs)
    C = comments[(comments.rule == key) & comments.has_text]
    reps = C.sort_values("n_chars", ascending=False).drop_duplicates("campaign")
    ch = pd.DataFrame([(cid, c) for cid, t in zip(reps.comment_id, reps.text) for c in comment_chunks(t)],
                      columns=["comment_id", "chunk"])
    ch["cited"] = [citations(c, r["cfr"], known) for c in ch.chunk]
    # citations anywhere in the full comment, not just the embedded chunks
    cites = [(cid, s) for cid, t in zip(C.comment_id, C.text) for s in citations(t, r["cfr"], known)]
    all_cites.append(pd.DataFrame(cites, columns=["comment_id", "section"]).assign(rule=key))
    print(f"{key}: {len(P)} paragraphs, {len(reps)} comments after dedup, {len(ch):,} chunks, "
          f"{len(cites)} comment-section citations", flush=True)

    pe = cached_embed(f"{key}_paras", P["text"].tolist(), "search_document: ")
    ce = cached_embed(f"{key}_chunks", ch["chunk"].tolist(), "search_query: ")
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2,
                            max_features=300_000).fit(pd.concat([P["text"], ch["chunk"]]))
    pt = tfidf.transform(P["text"])

    lab = ch[ch.cited.str.len() == 1]
    labels = [next(iter(s)) for s in lab.cited]
    masked = [mask_citations(c, r["cfr"]) for c in lab.chunk]
    s_emb = cached_embed(f"{key}_labeled", masked, "search_query: ") @ pe.T
    s_tf = (tfidf.transform(masked) @ pt.T).toarray()
    s_hy = hybrid(s_emb, s_tf)
    ev = {"n_labeled_chunks": len(lab), "n_labeled_comments": int(lab.comment_id.nunique()), "n_sections": len(known)}
    for name, s in [("random", rng.random(s_emb.shape)), ("tfidf", s_tf), ("embedding", s_emb), ("hybrid", s_hy)]:
        ev[name] = {f"acc@{k}": round(section_acc(s, secs, labels, k), 3) for k in (1, 3, 5)}
    top, ok = s_hy.max(axis=1), np.array([secs[j] == l for j, l in zip(s_hy.argmax(axis=1), labels)])
    ev["curve"] = precision_curve(top, ok)
    pooled_top.append(top)
    pooled_ok.append(ok)
    evals[key] = ev
    print("  ", {k: v for k, v in ev.items() if k != "curve"}, flush=True)

    S = hybrid(ce @ pe.T, (tfidf.transform(ch["chunk"]) @ pt.T).toarray())
    state[key] = (P, ch, S)

thr = calibrate(np.concatenate(pooled_top), np.concatenate(pooled_ok), PRECISION)
pooled = np.concatenate(pooled_top) >= thr
evals["pooled"] = {"threshold": round(thr, 3), "target_precision": PRECISION,
                   "labeled_above": int(pooled.sum()), "labeled_total": int(len(pooled)),
                   "precision_above": round(float(np.concatenate(pooled_ok)[pooled].mean()), 3)}
print("pooled:", evals["pooled"])

all_matches = []
for key, (P, ch, S) in state.items():
    best = S.argmax(axis=1)
    score = S[np.arange(len(S)), best]
    keep = score >= thr
    m = pd.DataFrame({"rule": key, "comment_id": ch.comment_id[keep].values, "para_id": P.para_id.values[best[keep]],
                      "score": score[keep].round(3), "chunk": ch.chunk[keep].str[:600].values})
    m = m.sort_values("score", ascending=False).drop_duplicates(["comment_id", "para_id"])
    all_matches.append(m)
    evals[key]["chunks_matched"] = int(keep.sum())
    print(f"{key}: {keep.sum():,}/{len(S):,} chunks matched -> {len(m):,} comment-paragraph pairs, "
          f"{m.para_id.nunique()}/{len(P)} paragraphs")

pd.concat(all_matches, ignore_index=True).to_parquet("data/matches.parquet", index=False)
pd.concat(all_cites, ignore_index=True).drop_duplicates().to_parquet("data/citations.parquet", index=False)
Path("data/match_eval.json").write_text(json.dumps(evals, indent=1))

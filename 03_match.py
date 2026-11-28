import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from config import RULES
from match import attention, calibrate, citations, comment_chunks, mask_citations, section_acc

EMB_DIR = Path("data/raw/emb")
PRECISION = 0.5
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


paras = pd.read_parquet("data/paragraphs.parquet")
comments = pd.read_parquet("data/comments.parquet")
evals, all_matches, all_att = {}, [], []

for key, r in RULES.items():
    P = paras[paras.rule == key].reset_index(drop=True)
    secs = P["section"].tolist()
    known = set(secs)
    C = comments[(comments.rule == key) & comments.has_text]
    reps = C.sort_values("n_chars", ascending=False).drop_duplicates("campaign")
    ch = pd.DataFrame([(cid, c) for cid, t in zip(reps.comment_id, reps.text) for c in comment_chunks(t)],
                      columns=["comment_id", "chunk"])
    ch["cited"] = [citations(c, r["cfr"], known) for c in ch.chunk]
    print(f"{key}: {len(P)} paragraphs, {len(reps)} campaign-deduplicated comments, {len(ch):,} chunks, "
          f"{(ch.cited.str.len() > 0).sum()} citing chunks", flush=True)

    pe = cached_embed(f"{key}_paras", P["text"].tolist(), "search_document: ")
    ce = cached_embed(f"{key}_chunks", ch["chunk"].tolist(), "search_query: ")
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2,
                            max_features=300_000).fit(pd.concat([P["text"], ch["chunk"]]))
    pt = tfidf.transform(P["text"])

    lab = ch[ch.cited.str.len() == 1].copy()
    lab["label"] = lab.cited.map(lambda s: next(iter(s)))
    masked = [mask_citations(c, r["cfr"]) for c in lab.chunk]
    s_emb = cached_embed(f"{key}_labeled", masked, "search_query: ") @ pe.T
    s_tf = (tfidf.transform(masked) @ pt.T).toarray()
    s_rnd = rng.random(s_emb.shape)
    labels = lab["label"].tolist()
    ev = {"n_labeled_chunks": len(lab), "n_labeled_comments": int(lab.comment_id.nunique()),
          "n_sections": len(known)}
    for name, s in [("random", s_rnd), ("tfidf", s_tf), ("embedding", s_emb)]:
        ev[name] = {f"acc@{k}": round(section_acc(s, secs, labels, k), 3) for k in (1, 3, 5)}
    top = s_emb.max(axis=1)
    correct = np.array([secs[j] == l for j, l in zip(s_emb.argmax(axis=1), labels)])
    thr = calibrate(top, correct, PRECISION)
    ev["threshold"] = round(thr, 4)
    ev["chunks_above_threshold"] = int((top >= thr).sum())
    evals[key] = ev
    print("  ", json.dumps(ev), flush=True)

    # each chunk points at its best paragraph when similar enough; a citation points at the best paragraph in that section
    S = ce @ pe.T
    best = S.argmax(axis=1)
    keep = S[np.arange(len(S)), best] >= thr
    m = pd.DataFrame({"comment_id": ch.comment_id[keep].values, "para_idx": best[keep],
                      "score": S[np.arange(len(S)), best][keep], "chunk": ch.chunk[keep].values, "via": "similarity"})
    cite_rows = []
    sec_idx = {s: np.where(np.array(secs) == s)[0] for s in known}
    for i in np.where(ch.cited.str.len() > 0)[0]:
        for s in ch.cited.iat[i]:
            j = sec_idx[s][S[i, sec_idx[s]].argmax()]
            cite_rows.append((ch.comment_id.iat[i], j, S[i, j], ch.chunk.iat[i], "citation"))
    m = pd.concat([m, pd.DataFrame(cite_rows, columns=m.columns)], ignore_index=True)
    m["para_id"] = P["para_id"].values[m.para_idx]
    m = m.sort_values("score", ascending=False).drop_duplicates(["comment_id", "para_id"]).drop(columns="para_idx")
    m.insert(0, "rule", key)
    all_matches.append(m)
    a = attention(m, C, P["para_id"].tolist())
    all_att.append(a)
    print(f"   {len(m):,} comment-paragraph matches; paragraphs with any attention: {(a.attention > 0).sum()}/{len(a)}")

pd.concat(all_matches, ignore_index=True).assign(chunk=lambda d: d.chunk.str[:600]).to_parquet(
    "data/matches.parquet", index=False)
pd.concat(all_att, ignore_index=True).to_parquet("data/attention.parquet", index=False)
Path("data/match_eval.json").write_text(json.dumps(evals, indent=1))

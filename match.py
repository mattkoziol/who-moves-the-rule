import re
import zlib

import numpy as np
import pandas as pd

from classify import TYPES

PREFIX = r"(?:§§?|\bsections?\b|\bsec\.|\bCFR\b|\bpart\b)"


def chunks(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    if not text:
        return []
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]


def comment_chunks(text: str, cap: int = 300_000, size: int = 1200, overlap: int = 200) -> list[str]:
    """Chunks of the first `cap` characters, skipping chunks that repeat earlier ones (petition copies)."""
    seen, out = set(), []
    for ch in chunks(text[:cap], size, overlap):
        w = re.findall(r"[a-z]+", ch.lower())[1:-1]
        key = tuple(sorted({zlib.crc32(" ".join(w[i:i + 3]).encode()) for i in range(len(w) - 2)})[:8])
        if key not in seen:
            seen.add(key)
            out.append(ch)
    return out


def citations(text: str, num: str, known: set[str]) -> set[str]:
    run = re.compile(rf"{PREFIX}\s*((?:{num})(?:\([a-z0-9]+\))*(?:\s*(?:,|and|or|through|,\s*and)\s*(?:{num})(?:\([a-z0-9]+\))*)*)",
                     re.I)
    found = set()
    for m in run.finditer(text):
        found.update(re.findall(num, m.group(1)))
    return found & known


def mask_citations(text: str, num: str) -> str:
    return re.sub(num, " ", text)


def section_hits(scores: np.ndarray, para_sections: list[str], labels: list[str], k: int) -> np.ndarray:
    """Per row: is the labeled section among the top k distinct sections of the ranked paragraphs?"""
    secs = np.asarray(para_sections)
    hits = []
    for row, lab in zip(scores, labels):
        seen = []
        for j in np.argsort(-row, kind="stable"):
            if secs[j] not in seen:
                seen.append(secs[j])
                if len(seen) == k:
                    break
        hits.append(lab in seen)
    return np.array(hits, dtype=bool)


def section_acc(scores: np.ndarray, para_sections: list[str], labels: list[str], k: int) -> float:
    return float(section_hits(scores, para_sections, labels, k).mean())


def cluster_bootstrap_sd(hits: np.ndarray, groups, n: int = 1000, rng: np.random.Generator | None = None) -> float:
    """Standard deviation of the hit rate when whole comments (groups) are resampled with replacement."""
    rng = rng or np.random.default_rng(0)
    g = pd.Series(np.asarray(hits, float)).groupby(np.asarray(groups)).agg(["sum", "count"])
    idx = rng.integers(0, len(g), size=(n, len(g)))
    rates = g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1)
    return round(float(rates.std()), 4)


def random_section_acc(n: int, para_sections: list[str], labels: list[str], k: int, draws: int = 200,
                       rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Accuracy of ranking paragraphs at random: mean and standard deviation over many draws (one draw is too noisy
    when only a few dozen passages are labeled)."""
    rng = rng or np.random.default_rng(0)
    accs = [section_acc(rng.random((n, len(para_sections))), para_sections, labels, k) for _ in range(draws)]
    return float(np.mean(accs)), float(np.std(accs))


def calibrate(top: np.ndarray, correct: np.ndarray, precision: float = 0.5) -> float:
    order = np.argsort(-top, kind="stable")
    prec = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.where(prec >= precision)[0]
    return float(top[order][ok[-1]]) if len(ok) else float(top.max())


def attention(matches: pd.DataFrame, comments: pd.DataFrame, para_ids: list[str]) -> pd.DataFrame:
    c = comments.set_index("comment_id")
    camp_type = (comments.sort_values("dup_count", ascending=False).drop_duplicates("commenter")
                 .set_index("commenter")["ctype"])
    m = matches[["comment_id", "para_id"]].drop_duplicates()
    m = m.assign(commenter=c.loc[m.comment_id, "commenter"].values, people=c.loc[m.comment_id, "dup_count"].values)
    m["ctype"] = camp_type.loc[m.commenter].values
    camp = m.drop_duplicates(["para_id", "commenter"])
    out = pd.DataFrame({"para_id": para_ids}).set_index("para_id")
    out["attention"] = camp.groupby("para_id").size()
    for t in TYPES:
        out[f"att_{t}"] = camp[camp.ctype == t].groupby("para_id").size()
    out["people"] = m.groupby(["para_id", "commenter"])["people"].max().groupby("para_id").sum()
    return out.fillna(0).astype(int).reset_index()


def hybrid(emb_scores: np.ndarray, tfidf_scores: np.ndarray) -> np.ndarray:
    """Sum of per-chunk z-scores: high only where a chunk singles out a paragraph under both methods."""
    def z(s):
        return (s - s.mean(axis=1, keepdims=True)) / s.std(axis=1, keepdims=True).clip(1e-9)
    return z(emb_scores) + z(tfidf_scores)


def citation_attention(cites: pd.DataFrame, comments: pd.DataFrame, paras: pd.DataFrame) -> pd.DataFrame:
    c = comments.set_index("comment_id")
    camp_type = (comments.sort_values("dup_count", ascending=False).drop_duplicates("commenter")
                 .set_index("commenter")["ctype"])
    k = cites.assign(commenter=c.loc[cites.comment_id, "commenter"].values).drop_duplicates(["section", "commenter"])
    k["ctype"] = camp_type.loc[k.commenter].values
    out = paras[["para_id", "section"]].copy()
    out["cite_attention"] = out.section.map(k.groupby("section").size())
    for t in TYPES:
        out[f"cite_{t}"] = out.section.map(k[k.ctype == t].groupby("section").size())
    return out.drop(columns="section").fillna(0).astype({col: int for col in out.columns if col.startswith("cite")})


def rule_scale(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Express top scores relative to the rule's own distribution of top scores (median 0, IQR 1), so a rule with
    more paragraphs (whose per-chunk maximum z is larger by construction) gets the same footing as a smaller one."""
    q1, med, q3 = np.quantile(reference, [0.25, 0.5, 0.75])
    return (scores - med) / max(q3 - q1, 1e-9)


class EmbeddingStore:
    """Embeddings cached by sha1(prefix + text), so changed chunk lists only embed what is new."""

    def __init__(self, folder, embed_fn):
        from pathlib import Path
        self.folder, self.embed_fn = Path(folder), embed_fn
        k, v = self.folder / "store_keys.npy", self.folder / "store_vecs.npy"
        self.index = {}
        self.vecs = np.load(v).astype(np.float32) if v.exists() else None
        if k.exists():
            self.index = {key: i for i, key in enumerate(np.load(k))}

    def get(self, texts: list[str], prefix: str) -> np.ndarray:
        import hashlib
        keys = [hashlib.sha1((prefix + t).encode()).hexdigest() for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self.index))
        if missing:
            first = {k: t for k, t in zip(keys, texts)}
            new = np.asarray(self.embed_fn([first[k] for k in missing], prefix), dtype=np.float32)
            start = 0 if self.vecs is None else len(self.vecs)
            self.vecs = new if self.vecs is None else np.vstack([self.vecs, new])
            self.index.update({k: start + i for i, k in enumerate(missing)})
            self.folder.mkdir(parents=True, exist_ok=True)
            np.save(self.folder / "store_keys.npy", np.array(list(self.index)))
            np.save(self.folder / "store_vecs.npy", self.vecs.astype(np.float16))
        if not texts:
            return np.zeros((0, 0 if self.vecs is None else self.vecs.shape[1]), np.float32)
        return self.vecs[[self.index[k] for k in keys]]

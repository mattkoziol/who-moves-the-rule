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


def section_acc(scores: np.ndarray, para_sections: list[str], labels: list[str], k: int) -> float:
    secs = np.asarray(para_sections)
    hits = 0
    for row, lab in zip(scores, labels):
        seen = []
        for j in np.argsort(-row, kind="stable"):
            if secs[j] not in seen:
                seen.append(secs[j])
                if len(seen) == k:
                    break
        hits += lab in seen
    return hits / len(labels)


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
    out["people"] = m.groupby("para_id")["people"].sum()
    return out.fillna(0).astype(int).reset_index()

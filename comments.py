import glob
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

RAW = Path(__file__).parent / "data" / "raw"
BOILERPLATE = re.compile(r"^\s*(see|please see)?\s*(the)?\s*attached( file\(s\)| files?| comments?| letter)?\.?\s*$", re.I)
ORG_WORDS = re.compile(
    r"\b(inc|llc|l\.l\.c|corp|corporation|company|co|ltd|lp|association|assn|council|institute|coalition|alliance|"
    r"foundation|society|network|fund|club|center|centre|department|dept|agency|authority|district|city|county|town|"
    r"township|village|borough|state|states|commonwealth|commission|board|university|college|school|water|waters|"
    r"utility|utilities|services|service|group|partners|federation|league|conference|committee|project|campaign|"
    r"action|trust|office|tribe|tribal|nation|senate|senator|house|congress|representatives|attorney|attorneys|energy|"
    r"motor|motors|automotive|power|electric|industries|international|america|american|national|global|labs?|"
    r"laboratory|laboratories|caucus|cooperative|coop|program|initiative|systems?|public|environmental|health|"
    r"manufacturers|chamber|union|sewer|sanitation|works|plant|consulting|engineers|solutions|technologies|lung)\b",
    re.I)


def submitter_from_title(title: str) -> str:
    t = re.sub(r"^(comment submitted by|mass comment campaign (sponsored|submitted) by)\s+", "", title.strip(), flags=re.I)
    t = re.sub(r"\s*\(no (surname|name) provided\)", "", t, flags=re.I)
    t = re.sub(r"\.?\s*\((web|email|paper|mail|fax)\)\s*$", "", t, flags=re.I)
    t = " ".join(t.split())
    return "Anonymous" if t.lower().startswith("anonymous") else t


def looks_like_org(name: str) -> bool:
    if name == "Anonymous":
        return False
    if ORG_WORDS.search(name) or re.search(r"\([A-Z&.\- ]{2,}\)|&|\d|, [A-Z]{2}\b|\bof\b|\bet al\b", name):
        return True
    words = name.split()
    return len(words) == 1 or len(words) > 4


def org_key(name: str) -> str:
    t = re.sub(r"[\(\[]\s*(part|batch|attachment|volume|vol\.?)\s*\d+\s*(of\s*\d+)?\s*[\)\]]", " ", name, flags=re.I)
    t = re.sub(r"\b(appendix|appendices|attachments?|exhibits?|supplemental|supplement)\b", " ", t, flags=re.I)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def clean_text(raw: str) -> str:
    t = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw or "")).replace("\xa0", " ").split())
    return "" if BOILERPLATE.match(t) else t


def dedup_text(text: str, n: int = 3000) -> str:
    """Letters and digits only, so dot leaders, dashes and email headers cannot dominate similarity."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())[:n]


def campaigns(texts: list[str], threshold: float = 0.8, max_len_ratio: float = 2.0) -> np.ndarray:
    """Form-letter clusters: each cluster is a seed plus every unassigned text similar to that seed (no chaining)
    and of comparable length. Empty texts each get their own id."""
    n = len(texts)
    norm = [dedup_text(t) for t in texts]
    lengths = np.array([max(len(t), 1) for t in texts], dtype=float)
    idx = [i for i, t in enumerate(norm) if len(t) >= 50]
    labels = np.full(n, -1)
    if idx:
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(5, 5), sublinear_tf=True).fit_transform([norm[i] for i in idx])
        sim = (X @ X.T).tocsr()
        pos = {i: k for k, i in enumerate(idx)}
        next_id = 0
        for i in idx:
            if labels[i] >= 0:
                continue
            row = sim.getrow(pos[i])
            members = [idx[k] for k, v in zip(row.indices, row.data) if v >= threshold]
            members = [j for j in members if labels[j] < 0
                       and max(lengths[i], lengths[j]) / min(lengths[i], lengths[j]) <= max_len_ratio]
            labels[members + [i]] = next_id
            next_id += 1
    free = labels < 0
    labels[free] = labels.max() + 1 + np.arange(free.sum())
    return labels


def comment_window(proposed_date: str, final_date: str, lead_days: int = 30) -> tuple[str, str]:
    """[start, end): from `lead_days` before the proposal's publication up to the final rule's publication."""
    start = (pd.Timestamp(proposed_date) - pd.Timedelta(days=lead_days)).strftime("%Y-%m-%d")
    return start, final_date


def received_date(attrs: dict) -> str:
    return (attrs.get("receiveDate") or attrs.get("postedDate") or "")[:10]


def load_comments(docket: str, window: tuple[str, str] | None = None) -> pd.DataFrame:
    attach = {}
    for f in sorted(glob.glob(str(RAW / docket / "text" / "*.txt"))):
        cid = Path(f).name.split("_attachment")[0]
        attach[cid] = attach.get(cid, "") + "\n" + Path(f).read_text(errors="replace")
    rows = []
    for f in glob.glob(str(RAW / docket / "comments" / "*.json")):
        d = json.loads(Path(f).read_text())["data"]
        a = d["attributes"]
        if window and not window[0] <= received_date(a) < window[1]:
            continue
        body = clean_text(a.get("comment"))
        att = " ".join(attach.get(d["id"], "").split())
        rows.append({
            "comment_id": d["id"], "docket": docket, "posted": (a.get("postedDate") or "")[:10],
            "received": received_date(a),
            "title": a.get("title") or "", "submitter": submitter_from_title(a.get("title") or ""),
            "is_campaign": (a.get("title") or "").startswith("Mass Comment Campaign"),
            "dup_count": int(a.get("duplicateComments") or 1), "text": (body + "\n" + att).strip(),
            "n_attachments": len(a.get("fileFormats") or []) or int(d["id"] in attach),
        })
    df = pd.DataFrame(rows).sort_values("comment_id", ignore_index=True)
    df["n_chars"] = df["text"].str.len()
    df["has_text"] = df["n_chars"] >= 50
    df["is_org"] = df["submitter"].map(looks_like_org)
    return df

import json
import subprocess
from difflib import SequenceMatcher

import pandas as pd
from lxml import etree

REVISED_BELOW = 0.75
MIN_CHARS = 40
PLACEHOLDER = r"\[(?:DATE|INSERT|EFFECTIVE|[A-Z ]{8,})"


def fr_xml(doc_number: str) -> bytes:
    meta = subprocess.run(
        ["curl", "-sfgL", f"https://www.federalregister.gov/api/v1/documents/{doc_number}.json?fields[]=full_text_xml_url"],
        capture_output=True, check=True).stdout
    return subprocess.run(["curl", "-sfgL", json.loads(meta)["full_text_xml_url"]], capture_output=True, check=True).stdout


def clean_sectno(raw: str) -> str:
    return raw.replace("§", "").strip().rstrip(".").strip()


def table_text(t) -> str:
    title = " ".join("".join(t.findtext("TTITLE") or "").split())
    rows = [" | ".join(" ".join("".join(e.itertext()).split()) for e in r.iter("ENT")) for r in t.iter("ROW")]
    return " ".join(["[Table]", title + ";" if title else ""] + [r + ";" for r in rows if r]).replace("  ", " ")


def paragraphs(xml: bytes) -> pd.DataFrame:
    """Rule-text units per section in document order: <P> and <FP> paragraphs and whole tables (flattened)."""
    rows = []
    for sec in etree.fromstring(xml).iter("SECTION"):
        no = clean_sectno(sec.findtext("SECTNO") or "")
        i = 0
        for el in sec.iter("P", "FP", "GPOTABLE"):
            if el.tag != "GPOTABLE" and any(a.tag == "GPOTABLE" for a in el.iterancestors()):
                continue
            text = table_text(el) if el.tag == "GPOTABLE" else " ".join("".join(el.itertext()).split())
            if len(text) >= MIN_CHARS:
                rows.append((no, i, text))
            i += 1
    return pd.DataFrame(rows, columns=["section", "idx", "text"])


def best_match(text: str, candidates: list[str]) -> tuple[float, str]:
    best, best_text = 0.0, ""
    sm = SequenceMatcher(None, autojunk=False)
    sm.set_seq2(text)
    for c in candidates:
        sm.set_seq1(c)
        # cheap upper bounds first; full ratio only when it could beat the current best
        if sm.real_quick_ratio() > best and sm.quick_ratio() > best:
            r = sm.ratio()
            if r > best:
                best, best_text = r, c
    return best, best_text


def revision(prop: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    by_section = final.groupby("section")["text"].apply(list).to_dict()
    everything = final["text"].tolist()
    matches = []
    for s, t in zip(prop["section"], prop["text"]):
        # a section absent from the final rule may have been renumbered (e.g. "141.XX" -> "141.902"): search all of it
        r, txt = best_match(t, by_section.get(s) or everything)
        if r < REVISED_BELOW:
            # text moved intact to a different section is not a revision
            r2, txt2 = best_match(t, everything)
            if r2 > r:
                r, txt = r2, txt2
        matches.append((r, txt))
    out = prop.copy()
    out["best_ratio"] = [round(r, 4) for r, _ in matches]
    out["best_final_text"] = [t for _, t in matches]
    out["revised"] = out["best_ratio"] < REVISED_BELOW
    out["n_chars"] = out["text"].str.len()
    out["placeholder"] = out["text"].str.contains(PLACEHOLDER, regex=True)
    return out

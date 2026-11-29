"""Mirror EPA comment records and attachment text from the public Mirrulations S3 bucket.

python3 fetch.py EPA-HQ-OW-2022-0114 EPA-HQ-OAR-2022-0829
"""
import io
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import docx
import fitz

from comments import comment_window, received_date

BUCKET = "https://mirrulations.s3.amazonaws.com"
RAW = Path(__file__).parent / "data" / "raw"
TEXT_EXT = {"pdf", "docx", "txt", "htm", "html"}
OCR_BIN = str(Path(__file__).parent / "tools" / "ocr")


def curl(url: str) -> bytes:
    r = subprocess.run(["curl", "-sfgL", "--retry", "5", "--retry-all-errors", "--retry-delay", "2", url], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"curl {r.returncode}: {url}")
    return r.stdout


def list_keys(prefix: str) -> list[str]:
    keys, token = [], ""
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}" + (f"&continuation-token={quote(token, safe='')}" if token else "")
        xml = curl(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)<", xml)
        if not m:
            return keys
        token = m.group(1)


def extract_text(data: bytes, ext: str) -> str:
    if ext == "pdf":
        with fitz.open(stream=data, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc)
    if ext == "docx":
        return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    text = data.decode("utf-8", "replace")
    return re.sub(r"<[^>]+>", " ", text) if ext in ("htm", "html") else text


def attachment_name(key: str) -> tuple[str, str]:
    """'.../EPA-HQ-OW-2022-0114-0006_attachment_1.pdf' -> ('EPA-HQ-OW-2022-0114-0006_attachment_1', 'pdf')"""
    stem, ext = key.rsplit("/", 1)[-1].rsplit(".", 1)
    return stem, ext.lower()


def fetch_comment_json(docket: str, workers: int = 16) -> None:
    jdir = RAW / docket / "comments"
    jdir.mkdir(parents=True, exist_ok=True)
    base = f"raw-data/EPA/{docket}"

    jkeys = [k for k in list_keys(f"{base}/text-{docket}/comments/") if not k.endswith(").json")]
    todo = [k for k in jkeys if not (jdir / k.rsplit("/", 1)[-1]).exists()]

    def get_json(k):
        (jdir / k.rsplit("/", 1)[-1]).write_bytes(curl(f"{BUCKET}/{k}"))

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get_json, todo))
    print(f"{docket}: {len(jkeys)} comment records ({len(todo)} new)")


def comment_ids_in_window(docket: str, window: tuple[str, str] | None) -> set[str] | None:
    """Ids of comments received inside the rulemaking window; None keeps every comment."""
    if not window:
        return None
    keep = set()
    for f in (RAW / docket / "comments").glob("*.json"):
        d = json.loads(f.read_text())["data"]
        if window[0] <= received_date(d["attributes"]) < window[1]:
            keep.add(d["id"])
    return keep


def fetch_attachments(docket: str, keep: set[str] | None = None, workers: int = 16) -> None:
    tdir = RAW / docket / "text"
    tdir.mkdir(parents=True, exist_ok=True)
    base = f"raw-data/EPA/{docket}"
    akeys = list_keys(f"{base}/binary-{docket}/comments_attachments/")
    if keep is not None:
        akeys = [k for k in akeys if attachment_name(k)[0].split("_attachment")[0] in keep]
    # a .docx and .pdf of the same attachment both exist sometimes; prefer the pdf
    best = {}
    for k in akeys:
        stem, ext = attachment_name(k)
        if ext in TEXT_EXT and (stem not in best or ext == "pdf"):
            best[stem] = k
    todo = [k for s, k in best.items() if not (tdir / f"{s}.txt").exists()]
    failed = []

    def get_text(k):
        stem, ext = attachment_name(k)
        try:
            (tdir / f"{stem}.txt").write_text(extract_text(curl(f"{BUCKET}/{quote(k)}"), ext))
        except Exception as e:
            failed.append((stem, repr(e)[:120]))

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get_text, todo))
    (RAW / docket / "failed.json").write_text(json.dumps(failed, indent=1))
    print(f"{docket}: {len(best)} attachments as text ({len(todo)} new, {len(failed)} failed), "
          f"skipped {len(akeys) - len(best)} non-text or duplicate files")


def fetch_docket(docket: str, window: tuple[str, str] | None = None, workers: int = 16) -> None:
    fetch_comment_json(docket, workers)
    fetch_attachments(docket, comment_ids_in_window(docket, window), workers)


def needs_ocr(text: str) -> bool:
    return len(re.findall(r"[A-Za-z]", text)) < 100


def ocr_pdf(data: bytes, max_pages: int = 40, dpi: int = 200) -> str:
    """OCR a scanned PDF with macOS Vision (tools/ocr, compiled from tools/ocr.swift)."""
    with tempfile.TemporaryDirectory() as tmp, fitz.open(stream=data, filetype="pdf") as doc:
        paths = []
        for i, page in enumerate(doc):
            if i == max_pages:
                break
            paths.append(f"{tmp}/p{i:03d}.png")
            page.get_pixmap(dpi=dpi).save(paths[-1])
        out = subprocess.run([OCR_BIN, *paths], capture_output=True, text=True, check=True).stdout
    return "\n".join(p.strip() for p in out.split("\f"))


def ocr_docket(docket: str, workers: int = 4) -> None:
    tdir = RAW / docket / "text"
    todo = [f for f in sorted(tdir.glob("*.txt")) if needs_ocr(f.read_text(errors="replace"))]
    done = []

    def run(f):
        key = f"raw-data/EPA/{docket}/binary-{docket}/comments_attachments/{f.stem}.pdf"
        try:
            text = ocr_pdf(curl(f"{BUCKET}/{quote(key)}"))
        except Exception:
            return
        if not needs_ocr(text):
            f.write_text(text)
            done.append(f.stem)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, todo))
    print(f"{docket}: OCR recovered text for {len(done)} of {len(todo)} attachments without a text layer")


if __name__ == "__main__":
    from config import RULES
    for key in sys.argv[1:] or RULES:
        r = RULES[key]
        fetch_docket(r["docket"], comment_window(r["proposed_date"], r["final_date"]))
        ocr_docket(r["docket"])

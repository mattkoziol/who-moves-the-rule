"""Slim copies of the pipeline outputs for the dashboard (committed; the full tables stay local)."""
import json
import shutil
from pathlib import Path

import pandas as pd

APP = Path("data/app")
APP.mkdir(parents=True, exist_ok=True)

paras = pd.read_parquet("data/para_results.parquet")
paras.to_parquet(APP / "paragraphs.parquet", index=False)

comments = pd.read_parquet("data/comments.parquet")
c = comments.drop(columns=["text"]).assign(excerpt=comments["text"].str[:400])
c.to_parquet(APP / "comments.parquet", index=False)

m = pd.read_parquet("data/matches.parquet")
m = m.merge(comments[["comment_id", "submitter", "ctype", "commenter", "dup_count"]], on="comment_id")
m.to_parquet(APP / "matches.parquet", index=False)

k = pd.read_parquet("data/citations.parquet")
k.merge(comments[["comment_id", "submitter", "ctype", "commenter"]], on="comment_id").to_parquet(
    APP / "citations.parquet", index=False)

shutil.copy("data/results.json", APP / "results.json")
for f in APP.iterdir():
    print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")

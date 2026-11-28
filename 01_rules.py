from pathlib import Path

import pandas as pd

from config import RULES
from rules import fr_xml, paragraphs, revision

out = []
for key, r in RULES.items():
    p = revision(paragraphs(fr_xml(r["proposed"])), paragraphs(fr_xml(r["final"])))
    p.insert(0, "rule", key)
    out.append(p)
    print(f"{key}: {len(p)} proposed paragraphs, {p.revised.sum()} substantially revised ({p.revised.mean():.0%})")
df = pd.concat(out, ignore_index=True)
df.insert(1, "para_id", df["rule"] + ":" + df["section"] + ":" + df["idx"].astype(str))
Path("data").mkdir(exist_ok=True)
df.to_parquet("data/paragraphs.parquet", index=False)

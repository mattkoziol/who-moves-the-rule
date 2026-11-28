import pandas as pd

from classify import commenter_type
from comments import campaigns, load_comments
from config import RULES

out = []
for key, r in RULES.items():
    df = load_comments(r["docket"])
    df.insert(0, "rule", key)
    df["campaign"] = key + ":" + pd.Series(campaigns(df["text"].tolist())).astype(str)
    df["ctype"] = [commenter_type(s, o) for s, o in zip(df["submitter"], df["is_org"])]
    out.append(df)
    print(f"{key}: {len(df)} comments, {df.has_text.sum()} with text, {df.campaign.nunique()} distinct after dedup, "
          f"{int(df.dup_count.sum()):,} people incl. mass campaigns")
    print("   ", df.ctype.value_counts().to_dict())
pd.concat(out, ignore_index=True).to_parquet("data/comments.parquet", index=False)

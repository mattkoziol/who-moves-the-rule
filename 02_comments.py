import pandas as pd

from classify import commenter_type
from comments import campaigns, comment_window, load_comments, org_key
from config import RULES

overrides = pd.read_csv("data/type_overrides.csv").set_index("submitter")["ctype"].to_dict()
out = []
for key, r in RULES.items():
    df = load_comments(r["docket"], comment_window(r["proposed_date"], r["final_date"]))
    df.insert(0, "rule", key)
    df["campaign"] = key + ":" + pd.Series(campaigns(df["text"].tolist())).astype(str)
    df["ctype"] = [commenter_type(s, o, n, overrides=overrides) for s, o, n in zip(df.submitter, df.is_org, df.n_chars)]
    # the model can recognize organizations whose names look like people (e.g. "Aston Martin Lagonda")
    df["is_org"] = df["ctype"] != "individual"
    df["commenter"] = [key + ":org:" + org_key(s) if o else c for s, o, c in zip(df.submitter, df.is_org, df.campaign)]
    out.append(df)
    print(f"{key}: {len(df)} comments, {df.has_text.sum()} with text, {df.campaign.nunique()} text groups, "
          f"{df.commenter.nunique()} distinct commenters, {int(df.dup_count.sum()):,} people incl. mass campaigns")
    print("   ", df.drop_duplicates("commenter").ctype.value_counts().to_dict())
pd.concat(out, ignore_index=True).to_parquet("data/comments.parquet", index=False)

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import attention_group, bootstrap_rate, logit_odds_ratios, risk_ratio
from config import RULES
from match import attention

paras = pd.read_parquet("data/paragraphs.parquet")
paras = paras[~paras.placeholder]
comments = pd.read_parquet("data/comments.parquet")
matches = pd.read_parquet("data/matches.parquet")

att = pd.concat([attention(matches[matches.rule == k], comments[comments.rule == k],
                           paras.loc[paras.rule == k, "para_id"].tolist()) for k in RULES], ignore_index=True)
org = (matches.merge(comments[["comment_id", "commenter", "is_org"]], on="comment_id")
       .query("is_org").drop_duplicates(["para_id", "commenter"]).groupby("para_id").size().rename("att_org"))
df = paras.merge(att, on="para_id").merge(org, on="para_id", how="left").fillna({"att_org": 0})
df["att_org"] = df["att_org"].astype(int)
df["group"] = attention_group(df["attention"])
df.to_parquet("data/para_results.parquet", index=False)

res = {"n_paragraphs": len(df), "rules": {}}
for key, g in [("all", df)] + [(k, df[df.rule == k]) for k in RULES]:
    r = {"n": len(g), "revised": int(g.revised.sum())}
    r["revision_rate"] = dict(zip(["rate", "lo", "hi"], bootstrap_rate(g.revised)))
    r["by_group"] = {grp: {"n": int(len(s)), **dict(zip(["rate", "lo", "hi"], bootstrap_rate(s.revised)))}
                     for grp, s in g.groupby("group")}
    if g.group.eq("none").any() and g.group.ne("none").any():
        r["rr_any_vs_none"] = dict(zip(["rr", "lo", "hi"], risk_ratio(g.revised, g.group != "none")))
    for t in ["regulated_industry", "advocacy", "government", "individual"]:
        hit = g[f"att_{t}"] > 0
        if hit.any() and (~hit).any():
            r[f"rate_if_{t}"] = {"n": int(hit.sum()), **dict(zip(["rate", "lo", "hi"], bootstrap_rate(g.revised[hit]))),
                                 "rate_without": float(g.revised[~hit].mean())}
    res["rules"][key] = r

X = pd.DataFrame({
    "industry (log1p commenters)": np.log1p(df.att_regulated_industry),
    "advocacy (log1p commenters)": np.log1p(df.att_advocacy),
    "government (log1p commenters)": np.log1p(df.att_government),
    "individuals (log1p commenters)": np.log1p(df.att_individual),
    "vehicles rule": (df.rule == "vehicles").astype(float),
    "paragraph length (log chars)": np.log(df.n_chars),
})
by_type = logit_odds_ratios(X, df.revised.values, n_boot=1000)
V = pd.DataFrame({
    "people incl. mass campaigns (log1p)": np.log1p(df.people),
    "organizations commenting (log1p)": np.log1p(df.att_org),
    "vehicles rule": (df.rule == "vehicles").astype(float),
    "paragraph length (log chars)": np.log(df.n_chars),
})
volume = logit_odds_ratios(V, df.revised.values, n_boot=1000)
res["logit_by_type"] = by_type.round(3).reset_index(names="term").to_dict("records")
res["logit_volume_vs_substance"] = volume.round(3).reset_index(names="term").to_dict("records")
res["match_eval"] = json.loads(Path("data/match_eval.json").read_text())
Path("data/results.json").write_text(json.dumps(res, indent=1))

pd.set_option("display.width", 160)
for k in ["all"] + list(RULES):
    r = res["rules"][k]
    print(f"\n{k}: {r['revised']}/{r['n']} revised; by attention group:")
    for grp, v in r["by_group"].items():
        print(f"   {grp:5s} n={v['n']:4d}  {v['rate']:.0%} [{v['lo']:.0%}, {v['hi']:.0%}]")
    if "rr_any_vs_none" in r:
        print("   risk ratio any vs none: {rr:.2f} [{lo:.2f}, {hi:.2f}]".format(**r["rr_any_vs_none"]))
print("\nby commenter type:\n", by_type.round(2))
print("\nvolume vs substance:\n", volume.round(2))

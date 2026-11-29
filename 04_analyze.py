import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import attention_group, bootstrap_rate, logit_odds_ratios, mh_risk_ratio, risk_ratio
from config import RULES
from match import attention, citation_attention

raw_paras = pd.read_parquet("data/paragraphs.parquet")
paras = raw_paras[~raw_paras.placeholder]
comments = pd.read_parquet("data/comments.parquet")
matches = pd.read_parquet("data/matches.parquet")
cites = pd.read_parquet("data/citations.parquet")

parts = []
for k in RULES:
    P, C = paras[paras.rule == k], comments[comments.rule == k]
    a = attention(matches[matches.rule == k], C, P["para_id"].tolist())
    b = citation_attention(cites[cites.rule == k], C, P)
    parts.append(a.merge(b, on="para_id"))
att = pd.concat(parts, ignore_index=True)
org = (matches.merge(comments[["comment_id", "commenter", "is_org"]], on="comment_id")
       .query("is_org").drop_duplicates(["para_id", "commenter"]).groupby("para_id").size().rename("att_org"))
df = paras.merge(att, on="para_id").merge(org, on="para_id", how="left").fillna({"att_org": 0})
df["att_org"] = df["att_org"].astype(int)
df["group"] = attention_group(df["attention"])
df["cite_group"] = attention_group(df["cite_attention"])
df.to_parquet("data/para_results.parquet", index=False)

TYPES4 = ["regulated_industry", "advocacy", "government", "individual"]
BASE_RULE = next(iter(RULES))


def rule_effects(rule: pd.Series) -> pd.DataFrame:
    """One indicator per rule except the first: each rule gets its own baseline revision odds."""
    return pd.DataFrame({f"rule: {RULES[k]['name']}": (rule == k).astype(float) for k in RULES if k != BASE_RULE},
                        index=rule.index)
MEASURES = {"similarity": ("group", "att_"), "citation": ("cite_group", "cite_")}


def ci(y):
    return dict(zip(["rate", "lo", "hi"], bootstrap_rate(y)))


res = {"n_paragraphs": len(df), "n_placeholder_excluded": int(raw_paras.placeholder.sum()), "measures": {}}
for measure, (gcol, prefix) in MEASURES.items():
    out = {}
    for key, g in [("all", df)] + [(k, df[df.rule == k]) for k in RULES]:
        r = {"n": len(g), "revised": int(g.revised.sum()), "revision_rate": ci(g.revised)}
        # raw rates pooled across rules are confounded by rule (Simpson's paradox); kept only as "crude" for "all"
        r["by_group_crude" if key == "all" else "by_group"] = {grp: {"n": int(len(s)), **ci(s.revised)}
                                                              for grp, s in g.groupby(gcol)}
        any_ = g[gcol] != "none"
        # a comparison needs 5+ paragraphs on each side and a finite ratio (something rewritten among the others)
        if any_.sum() >= 5 and (~any_).sum() >= 5:
            rr = mh_risk_ratio(g.revised, any_, g.rule) if key == "all" else risk_ratio(g.revised, any_)
            if np.isfinite(rr[0]):
                r["rr_any_vs_none"] = dict(zip(["rr", "lo", "hi"], rr))
        for t in TYPES4:
            hit = g[f"{prefix}{t}"] > 0
            if hit.sum() >= 5 and (~hit).sum() >= 5:
                rr = mh_risk_ratio(g.revised, hit, g.rule) if key == "all" else risk_ratio(g.revised, hit)
                if not np.isfinite(rr[0]):
                    continue
                r[f"rate_if_{t}"] = {"n": int(hit.sum()), "rr": rr[0], "rr_lo": rr[1], "rr_hi": rr[2]}
                if key != "all":
                    r[f"rate_if_{t}"].update({**ci(g.revised[hit]), "rate_without": float(g.revised[~hit].mean())})
        out[key] = r
    X = pd.DataFrame({f"{t.replace('_', ' ')} (log1p commenters)": np.log1p(df[f"{prefix}{t}"]) for t in TYPES4})
    X = X.loc[:, X.std() > 0]
    X = X.join(rule_effects(df.rule))
    X["paragraph length (log chars)"] = np.log(df.n_chars)
    out["logit_by_type"] = logit_odds_ratios(X, df.revised.values, n_boot=1000).round(3).reset_index(
        names="term").to_dict("records")
    res["measures"][measure] = out

V = pd.DataFrame({
    "people incl. mass campaigns (log1p)": np.log1p(df.people),
    "organizations commenting (log1p)": np.log1p(df.att_org),
}).join(rule_effects(df.rule))
V["paragraph length (log chars)"] = np.log(df.n_chars)
res["logit_volume_vs_substance"] = logit_odds_ratios(V, df.revised.values, n_boot=1000).round(3).reset_index(
    names="term").to_dict("records")
res["corr_similarity_vs_citation"] = round(float(np.corrcoef(df.attention, df.cite_attention)[0, 1]), 3)
sim_sec = (matches.merge(paras[["para_id", "section"]], on="para_id").merge(comments[["comment_id", "commenter"]], on="comment_id")
           .drop_duplicates(["rule", "section", "commenter"]).groupby(["rule", "section"]).size())
cite_sec = (cites.merge(comments[["comment_id", "commenter"]], on="comment_id")
            .drop_duplicates(["rule", "section", "commenter"]).groupby(["rule", "section"]).size())
res["section_agreement"] = {}
for k in RULES:
    idx = pd.MultiIndex.from_product([[k], paras.loc[paras.rule == k, "section"].unique()])
    a_, b_ = sim_sec.reindex(idx, fill_value=0), cite_sec.reindex(idx, fill_value=0)
    res["section_agreement"][k] = {"n_sections": len(idx), "spearman": round(float(a_.corr(b_, method="spearman")), 3)}
# sensitivity: does the main comparison depend on where "rewritten" is drawn?
res["sensitivity"] = []
for cut in (0.6, 0.7, 0.75, 0.8, 0.9):
    y = df.best_ratio < cut
    row = {"threshold": cut, "share_rewritten": round(float(y.mean()), 3)}
    for measure, (gcol, _) in MEASURES.items():
        row[measure] = dict(zip(["rr", "lo", "hi"], mh_risk_ratio(y, df[gcol] != "none", df.rule)))
    res["sensitivity"].append(row)
res["match_eval"] = json.loads(Path("data/match_eval.json").read_text())
Path("data/results.json").write_text(json.dumps(res, indent=1))

for measure in MEASURES:
    print(f"\n#### {measure} attention")
    for k in ["all", *RULES]:
        r = res["measures"][measure][k]
        groups = r.get("by_group", r.get("by_group_crude"))
        line = ("(crude) " if k == "all" else "") + "  ".join(
            f"{grp}: n={v['n']} {v['rate']:.0%} [{v['lo']:.0%},{v['hi']:.0%}]" for grp, v in groups.items())
        rr = r.get("rr_any_vs_none")
        print(f"{k:18s} {line}" + (f"  | RR {rr['rr']:.2f} [{rr['lo']:.2f},{rr['hi']:.2f}]" if rr else ""))
        for t in TYPES4:
            if f"rate_if_{t}" in r:
                v = r[f"rate_if_{t}"]
                print(f"           {t}: n={v['n']} RR {v['rr']:.2f} [{v['rr_lo']:.2f},{v['rr_hi']:.2f}]"
                      + (f"  {v['rate']:.0%} vs {v['rate_without']:.0%} without" if "rate" in v else ""))
    print(pd.DataFrame(res["measures"][measure]["logit_by_type"]).to_string(index=False))
print("\nvolume vs substance\n", pd.DataFrame(res["logit_volume_vs_substance"]).to_string(index=False))
print("corr(similarity, citation attention):", res["corr_similarity_vs_citation"])
print("\nsensitivity to the rewrite threshold (rule-adjusted ratio, any commenters vs none)")
for row in res["sensitivity"]:
    print(f"  < {row['threshold']:.2f}: {row['share_rewritten']:.0%} rewritten | " + " | ".join(
        f"{m} {row[m]['rr']:.2f} [{row[m]['lo']:.2f},{row[m]['hi']:.2f}]" for m in MEASURES))

import difflib
import html
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Who Moves the Rule?", page_icon="⚖️", layout="wide")

BLUE, GRAY = "#2a78d6", "#8a8f98"
RULE_NAMES = {"pfas": "PFAS drinking water", "vehicles": "Vehicle emissions (MY 2027+)"}
RULE_KEY = {v: k for k, v in RULE_NAMES.items()}
TYPE_NAMES = {"regulated_industry": "Regulated industry", "advocacy": "Advocacy groups", "government": "Government",
              "individual": "Individuals", "academic": "Academic", "other": "Other"}
GROUP_NAMES = {"none": "No comments", "1-2": "1–2 commenters", "3+": "3+ commenters"}


@st.cache_data
def load():
    d = "data/app/"
    return (pd.read_parquet(d + "paragraphs.parquet"), pd.read_parquet(d + "comments.parquet"),
            pd.read_parquet(d + "matches.parquet"), json.load(open(d + "results.json")))


paras, comments, matches, res = load()


def pct(x):
    return f"{x:.0%}"


def rate_chart(rows, x, title, x_title=None, height=260):
    """Bars with 95% bootstrap intervals; rows need columns label, rate, lo, hi, n."""
    base = alt.Chart(rows).encode(x=alt.X(f"{x}:N", sort=None, title=x_title, axis=alt.Axis(labelAngle=0, labelLimit=200)))
    tip = [alt.Tooltip(f"{x}:N", title=""), alt.Tooltip("rate:Q", title="Revised", format=".0%"),
           alt.Tooltip("lo:Q", title="95% CI low", format=".0%"), alt.Tooltip("hi:Q", title="95% CI high", format=".0%"),
           alt.Tooltip("n:Q", title="Paragraphs", format=",")]
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, width={"band": 0.6}).encode(
        y=alt.Y("rate:Q", title="Substantially revised", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=tip)
    err = base.mark_rule(color="#1d2733", strokeWidth=2).encode(y="lo:Q", y2="hi:Q", tooltip=tip)
    return (bars + err).properties(title=title, height=height)


def forest(rows, title):
    rows = rows.copy()
    tip = [alt.Tooltip("term:N", title=""), alt.Tooltip("odds_ratio:Q", title="Odds ratio", format=".2f"),
           alt.Tooltip("lo:Q", title="95% CI low", format=".2f"), alt.Tooltip("hi:Q", title="95% CI high", format=".2f")]
    y = alt.Y("term:N", sort=None, title=None, axis=alt.Axis(labelLimit=260))
    x = alt.X("odds_ratio:Q", title="Odds ratio (log scale; 1 = no effect)", scale=alt.Scale(type="log"))
    base = alt.Chart(rows)
    ci = base.mark_rule(color=BLUE, strokeWidth=2).encode(y=y, x="lo:Q", x2="hi:Q", tooltip=tip)
    pt = base.mark_circle(color=BLUE, size=90, opacity=1).encode(y=y, x=x, tooltip=tip)
    one = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(x="x:Q")
    return (one + ci + pt).properties(title=title, height=40 * len(rows) + 40)


def word_diff(a: str, b: str) -> str:
    aw, bw = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if op in ("replace", "delete"):
            out.append(f"<del style='background:#f6d5d5;color:#7a1f1f'>{html.escape(' '.join(aw[i1:i2]))}</del>")
        if op in ("replace", "insert"):
            out.append(f"<ins style='background:#d3ecd9;color:#1d5a2c;text-decoration:none'>{html.escape(' '.join(bw[j1:j2]))}</ins>")
        if op == "equal":
            out.append(html.escape(" ".join(aw[i1:i2])))
    return " ".join(out)


st.title("Who Moves the Rule?")
st.caption("Do the paragraphs of a proposed EPA rule that draw more public comment get rewritten more often "
           "before the rule is final, and does it matter who commented? Two major EPA rules whose comment periods "
           "ran in 2023 and that were finalized in 2024.")

overview, who, explorer, commenters, method = st.tabs(
    ["Overview", "Who commented", "Paragraph explorer", "Commenters", "Method and limits"])

with overview:
    allr = res["rules"]["all"]
    c = st.columns(5)
    c[0].metric("Proposed paragraphs", f"{allr['n']:,}")
    c[1].metric("Substantially revised", pct(allr["revision_rate"]["rate"]),
                help="The best-matching paragraph in the final rule keeps less than 75% of the proposed text, or the paragraph was removed.")
    c[2].metric("Comment submissions", f"{len(comments):,}")
    c[3].metric("Distinct commenters", f"{comments.commenter.nunique():,}",
                help="Form-letter campaigns and multi-part filings by one organization count once.")
    c[4].metric("People incl. mass campaigns", f"{int(comments.dup_count.sum()):,}")

    scope = st.radio("Rule", ["Both rules", *RULE_NAMES.values()], horizontal=True, key="ov_rule")
    key = "all" if scope == "Both rules" else RULE_KEY[scope]
    r = res["rules"][key]
    rows = pd.DataFrame([{"label": GROUP_NAMES[g], **v} for g, v in r["by_group"].items()])
    rows["label"] = pd.Categorical(rows["label"], list(GROUP_NAMES.values()), ordered=True)
    rows = rows.sort_values("label")
    left, right = st.columns([3, 2])
    left.altair_chart(rate_chart(rows, "label", "Revision rate by how many distinct commenters addressed the paragraph"),
                      use_container_width=True)
    with right:
        if "rr_any_vs_none" in r:
            rr = r["rr_any_vs_none"]
            st.metric("Risk ratio: commented vs. not", f"{rr['rr']:.2f}×",
                      help="Revision rate of paragraphs any commenter addressed, divided by the rate for paragraphs no one addressed. 95% bootstrap interval below.")
            st.caption(f"95% CI {rr['lo']:.2f} to {rr['hi']:.2f}. A ratio of 1 would mean comments made no difference.")
        base = r["by_group"].get("none")
        if base:
            st.metric("Baseline: revised with no comments", pct(base["rate"]))
        st.dataframe(rows.rename(columns={"label": "Attention", "n": "Paragraphs", "rate": "Revised", "lo": "CI low",
                                          "hi": "CI high"}), hide_index=True,
                     column_config={k: st.column_config.NumberColumn(format="percent") for k in ["Revised", "CI low", "CI high"]})

with who:
    st.subheader("Revision rate when each type of commenter addressed a paragraph")
    scope = st.radio("Rule", ["Both rules", *RULE_NAMES.values()], horizontal=True, key="who_rule")
    key = "all" if scope == "Both rules" else RULE_KEY[scope]
    r = res["rules"][key]
    rows = pd.DataFrame([{"label": TYPE_NAMES[t], **r[f"rate_if_{t}"]}
                         for t in ["regulated_industry", "advocacy", "government", "individual"] if f"rate_if_{t}" in r])
    if len(rows):
        st.altair_chart(rate_chart(rows, "label", "Share revised among paragraphs each type commented on"),
                        use_container_width=True)
        st.dataframe(rows.rename(columns={"label": "Commenter type", "n": "Paragraphs", "rate": "Revised",
                                          "rate_without": "Revised when this type did not comment"})[
                         ["Commenter type", "Paragraphs", "Revised", "Revised when this type did not comment"]],
                     hide_index=True, column_config={k: st.column_config.NumberColumn(format="percent")
                                                     for k in ["Revised", "Revised when this type did not comment"]})
    st.subheader("Holding the rule and paragraph length fixed")
    a, b = st.columns(2)
    a.altair_chart(forest(pd.DataFrame(res["logit_by_type"]), "By commenter type"), use_container_width=True)
    b.altair_chart(forest(pd.DataFrame(res["logit_volume_vs_substance"]), "Volume vs. substance"),
                   use_container_width=True)
    st.caption("Logistic regressions on all proposed paragraphs (outcome: substantially revised). Attention terms are "
               "log(1 + number of distinct commenters), so an odds ratio is the change for each roughly 2.7-fold "
               "increase. Bars are 95% bootstrap intervals (1,000 resamples).")

with explorer:
    c1, c2, c3 = st.columns([2, 2, 3])
    rule = RULE_KEY[c1.selectbox("Rule", list(RULE_KEY), key="ex_rule")]
    show = c2.selectbox("Show", ["All paragraphs", "Revised only", "Unchanged only", "Commented on only"], key="ex_show")
    q = c3.text_input("Search the proposed text", key="ex_q")
    P = paras[paras.rule == rule]
    if show == "Revised only":
        P = P[P.revised]
    elif show == "Unchanged only":
        P = P[~P.revised]
    elif show == "Commented on only":
        P = P[P.attention > 0]
    if q:
        P = P[P.text.str.contains(q, case=False, regex=False)]
    if P.empty:
        st.info("No paragraphs match these filters.")
    else:
        P = P.sort_values(["attention", "best_ratio"], ascending=[False, True])
        table = P[["para_id", "section", "text", "best_ratio", "revised", "attention", "att_regulated_industry",
                   "att_advocacy", "att_government", "att_individual"]].assign(text=P.text.str[:140])
        st.caption(f"{len(P):,} paragraphs. Select a row to compare the proposed and final text.")
        ev = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", key="ex_table",
                          column_config={"para_id": None, "section": "Section", "text": "Proposed text",
                                         "best_ratio": st.column_config.ProgressColumn("Text kept", format="percent",
                                                                                       min_value=0, max_value=1),
                                         "revised": "Revised", "attention": "Commenters",
                                         "att_regulated_industry": "Industry", "att_advocacy": "Advocacy",
                                         "att_government": "Gov.", "att_individual": "Individuals"})
        sel = ev.selection.rows
        row = P.iloc[sel[0]] if sel else P.iloc[0]
        st.markdown(f"**§ {row.section}**, paragraph {row.idx + 1} · keeps {row.best_ratio:.0%} of its text · "
                    f"{'substantially revised' if row.revised else 'not substantially revised'}")
        st.markdown("<div style='line-height:1.6'>" + (word_diff(row.text, row.best_final_text) if row.best_final_text
                    else "<del style='background:#f6d5d5;color:#7a1f1f'>" + html.escape(row.text) +
                    "</del> <em>(no matching paragraph in the final section)</em>") + "</div>", unsafe_allow_html=True)
        st.caption("Red: proposed wording that was dropped. Green: wording added in the final rule.")
        M = matches[matches.para_id == row.para_id].sort_values("score", ascending=False).drop_duplicates("commenter")
        st.markdown(f"**Commenters matched to this paragraph: {len(M)}**")
        for _, m in M.head(12).iterrows():
            with st.expander(f"{m.submitter} · {TYPE_NAMES.get(m.ctype, m.ctype)} · "
                             f"{'cited the section' if m.via == 'citation' else f'similarity {m.score:.2f}'}"):
                st.write(m.chunk + "…")
                st.caption(f"Regulations.gov comment {m.comment_id}")

with commenters:
    rule = RULE_KEY[st.selectbox("Rule", list(RULE_KEY), key="cm_rule")]
    C = comments[comments.rule == rule]
    M = matches[matches.rule == rule].drop_duplicates(["commenter", "para_id"])
    revised = set(paras.loc[(paras.rule == rule) & paras.revised, "para_id"])
    M = M.assign(hit_revised=M.para_id.isin(revised))
    top = (M.groupby("commenter").agg(paragraphs=("para_id", "size"), revised=("hit_revised", "sum"))
           .join(C.drop_duplicates("commenter").set_index("commenter")[["submitter", "ctype"]]))
    top["share_revised"] = top.revised / top.paragraphs
    a, b = st.columns(2)
    types = C.drop_duplicates("commenter").ctype.map(TYPE_NAMES).value_counts().rename_axis("type").reset_index(name="n")
    a.altair_chart(alt.Chart(types).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
        y=alt.Y("type:N", sort="-x", title=None), x=alt.X("n:Q", title="Distinct commenters"),
        tooltip=[alt.Tooltip("type:N", title="Type"), alt.Tooltip("n:Q", title="Commenters", format=",")])
        .properties(title="Who commented", height=220), use_container_width=True)
    camp = C[C.is_campaign].sort_values("dup_count", ascending=False)[["submitter", "dup_count"]].head(10)
    b.markdown("**Largest mass comment campaigns**")
    b.dataframe(camp, hide_index=True, column_config={"submitter": "Sponsor",
                                                       "dup_count": st.column_config.NumberColumn("People", format="%d")})
    st.markdown("**Commenters matched to the most paragraphs**")
    st.dataframe(top.sort_values("paragraphs", ascending=False).head(40)[
                     ["submitter", "ctype", "paragraphs", "revised", "share_revised"]],
                 hide_index=True, column_config={"submitter": "Commenter", "ctype": "Type",
                                                 "paragraphs": "Paragraphs addressed",
                                                 "revised": "Of those, revised",
                                                 "share_revised": st.column_config.ProgressColumn(
                                                     "Share revised", format="percent", min_value=0, max_value=1)})

with method:
    ev = res["match_eval"]
    st.subheader("How comments are matched to paragraphs")
    st.markdown(
        "Comments rarely name the section they are about, so each comment is split into ~1,200-character chunks and "
        "each chunk is matched to its most similar proposed paragraph. The chunks that **do** cite a section number "
        "(with the number hidden) are the answer key: the table shows how often each method puts the cited section "
        "first, or in its top 3 or top 5.")
    rows = []
    for rule, e in ev.items():
        for mth in ["random", "tfidf", "embedding"]:
            rows.append({"Rule": RULE_NAMES[rule], "Method": {"random": "Random guess", "tfidf": "TF-IDF words",
                                                              "embedding": "Embeddings (nomic-embed-text)"}[mth],
                         **e[mth], "Labeled chunks": e["n_labeled_chunks"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={k: st.column_config.NumberColumn(format="percent") for k in ["acc@1", "acc@3", "acc@5"]})
    st.markdown(
        "A chunk counts as addressing a paragraph when its similarity passes the cutoff at which at least half of the "
        "answer-key chunks land in the right section (" +
        ", ".join(f"{RULE_NAMES[k]}: {e['threshold']:.2f}" for k, e in ev.items()) +
        "). A chunk that cites a section is also matched to the closest paragraph in that section.")
    st.subheader("Definitions")
    st.markdown(
        "- **Substantially revised:** the closest paragraph in the same section of the final rule keeps less than 75% "
        "of the proposed text (character-level similarity), or the section has no matching paragraph.\n"
        "- **Distinct commenter:** near-identical texts (form letters) are one commenter, and multi-part filings by "
        "one organization are one commenter. Mass campaigns count once, with their size shown as *people*.\n"
        "- **Commenter type:** individuals by name pattern; organizations sorted by a local LLM (llama3.1:8b) into "
        "regulated industry (companies, trade groups, utilities), government, advocacy, academic, other.")
    st.subheader("Limits")
    st.markdown(
        "- Two rules only, so the results describe these rules, not EPA rulemaking in general.\n"
        "- Correlation, not causation: contentious paragraphs draw comments *and* get revised for other reasons "
        "(court decisions, new data, interagency review).\n"
        "- Matching is approximate; the answer key is small and comes from the comments that cite sections, which "
        "skew toward technical industry and government filings.\n"
        "- Rule text only: changes EPA made in the preamble, or by moving text to new sections, are not measured.\n"
        "- Data: Federal Register API; comments from Regulations.gov via the public Mirrulations mirror.")

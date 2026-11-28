import difflib
import html
import json
import os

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
GROUP_NAMES = {"none": "None", "1-2": "1–2", "3+": "3+"}


@st.cache_data
def load(version: float):
    d = "data/app/"
    return (pd.read_parquet(d + "paragraphs.parquet"), pd.read_parquet(d + "comments.parquet"),
            pd.read_parquet(d + "matches.parquet"), pd.read_parquet(d + "citations.parquet"),
            json.load(open(d + "results.json")))


paras, comments, matches, cites, res = load(os.path.getmtime("data/app/results.json"))


BOTH = "Both rules (rule-adjusted)"


def group_rows(r):
    rows = pd.DataFrame([{"label": GROUP_NAMES[g], **v} for g, v in r["by_group"].items()])
    rows["label"] = pd.Categorical(rows["label"], list(GROUP_NAMES.values()), ordered=True)
    return rows.sort_values("label")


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
    rows = rows[~rows.term.isin(["vehicles rule", "paragraph length (log chars)"])].copy()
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

MEASURE_LABELS = {"Text similarity": "similarity", "Explicit section citations": "citation"}
measure = MEASURE_LABELS[st.radio(
    "Attention measure", list(MEASURE_LABELS), horizontal=True, key="measure",
    help="Text similarity: comment passages matched to the paragraph they most resemble (broad, noisy). "
         "Explicit citations: commenters who cited the paragraph's section number (exact, sparse).")]
MEAS = res["measures"][measure]

overview, who, explorer, commenters, method = st.tabs(
    ["Overview", "Who commented", "Paragraph explorer", "Commenters", "Method and limits"])

with overview:
    allr = MEAS["all"]
    c = st.columns(5)
    c[0].metric("Proposed paragraphs", f"{allr['n']:,}")
    c[1].metric("Substantially revised", pct(allr["revision_rate"]["rate"]),
                help="The best-matching paragraph in the final rule keeps less than 75% of the proposed text, or the paragraph was removed.")
    c[2].metric("Comment submissions", f"{len(comments):,}")
    c[3].metric("Distinct commenters", f"{comments.commenter.nunique():,}",
                help="Form-letter campaigns and multi-part filings by one organization count once.")
    c[4].metric("People incl. mass campaigns", f"{int(comments.dup_count.sum()):,}")

    scope = st.radio("Rule", [BOTH, *RULE_NAMES.values()], horizontal=True, key="ov_rule")
    keys = list(RULE_NAMES) if scope == BOTH else [RULE_KEY[scope]]
    title = ("Revision rate by how many distinct commenters addressed the paragraph" if measure == "similarity"
             else "Revision rate by how many distinct commenters cited the section")
    charts, tables = [], []
    for k in keys:
        rows = group_rows(MEAS[k])
        charts.append(rate_chart(rows, "label", RULE_NAMES[k] if len(keys) > 1 else title,
                                 x_title="Distinct commenters" if measure == "similarity" else "Commenters citing the section"))
        tables.append(rows.assign(Rule=RULE_NAMES[k]))
    left, right = st.columns([3, 2])
    with left:
        if len(keys) > 1:
            st.markdown(f"**{title}**")
        for col, ch in zip(st.columns(len(charts)), charts):
            col.altair_chart(ch, width="stretch")
    with right:
        r = MEAS["all" if scope == BOTH else keys[0]]
        if "rr_any_vs_none" in r:
            rr = r["rr_any_vs_none"]
            st.metric("Risk ratio: commented vs. not" + (" (rule-adjusted)" if scope == BOTH else ""), f"{rr['rr']:.2f}×",
                      help="Revision rate of paragraphs with any attention divided by the rate for paragraphs with none. "
                           "For both rules together this is a Mantel-Haenszel ratio computed within each rule, because "
                           "the PFAS rule was revised far more and drew less matched attention; pooling raw rates would "
                           "mislead (Simpson's paradox).")
            st.caption(f"95% bootstrap CI {rr['lo']:.2f} to {rr['hi']:.2f}. A ratio of 1 means attention made no difference.")
        else:
            st.info("Too few paragraphs without attention under this measure to compare (at least 5 on each side are needed).")
        T = pd.concat(tables)[["Rule", "label", "n", "rate", "lo", "hi"]]
        st.dataframe(T.rename(columns={"label": "Commenters", "n": "Paragraphs", "rate": "Revised", "lo": "CI low",
                                       "hi": "CI high"}), hide_index=True,
                     column_config={k: st.column_config.NumberColumn(format="percent") for k in ["Revised", "CI low", "CI high"]})

with who:
    st.subheader("Revision rate when each type of commenter addressed a paragraph")
    scope = st.radio("Rule", [BOTH, *RULE_NAMES.values()], horizontal=True, key="who_rule")
    r = MEAS["all" if scope == BOTH else RULE_KEY[scope]]
    types = ["regulated_industry", "advocacy", "government", "individual"]
    rows = pd.DataFrame([{"label": TYPE_NAMES[t], **r[f"rate_if_{t}"]} for t in types if f"rate_if_{t}" in r])
    if rows.empty:
        st.info("Too few paragraphs per commenter type for this rule and measure.")
    else:
        if scope != BOTH:
            st.altair_chart(rate_chart(rows, "label", "Share revised among paragraphs each type addressed"),
                            width="stretch")
        else:
            st.caption("Both rules: risk ratios are computed within each rule and combined (Mantel-Haenszel).")
        st.dataframe(rows.rename(columns={"label": "Commenter type", "n": "Paragraphs", "rate": "Revised",
                                          "rate_without": "Revised when this type did not",
                                          "rr": "Risk ratio", "rr_lo": "CI low", "rr_hi": "CI high"})[
                         ["Commenter type", "Paragraphs"] + ([] if scope == BOTH else ["Revised", "Revised when this type did not"])
                         + ["Risk ratio", "CI low", "CI high"]],
                     hide_index=True, column_config={
                         **{k: st.column_config.NumberColumn(format="percent") for k in ["Revised", "Revised when this type did not"]},
                         **{k: st.column_config.NumberColumn(format="%.2f") for k in ["Risk ratio", "CI low", "CI high"]}})
    st.subheader("Holding the rule and paragraph length fixed")
    a, b = st.columns(2)
    a.altair_chart(forest(pd.DataFrame(MEAS["logit_by_type"]), "By commenter type"), width="stretch")
    b.altair_chart(forest(pd.DataFrame(res["logit_volume_vs_substance"]), "Volume vs. substance (text similarity)"),
                   width="stretch")
    st.caption("Logistic regressions on all proposed paragraphs (outcome: substantially revised), controlling for which "
               "rule and for paragraph length (not shown). Attention terms are "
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
        P = P[(P.attention if measure == "similarity" else P.cite_attention) > 0]
    if q:
        P = P[P.text.str.contains(q, case=False, regex=False)]
    if P.empty:
        st.info("No paragraphs match these filters.")
    else:
        P = P.sort_values(["attention" if measure == "similarity" else "cite_attention", "best_ratio"],
                          ascending=[False, True])
        pre = "att_" if measure == "similarity" else "cite_"
        type_cols = {f"{pre}regulated_industry": "Industry", f"{pre}advocacy": "Advocacy", f"{pre}government": "Gov.",
                     f"{pre}individual": "Individuals"}
        table = P[["para_id", "section", "text", "best_ratio", "revised", "attention", "cite_attention", *type_cols]].assign(
            text=P.text.str[:140])
        st.caption(f"{len(P):,} paragraphs. Select a row to compare the proposed and final text. Type columns count "
                   + ("commenters matched by text similarity." if measure == "similarity" else "commenters citing the section."))
        ev = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", key="ex_table",
                          column_config={"para_id": None, "section": "Section", "text": "Proposed text",
                                         "best_ratio": st.column_config.ProgressColumn("Text kept", format="percent",
                                                                                       min_value=0, max_value=1),
                                         "revised": "Revised", "attention": "Commenters (similarity)",
                                         "cite_attention": "Cited section", **type_cols})
        sel = ev.selection.rows
        signature = (rule, show, q, measure)
        if st.session_state.get("ex_signature") != signature:
            # filters changed: the table kept its old row selection, which now points at a different paragraph
            st.session_state["ex_signature"] = signature
            sel = []
        row = P.iloc[sel[0]] if sel and sel[0] < len(P) else P.iloc[0]
        st.markdown(f"**§ {row.section}**, paragraph {row.idx + 1} · keeps {row.best_ratio:.0%} of its text · "
                    f"{'substantially revised' if row.revised else 'not substantially revised'}")
        st.markdown("<div style='line-height:1.6'>" + (word_diff(row.text, row.best_final_text) if row.best_final_text
                    else "<del style='background:#f6d5d5;color:#7a1f1f'>" + html.escape(row.text) +
                    "</del> <em>(no matching text anywhere in the final rule)</em>") + "</div>", unsafe_allow_html=True)
        st.caption("Red: proposed wording that was dropped. Green: wording added in the final rule.")
        M = matches[matches.para_id == row.para_id].sort_values("score", ascending=False).drop_duplicates("commenter")
        K = cites[(cites.rule == rule) & (cites.section == row.section)].drop_duplicates("commenter")
        if len(K):
            st.markdown(f"**Cited § {row.section} explicitly ({len(K)}):** " + "; ".join(
                f"{n} ({TYPE_NAMES.get(t, t)})" for n, t in zip(K.submitter.head(25), K.ctype.head(25))) +
                ("…" if len(K) > 25 else ""))
        st.markdown(f"**Commenters whose text matched this paragraph: {len(M)}**")
        for _, m in M.head(12).iterrows():
            with st.expander(f"{m.submitter} · {TYPE_NAMES.get(m.ctype, m.ctype)} · combined score {m.score:.1f}"):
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
        .properties(title="Who commented", height=220), width="stretch")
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
    METHODS = {"random": "Random guess", "tfidf": "TF-IDF words", "embedding": "Embeddings (nomic-embed-text)",
               "hybrid": "Combined (used)"}
    rows = [{"Rule": RULE_NAMES[rule], "Method": METHODS[mth], **ev[rule][mth], "Labeled chunks": ev[rule]["n_labeled_chunks"],
             "Sections": ev[rule]["n_sections"]} for rule in RULE_NAMES for mth in METHODS]
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={k: st.column_config.NumberColumn(format="percent") for k in ["acc@1", "acc@3", "acc@5"]})
    pooled = ev["pooled"]
    st.markdown(
        f"The combined score adds each chunk's standardized TF-IDF and embedding similarity, so it is high only when both "
        f"methods single out the same paragraph. A chunk counts as addressing its top paragraph when the combined score "
        f"is at least **{pooled['threshold']:.2f}**: the cutoff at which **{pooled['precision_above']:.0%}** of the "
        f"{pooled['labeled_above']} answer-key chunks above it land in exactly the cited section (pooled over both rules, "
        f"{pooled['labeled_total']} chunks). Scores are first rescaled within each rule (median and spread of every "
        f"chunk's top score) because the top score rises with the number of paragraphs (81 vs 645). Per rule, above the "
        f"cutoff: " + "; ".join(
            f"{RULE_NAMES[k]} {ev[k]['labeled_above']} answer-key chunks, "
            + (f"{ev[k]['precision_above']:.0%} right" if ev[k]["precision_above"] is not None else "none to check")
            + f"; {ev[k]['chunks_matched']:,} of {ev[k]['chunks_total']:,} comment chunks matched"
            for k in RULE_NAMES) +
        ". Near misses in a neighbouring section count as wrong, so these understate real precision.")
    curve = pd.concat([pd.DataFrame(ev[k]["curve"]).assign(rule=RULE_NAMES[k]) for k in RULE_NAMES])
    st.altair_chart(alt.Chart(curve).mark_line(strokeWidth=2, point=True).encode(
        x=alt.X("coverage:Q", title="Share of a rule's answer-key chunks kept (most confident first)", axis=alt.Axis(format=".0%")),
        y=alt.Y("precision:Q", title="Right section", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("rule:N", title=None, scale=alt.Scale(range=[BLUE, "#e07b39"])),
        tooltip=[alt.Tooltip("rule:N", title="Rule"), alt.Tooltip("coverage:Q", format=".0%", title="Kept"),
                 alt.Tooltip("precision:Q", format=".0%", title="Right section")])
        .properties(title="Precision vs. coverage of the combined score", height=300, width=700))
    st.markdown(
        f"**Do the two attention measures agree?** Paragraph by paragraph the correlation is "
        f"{res['corr_similarity_vs_citation']:.2f}, partly because citations name a whole section. Summed to sections "
        f"(Spearman rank correlation): " + "; ".join(f"{RULE_NAMES[k]} {v['spearman']:.2f} across {v['n_sections']} sections"
                                                 for k, v in res["section_agreement"].items()) +
        ". With only 19 answer-key chunks, the PFAS similarity results are the least reliable in this project.")
    st.subheader("Definitions")
    st.markdown(
        "- **Substantially revised:** no paragraph or table in the final rule keeps at least 75% of the proposed text "
        "(character-level similarity). The same section is searched first, then the whole final rule, so renumbered or "
        "moved text is not counted as a revision. Tables are compared as flattened rows; paragraphs that only fill in "
        "Federal Register placeholders such as \"[DATE OF PUBLICATION]\" are excluded.\n"
        "- **Distinct commenter:** near-identical texts (form letters) are one commenter, and multi-part filings by "
        "one organization are one commenter. Mass campaigns count once, with their size shown as *people*.\n"
        "- **Commenter type:** organizations, and any filing over 2,000 characters, are sorted by a local LLM "
        "(llama3.1:8b) into regulated industry (companies, trade groups, utilities), government, advocacy, academic, "
        "individual or other; short comments from personal names are individuals. Nine labels for large commenters "
        "were corrected by hand after review (`data/type_overrides.csv`).\n"
        "- **Scanned letters:** attachments without a text layer were read with macOS Vision OCR.")
    st.subheader("Limits")
    st.markdown(
        "- Two rules only, so the results describe these rules, not EPA rulemaking in general.\n"
        "- Correlation, not causation: contentious paragraphs draw comments *and* get revised for other reasons "
        "(court decisions, new data, interagency review).\n"
        "- Matching is approximate; the answer key is small and comes from the comments that cite sections, which "
        "skew toward technical industry and government filings.\n"
        "- Rule text only: changes EPA made in the preamble, or by moving text to new sections, are not measured.\n"
        "- Data: Federal Register API; comments from Regulations.gov via the public Mirrulations mirror.")

import difflib
import html
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Who Moves the Rule?", page_icon="⚖️", layout="wide")

INK, BLUE, GRID, MUTED = "#1b2430", "#2a78d6", "#e6e9ee", "#5b6675"
BODY_FONT, HEAD_FONT = "Public Sans", "Source Serif 4"
RULES = {"pfas": "PFAS in drinking water", "vehicles": "Car and truck emissions"}
RULE_LONG = {"pfas": "PFAS National Primary Drinking Water Regulation (proposed March 2023, final April 2024)",
             "vehicles": "Multi-Pollutant Emissions Standards for Model Year 2027+ Light- and Medium-Duty Vehicles "
                         "(proposed May 2023, final April 2024)"}
RULE_KEY = {v: k for k, v in RULES.items()}
TYPES = {"regulated_industry": "Industry and utilities", "government": "Government agencies",
         "advocacy": "Advocacy groups", "individual": "Individuals", "academic": "Researchers", "other": "Other"}
MEASURES = {"Named the section": "citation", "Text match": "similarity"}
MEASURE_HELP = {
    "citation": "A commenter counts for a paragraph when their comment cites its section number (for example "
                "“§ 141.61”). Exact, but only technical comments do this.",
    "similarity": "A commenter counts for a paragraph when a passage of their comment closely matches its wording. "
                  "Covers far more comments, but some matches are wrong (see How it works).",
}
GROUPS = {"none": "None", "1-2": "1–2", "3+": "3 or more"}

st.html("""<style>
h1, h2, h3, h4 {font-family: 'Source Serif 4', Georgia, serif !important; letter-spacing: -0.005em;}
h1 {font-size: 2.6rem !important; font-weight: 600 !important;}
.redline {font-family: 'Source Serif 4', Georgia, serif; font-size: 1.06rem; line-height: 1.75; max-width: 78ch;
          border-left: 3px solid #1b2430; padding: .15rem 0 .15rem 1.1rem; margin: .4rem 0 .6rem 0;}
.redline del {background: #fbe7e5; color: #8c1d18; text-decoration: line-through; text-decoration-thickness: 1px;}
.redline ins {background: #e2f1e6; color: #14532d; text-decoration: none; border-bottom: 1px solid #1e6b3a;}
.redline-meta {color: #5b6675; font-size: .9rem; margin: 0;}
.finding {font-size: 1.12rem; line-height: 1.6; max-width: 72ch; margin: 0 0 .9rem 0;}
.finding b {font-weight: 600;}
.quiet {color: #5b6675; font-size: .92rem; max-width: 80ch;}
.key {display: inline-block; padding: 0 .35rem; border-radius: 3px; font-size: .85rem;}
</style>""")


@st.cache_data
def load(version: float):
    d = "data/app/"
    return (pd.read_parquet(d + "paragraphs.parquet"), pd.read_parquet(d + "comments.parquet"),
            pd.read_parquet(d + "matches.parquet"), pd.read_parquet(d + "citations.parquet"),
            json.load(open(d + "results.json")))


paras, comments, matches, cites, res = load(os.path.getmtime("data/app/results.json"))


def styled(chart):
    return (chart.configure(font=BODY_FONT)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID,
                            labelFontSize=12, titleFontSize=12, titleFontWeight=500)
            .configure_title(font=HEAD_FONT, fontSize=16, fontWeight=600, color=INK, anchor="start", offset=10)
            .configure_header(labelFont=HEAD_FONT, labelFontSize=15, labelColor=INK, labelFontWeight=600,
                              labelAnchor="start")
            .configure_view(stroke=None))


def times(x: float) -> str:
    return f"{x:.2f}×"


def verdict(lo: float, hi: float, more="more often", less="less often") -> str:
    if lo > 1:
        return more
    if hi < 1:
        return less
    return "no clear difference"


def redline_html(a: str, b: str) -> str:
    if not b:
        return f"<div class='redline'><del>{html.escape(a)}</del></div>"
    aw, bw, out = a.split(), b.split(), []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if op in ("replace", "delete"):
            out.append(f"<del>{html.escape(' '.join(aw[i1:i2]))}</del>")
        if op in ("replace", "insert"):
            out.append(f"<ins>{html.escape(' '.join(bw[j1:j2]))}</ins>")
        if op == "equal":
            out.append(html.escape(" ".join(aw[i1:i2])))
    return "<div class='redline'>" + " ".join(out) + "</div>"


def legend_line() -> str:
    return ("<p class='redline-meta'><span class='key' style='background:#fbe7e5;color:#8c1d18'><s>struck</s></span> "
            "removed from the proposal &nbsp; <span class='key' style='background:#e2f1e6;color:#14532d'>green</span> "
            "added in the final rule</p>")


def rate_chart(rows: pd.DataFrame, title: str, x_title: str):
    base = alt.Chart(rows).encode(x=alt.X("label:N", sort=list(GROUPS.values()), title=x_title,
                                          axis=alt.Axis(labelAngle=0)))
    tip = [alt.Tooltip("label:N", title="Commenters"), alt.Tooltip("rate:Q", title="Rewritten", format=".0%"),
           alt.Tooltip("lo:Q", title="Range low", format=".0%"), alt.Tooltip("hi:Q", title="Range high", format=".0%"),
           alt.Tooltip("n:Q", title="Paragraphs", format=",")]
    bars = base.mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.55}).encode(
        y=alt.Y("rate:Q", title="Share rewritten", axis=alt.Axis(format=".0%", tickCount=5),
                scale=alt.Scale(domain=[0, 1])), tooltip=tip)
    err = base.mark_rule(color=INK, strokeWidth=1.5).encode(y="lo:Q", y2="hi:Q", tooltip=tip)
    return styled((bars + err).properties(title=title, height=250))


def dot_chart(rows: pd.DataFrame, x_title: str):
    """Ratio with 95% range per row, one panel per rule; rows need label, panel, rr, lo, hi, n."""
    lo_x, hi_x = 0.2, 5
    rows = rows.assign(lo_c=rows.lo.clip(lo_x, hi_x), hi_c=rows.hi.clip(lo_x, hi_x), rr_c=rows.rr.clip(lo_x, hi_x))
    tip = [alt.Tooltip("label:N", title="Group"), alt.Tooltip("panel:N", title="Rule"),
           alt.Tooltip("rr:Q", title="Ratio", format=".2f"), alt.Tooltip("lo:Q", title="Range low", format=".2f"),
           alt.Tooltip("hi:Q", title="Range high", format=".2f"), alt.Tooltip("n:Q", title="Paragraphs", format=",")]
    x = alt.X("rr_c:Q", title=x_title, scale=alt.Scale(type="log", domain=[lo_x, hi_x]),
              axis=alt.Axis(values=[0.25, 0.5, 1, 2, 4], format=".2~f"))
    y = alt.Y("label:N", title=None, sort=list(TYPES.values()), axis=alt.Axis(labelLimit=200, labelColor=INK))
    one = alt.Chart().mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x=alt.datum(1))
    ci = alt.Chart().mark_rule(color=BLUE, strokeWidth=2.5).encode(y=y, x="lo_c:Q", x2="hi_c:Q", tooltip=tip)
    pt = alt.Chart().mark_circle(color=BLUE, size=110, opacity=1, stroke="white", strokeWidth=1.5).encode(
        y=y, x=x, tooltip=tip)
    return styled(alt.layer(one, ci, pt, data=rows).properties(width=300, height=40 * rows.label.nunique() + 10)
                  .facet(column=alt.Column("panel:N", title=None, sort=list(rows.panel.unique()))))


def section_name(no: str) -> str:
    return f"§ {no} (a new section, not yet numbered in the proposal)" if "XX" in no else f"§ {no}"


def group_rows(r: dict) -> pd.DataFrame:
    return pd.DataFrame([{"label": GROUPS[g], **v} for g, v in r["by_group"].items()])


def measure_picker(key: str) -> str:
    m = MEASURES[st.radio("Count a commenter for a paragraph when they", list(MEASURES), horizontal=True, key=key)]
    st.markdown(f"<p class='quiet'>{MEASURE_HELP[m]}</p>", unsafe_allow_html=True)
    return m


st.title("Who moves the rule?")
st.markdown("<p class='finding' style='color:#5b6675'>When the EPA turns a proposed rule into a final one, do the "
            "parts the public commented on get rewritten more often? And does it matter who commented? This "
            "dashboard answers that for two major EPA rules whose public comment periods ran in 2023.</p>",
            unsafe_allow_html=True)

start, matter, who, read, how = st.tabs(["Start here", "Did comments matter?", "Who commented",
                                          "Read the changes", "How it works"])

with start:
    sim, cit = res["measures"]["similarity"], res["measures"]["citation"]
    p_rate, v_rate = sim["pfas"]["revision_rate"]["rate"], sim["vehicles"]["revision_rate"]["rate"]
    rr = sim["all"]["rr_any_vs_none"]
    by_type = [(t, cit["all"][f"rate_if_{t}"]) for t in ["regulated_industry", "government", "advocacy", "individual"]
               if f"rate_if_{t}" in cit["all"]]
    clear = [(t, v) for t, v in by_type if verdict(v["rr_lo"], v["rr_hi"]) != "no clear difference"]

    st.subheader("What we found")
    st.markdown(
        f"<p class='finding'>The EPA rewrote <b>{p_rate:.0%}</b> of the PFAS rule's proposed paragraphs and tables, "
        f"but only <b>{v_rate:.0%}</b> of the vehicle rule's.</p>", unsafe_allow_html=True)
    st.markdown(
        f"<p class='finding'>Within each rule, paragraphs whose wording matched what commenters wrote were rewritten "
        f"<b>{times(rr['rr'])}</b> as often as paragraphs no one addressed (95% range {rr['lo']:.2f} to {rr['hi']:.2f}): "
        f"<b>{verdict(rr['lo'], rr['hi'])}</b>. More public attention did not reliably mean more change.</p>",
        unsafe_allow_html=True)
    if clear:
        parts = [f"sections cited by <b>{TYPES[t].lower()}</b> were rewritten {verdict(v['rr_lo'], v['rr_hi'])} "
                 f"({times(v['rr'])}, range {v['rr_lo']:.2f} to {v['rr_hi']:.2f})" for t, v in clear]
        others = [TYPES[t].lower() for t, v in by_type if (t, v) not in clear]
        st.markdown(
            "<p class='finding'>Looking only at comments that cite a specific section, " + "; ".join(parts) +
            (f". For {', '.join(others)}, there was no clear difference." if others else ".") + "</p>",
            unsafe_allow_html=True)
    st.markdown("<p class='quiet'>These are patterns in two rules, not proof that comments caused or prevented "
                "changes. Contested sections attract comments and also change for other reasons.</p>",
                unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Paragraphs compared", f"{res['n_paragraphs']:,}",
                help="Every paragraph and table of the two proposed rules, compared with the final rules.")
    c[1].metric("Rewritten", f"{sim['all']['revision_rate']['rate']:.0%}",
                help="Less than 75% of the proposed wording survives anywhere in the final rule.")
    c[2].metric("Distinct commenters", f"{comments.commenter.nunique():,}",
                help="Identical form letters count once; multi-part filings by one organization count once.")
    c[3].metric("People who commented", f"{int(comments.dup_count.sum()):,}",
                help="Counts every signer of a mass comment campaign.")

    st.subheader("What “rewritten” looks like")
    ex = paras[(paras.rule == "pfas") & paras.revised & paras.best_final_text.ne("") & paras.n_chars.between(150, 700)
               & paras.best_ratio.between(0.3, 0.72) & ~paras.text.str.startswith("[Table]")]
    ex = ex.sort_values(["cite_attention", "attention"], ascending=False).iloc[0]
    st.markdown(f"<p class='redline-meta'>PFAS rule, {section_name(ex.section)}. Proposed in 2023, final in 2024. "
                f"Kept {ex.best_ratio:.0%} of its wording, so it counts as rewritten.</p>"
                + legend_line() + redline_html(ex.text, ex.best_final_text), unsafe_allow_html=True)
    st.markdown("<p class='quiet'>Every proposed paragraph and table in both rules was compared like this. Open "
                "<b>Read the changes</b> to see any of them, and who commented on it.</p>", unsafe_allow_html=True)

with matter:
    st.subheader("Were paragraphs with more commenters rewritten more often?")
    m = measure_picker("att_measure")
    R = res["measures"][m]
    cols = st.columns(2, gap="large")
    for col, k in zip(cols, RULES):
        r = R[k]
        with col:
            st.altair_chart(rate_chart(group_rows(r), RULES[k], "Distinct commenters on the paragraph"),
                            width="stretch")
            if "rr_any_vs_none" in r:
                v = r["rr_any_vs_none"]
                st.markdown(f"<p class='quiet'>With any commenters vs none: rewritten {times(v['rr'])} as often "
                            f"(95% range {v['lo']:.2f} to {v['hi']:.2f}), {verdict(v['lo'], v['hi'])}.</p>",
                            unsafe_allow_html=True)
            else:
                st.markdown("<p class='quiet'>Almost every paragraph here had commenters under this count, so "
                            "there is no “none” group to compare against.</p>", unsafe_allow_html=True)
    v = R["all"].get("rr_any_vs_none")
    if v:
        st.markdown(f"<p class='finding'>Both rules together, comparing within each rule: paragraphs with commenters "
                    f"were rewritten <b>{times(v['rr'])}</b> as often as those without (95% range {v['lo']:.2f} to "
                    f"{v['hi']:.2f}), <b>{verdict(v['lo'], v['hi'])}</b>.</p>", unsafe_allow_html=True)
    st.markdown("<p class='quiet'>Bars show the share rewritten; the black lines show the 95% range from "
                "resampling, so overlapping ranges mean the difference could be chance. The two rules are never "
                "pooled directly: the PFAS rule changed far more overall, which would distort a combined bar.</p>",
                unsafe_allow_html=True)
    with st.expander("See the numbers"):
        T = pd.concat([group_rows(R[k]).assign(Rule=RULES[k]) for k in RULES])
        st.dataframe(T[["Rule", "label", "n", "rate", "lo", "hi"]], hide_index=True, column_config={
            "label": "Commenters", "n": "Paragraphs", "rate": st.column_config.NumberColumn("Rewritten", format="percent"),
            "lo": st.column_config.NumberColumn("Range low", format="percent"),
            "hi": st.column_config.NumberColumn("Range high", format="percent")})

with who:
    st.subheader("Who took part")
    cols = st.columns(2, gap="large")
    for col, k in zip(cols, RULES):
        C = comments[comments.rule == k].drop_duplicates("commenter")
        counts = C.ctype.map(TYPES).value_counts().rename_axis("type").reset_index(name="n")
        chart = alt.Chart(counts).mark_bar(color=BLUE, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            y=alt.Y("type:N", sort="-x", title=None, axis=alt.Axis(labelColor=INK, labelOverlap=False, labelLimit=200)),
            x=alt.X("n:Q", title="Distinct commenters",
                    axis=alt.Axis(tickCount=4, labelExpr="format(datum.value, ',')")),
            tooltip=[alt.Tooltip("type:N", title="Group"), alt.Tooltip("n:Q", title="Commenters", format=",")])
        text = chart.mark_text(align="left", dx=4, color=MUTED, font=BODY_FONT).encode(text=alt.Text("n:Q", format=","))
        col.altair_chart(styled((chart + text).properties(title=RULES[k], height={"step": 30})),
                         width="stretch")
    st.markdown("<p class='quiet'>Most commenters are individuals, but organizations write most of the detailed, "
                "technical comments that name specific sections.</p>",
                unsafe_allow_html=True)

    st.subheader("Did it matter who weighed in?")
    m = measure_picker("who_measure")
    R = res["measures"][m]
    rows = []
    for panel, key in [*((RULES[k], k) for k in RULES), ("Both rules, within-rule comparison", "all")]:
        for t in ["regulated_industry", "government", "advocacy", "individual"]:
            v = R[key].get(f"rate_if_{t}")
            if v:
                rows.append({"label": TYPES[t], "panel": panel, "rr": v["rr"], "lo": v["rr_lo"], "hi": v["rr_hi"],
                             "n": v["n"]})
    if rows:
        st.altair_chart(dot_chart(pd.DataFrame(rows), "Rewritten how many times as often"), width="content")
        st.markdown("<p class='quiet'>Each dot compares paragraphs a group weighed in on with paragraphs it did not. "
                    "Right of the dashed line means rewritten more often; left means less often. If the blue range "
                    "crosses the line, there is no clear difference. Groups with fewer than 5 paragraphs on either "
                    "side are left out.</p>", unsafe_allow_html=True)

    with st.expander("Largest mass comment campaigns"):
        camp = comments[comments.is_campaign].sort_values("dup_count", ascending=False)
        st.dataframe(camp[["rule", "submitter", "dup_count"]].head(15).assign(rule=lambda d: d.rule.map(RULES)),
                     hide_index=True, column_config={"rule": "Rule", "submitter": "Organized by",
                                                     "dup_count": st.column_config.NumberColumn("People", format="%d")})
    with st.expander("Commenters linked to the most paragraphs"):
        rule = RULE_KEY[st.radio("Rule", list(RULE_KEY), horizontal=True, key="cm_rule")]
        M = matches[matches.rule == rule].drop_duplicates(["commenter", "para_id"])
        rewritten = set(paras.loc[(paras.rule == rule) & paras.revised, "para_id"])
        top = (M.assign(hit=M.para_id.isin(rewritten)).groupby("commenter")
               .agg(paragraphs=("para_id", "size"), rewritten=("hit", "sum"))
               .join(comments.drop_duplicates("commenter").set_index("commenter")[["submitter", "ctype"]]))
        top = top.assign(share=top.rewritten / top.paragraphs, ctype=top.ctype.map(TYPES))
        st.dataframe(top.sort_values("paragraphs", ascending=False).head(40)[
                         ["submitter", "ctype", "paragraphs", "rewritten", "share"]],
                     hide_index=True, column_config={
                         "submitter": "Commenter", "ctype": "Group", "paragraphs": "Paragraphs matched",
                         "rewritten": "Of those, rewritten",
                         "share": st.column_config.ProgressColumn("Share rewritten", format="percent",
                                                                  min_value=0, max_value=1)})
        st.caption("Linked by text match. A commenter linked to many rewritten paragraphs did not necessarily cause "
                   "those changes.")

with read:
    st.subheader("Read any paragraph, before and after")
    f1, f2, f3 = st.columns([1.2, 1.6, 1.4])
    rule = RULE_KEY[f1.radio("Rule", list(RULE_KEY), key="ex_rule")]
    show = f2.radio("Show", ["All", "Rewritten", "Kept", "With commenters"], horizontal=True, key="ex_show")
    q = f3.text_input("Search the proposed text", placeholder="for example: monitoring, Hazard Index, PHEV",
                      key="ex_q")
    P = paras[paras.rule == rule]
    if show == "Rewritten":
        P = P[P.revised]
    elif show == "Kept":
        P = P[~P.revised]
    elif show == "With commenters":
        P = P[(P.attention + P.cite_attention) > 0]
    if q:
        P = P[P.text.str.contains(q, case=False, regex=False)]
    if P.empty:
        st.info("No paragraphs match these filters. Clear the search or choose All.")
    else:
        P = P.sort_values(["cite_attention", "attention"], ascending=False)
        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.caption(f"{len(P):,} paragraphs, most commented first. Click a row to read it.")
            ev = st.dataframe(
                P[["section", "text", "best_ratio", "attention", "cite_attention"]].assign(text=P.text.str[:110]),
                hide_index=True, on_select="rerun", selection_mode="single-row", key="ex_table", height=560,
                column_config={"section": st.column_config.TextColumn("§", width="small"),
                               "text": st.column_config.TextColumn("Proposed text", width="large"),
                               "best_ratio": st.column_config.ProgressColumn("Wording kept", format="percent",
                                                                             min_value=0, max_value=1, width="small"),
                               "attention": st.column_config.NumberColumn("Text matches", width="small"),
                               "cite_attention": st.column_config.NumberColumn("Cited by", width="small")})
        sel = ev.selection.rows
        signature = (rule, show, q)
        if st.session_state.get("ex_signature") != signature:
            # filters changed: the table kept its old row selection, which now points at a different paragraph
            st.session_state["ex_signature"] = signature
            sel = []
        row = P.iloc[sel[0]] if sel and sel[0] < len(P) else P.iloc[0]
        with right:
            status = "rewritten" if row.revised else "kept largely as proposed"
            st.markdown(f"#### {section_name(row.section)}")
            st.markdown(f"<p class='redline-meta'>Kept {row.best_ratio:.0%} of its wording, so it was {status}.</p>"
                        + legend_line() + redline_html(row.text, row.best_final_text), unsafe_allow_html=True)
            K = cites[(cites.rule == rule) & (cites.section == row.section)].drop_duplicates("commenter")
            M = matches[matches.para_id == row.para_id].sort_values("score", ascending=False).drop_duplicates("commenter")
            if K.empty and M.empty:
                st.markdown("<p class='quiet'>No comments were linked to this paragraph.</p>", unsafe_allow_html=True)
            if len(K):
                names = ", ".join(f"{n} ({TYPES.get(t, t).lower()})" for n, t in zip(K.submitter.head(20), K.ctype.head(20)))
                st.markdown(f"**Cited § {row.section} by number ({len(K)})**")
                st.markdown(f"<p class='quiet'>{html.escape(names)}{'…' if len(K) > 20 else ''}</p>",
                            unsafe_allow_html=True)
            if len(M):
                st.markdown(f"**Comments whose wording matches this paragraph ({len(M)})**")
                for _, mm in M.head(8).iterrows():
                    with st.expander(f"{mm.submitter} ({TYPES.get(mm.ctype, mm.ctype).lower()})"):
                        st.markdown(f"<p class='quiet'>“{html.escape(mm.chunk.strip())}…”</p>", unsafe_allow_html=True)
                        st.caption(f"Regulations.gov comment {mm.comment_id}")

with how:
    st.subheader("How the numbers were made")
    steps = [
        ("Compare the rule text.", "Every paragraph and table of each proposed rule (Federal Register, 2023) is "
         "matched to the closest text in the final rule (2024). If less than 75% of its wording survives anywhere in "
         "the final rule, it counts as rewritten. Renumbered or moved text is not counted as a change, and paragraphs "
         "that only filled in a publication date are left out."),
        ("Collect the comments.", f"All {len(comments):,} public submissions from Regulations.gov, via the public Mirrulations "
         "archive, including the text of attached PDF and Word files. Scanned letters were read with OCR."),
        ("Count each commenter once.", "Identical form letters are grouped, and multi-part filings by one organization "
         "are merged. A local language model sorted organizations into industry and utilities, government agencies, "
         "advocacy groups and researchers; 9 large commenters were checked and corrected by hand."),
        ("Link comments to paragraphs.", "Two ways: comments that cite a section number, and comment passages whose "
         "wording closely matches a paragraph (keyword and meaning-based similarity combined)."),
        ("Compare.", "Share rewritten for paragraphs with and without commenters, within each rule, with 95% ranges "
         "from resampling. A regression also controls for paragraph length."),
    ]
    for i, (head, body) in enumerate(steps, 1):
        st.markdown(f"<p class='finding'><b>{i}. {head}</b> {body}</p>", unsafe_allow_html=True)

    st.subheader("How well does the text match work?")
    ev = res["match_eval"]
    st.markdown(
        "<p class='quiet'>Comments that cite a section number are an answer key: hide the number, and check whether "
        "the matcher still finds that section. Picking a section at random is the baseline to beat.</p>",
        unsafe_allow_html=True)
    METHODS = {"random": "Random pick", "tfidf": "Keyword match", "embedding": "Meaning match", "hybrid": "Combined (used)"}
    acc = pd.DataFrame([{"Rule": RULES[k], "Method": METHODS[mm], "First guess right": ev[k][mm]["acc@1"],
                         "Right section in top 5": ev[k][mm]["acc@5"], "Answer-key passages": ev[k]["n_labeled_chunks"]}
                        for k in RULES for mm in METHODS])
    st.dataframe(acc, hide_index=True, column_config={
        "First guess right": st.column_config.NumberColumn(format="percent"),
        "Right section in top 5": st.column_config.NumberColumn(format="percent")})
    pooled = ev["pooled"]
    st.markdown(
        "<p class='quiet'>Only confident matches are kept: the cutoff is set where "
        f"{pooled['precision_above']:.0%} of the answer-key passages above it name exactly the right section "
        "(near misses in a neighbouring section count as wrong). Above the cutoff: " +
        "; ".join(f"{RULES[k]}, {ev[k]['precision_above']:.0%} right on {ev[k]['labeled_above']} passages, "
                  f"{ev[k]['chunks_matched']:,} of {ev[k]['chunks_total']:,} comment passages kept" for k in RULES) +
        ". The PFAS rule has few answer-key passages, so its text-match results are the least certain.</p>",
        unsafe_allow_html=True)

    with st.expander("Advanced: regression results"):
        def forest(rows, title):
            rows = rows[~rows.term.isin(["vehicles rule", "paragraph length (log chars)"])]
            tip = [alt.Tooltip("term:N", title=""), alt.Tooltip("odds_ratio:Q", title="Odds ratio", format=".2f"),
                   alt.Tooltip("lo:Q", title="Range low", format=".2f"), alt.Tooltip("hi:Q", title="Range high", format=".2f")]
            y = alt.Y("term:N", sort=None, title=None, axis=alt.Axis(labelLimit=280, labelColor=INK))
            x = alt.X("odds_ratio:Q", title="Odds ratio (1 = no effect)", scale=alt.Scale(type="log"))
            one = alt.Chart().mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x=alt.datum(1))
            ci = alt.Chart().mark_rule(color=BLUE, strokeWidth=2.5).encode(y=y, x="lo:Q", x2="hi:Q", tooltip=tip)
            pt = alt.Chart().mark_circle(color=BLUE, size=100, opacity=1).encode(y=y, x=x, tooltip=tip)
            return styled(alt.layer(one, ci, pt, data=rows).properties(title=title, height=36 * len(rows) + 20))
        a, b = st.columns(2, gap="large")
        a.altair_chart(forest(pd.DataFrame(res["measures"]["citation"]["logit_by_type"]),
                              "By group, counting citations"), width="stretch")
        b.altair_chart(forest(pd.DataFrame(res["measures"]["similarity"]["logit_by_type"]),
                              "By group, counting text matches"), width="stretch")
        st.altair_chart(forest(pd.DataFrame(res["logit_volume_vs_substance"]),
                               "Mass-campaign volume vs number of organizations (text matches)"), width="stretch")
        st.caption("Logistic regressions over all paragraphs (outcome: rewritten), controlling for which rule and for "
                   "paragraph length. Each term is log(1 + commenters), so an odds ratio is the change for each "
                   "roughly 2.7-fold increase. Ranges are 95% bootstrap intervals (1,000 resamples).")

    st.subheader("Words used here")
    st.markdown(
        "- **Rewritten:** less than 75% of the proposed wording survives anywhere in the final rule.\n"
        "- **Distinct commenter:** one person or organization; a form-letter campaign counts once.\n"
        "- **95% range:** the spread of results across 2,000 resamples of the paragraphs; if a ratio's range includes "
        "1, the data cannot tell it apart from no difference.\n"
        "- **Rewritten 0.66× as often:** paragraphs in that group were rewritten at two-thirds the rate of the others.")
    st.subheader("Limits")
    st.markdown(
        "- Two rules only, so this describes these rules, not EPA rulemaking in general.\n"
        "- Patterns, not causes: contested paragraphs draw comments and also change for other reasons, such as court "
        "decisions, new data or White House review.\n"
        "- Text matching is approximate, and its answer key comes from technical comments that cite sections.\n"
        "- Only the rule text is compared; the EPA's explanations in the preamble are not.\n"
        "- Sources: Federal Register API; Regulations.gov comments via the Mirrulations public archive.")
    st.caption(" ".join(f"{RULES[k]}: {RULE_LONG[k]}." for k in RULES))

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
RULE_META = {  # short name, EPA office, proposed, final, official title
    "pfas": ("PFAS in drinking water", "Water", "Mar 2023", "Apr 2024",
             "PFAS National Primary Drinking Water Regulation"),
    "vehicles": ("Cars and light trucks", "Air and Radiation", "May 2023", "Apr 2024",
                 "Multi-Pollutant Emissions Standards for Model Years 2027 and Later Light-Duty and Medium-Duty Vehicles"),
    "trucks": ("Heavy-duty trucks", "Air and Radiation", "Apr 2023", "Apr 2024",
               "Greenhouse Gas Emissions Standards for Heavy-Duty Vehicles, Phase 3"),
    "coal_ash": ("Coal ash ponds", "Land and Emergency Management", "May 2023", "May 2024",
                 "Disposal of Coal Combustion Residuals From Electric Utilities; Legacy CCR Surface Impoundments"),
    "methylene_chloride": ("Methylene chloride", "Chemical Safety", "May 2023", "May 2024",
                           "Methylene Chloride; Regulation Under the Toxic Substances Control Act"),
}
RULES = {k: v[0] for k, v in RULE_META.items()}
RULE_KEY = {v: k for k, v in RULES.items()}
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
N_RULES = WORDS.get(len(RULES), str(len(RULES)))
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


def in_text(name: str) -> str:
    """A rule name inside a sentence: lowercase first letter unless it starts with an acronym (PFAS)."""
    return name if name.split()[0].isupper() else name[0].lower() + name[1:]


def span(lo: float, hi: float) -> str:
    return f"{lo:.2f} to {hi:.2f}" if hi != float("inf") else f"{lo:.2f} to no upper limit"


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
    base = alt.Chart(rows).encode(x=alt.X("label:N", sort=list(rows.label), title=x_title,
                                          axis=alt.Axis(labelAngle=0)))
    tip = [alt.Tooltip("group:N", title="Commenters"), alt.Tooltip("rate:Q", title="Rewritten", format=".0%"),
           alt.Tooltip("lo:Q", title="Range low", format=".0%"), alt.Tooltip("hi:Q", title="Range high", format=".0%"),
           alt.Tooltip("n:Q", title="Paragraphs", format=",")]
    bars = base.mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.55}).encode(
        y=alt.Y("rate:Q", title="Share rewritten", axis=alt.Axis(format=".0%", tickCount=5),
                scale=alt.Scale(domain=[0, 1])), tooltip=tip)
    err = base.mark_rule(color=INK, strokeWidth=1.5).encode(y="lo:Q", y2="hi:Q", tooltip=tip)
    return styled((bars + err).properties(title=title, height=250))


def grid(n: int, per_row: int = 3):
    """Columns for n small multiples, wrapped into rows of `per_row`."""
    cols = []
    for start_ in range(0, n, per_row):
        cols += st.columns(per_row, gap="large")[:min(per_row, n - start_)]
    return cols


def rewrite_chart(rows: pd.DataFrame):
    """Share rewritten per rule, one bar each with its 95% range; rows need rule, rate, lo, hi, n."""
    tip = [alt.Tooltip("rule:N", title="Rule"), alt.Tooltip("rate:Q", title="Rewritten", format=".0%"),
           alt.Tooltip("lo:Q", title="Range low", format=".0%"), alt.Tooltip("hi:Q", title="Range high", format=".0%"),
           alt.Tooltip("n:Q", title="Paragraphs", format=",")]
    y = alt.Y("rule:N", sort="-x", title=None, axis=alt.Axis(labelColor=INK, labelLimit=220))
    bars = alt.Chart(rows).mark_bar(color=BLUE, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18).encode(
        y=y, x=alt.X("rate:Q", title="Share of proposed paragraphs rewritten", scale=alt.Scale(domain=[0, 1]),
                     axis=alt.Axis(format=".0%", tickCount=5)), tooltip=tip)
    err = alt.Chart(rows).mark_rule(color=INK, strokeWidth=1.5).encode(y=y, x="lo:Q", x2="hi:Q", tooltip=tip)
    text = alt.Chart(rows).mark_text(align="left", dx=6, dy=-10, color=MUTED, font=BODY_FONT).encode(
        y=y, x="hi:Q", text=alt.Text("rate:Q", format=".0%"))
    return styled((bars + err + text).properties(height={"step": 34}))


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
    return styled(alt.layer(one, ci, pt, data=rows).properties(width=330, height=40 * rows.label.nunique() + 10)
                  .facet(facet=alt.Facet("panel:N", title=None, sort=list(rows.panel.unique())), columns=3))


def section_name(no: str) -> str:
    return f"§ {no} (a new section, not yet numbered in the proposal)" if "XX" in no else f"§ {no}"


def group_rows(r: dict, min_n: int = 5) -> pd.DataFrame:
    """Bars in fixed order (none, 1-2, 3+), labeled with their paragraph counts; tiny groups are left out."""
    by = r["by_group"]
    return pd.DataFrame([{"label": f"{GROUPS[g]} ({by[g]['n']})", "group": GROUPS[g], **by[g]}
                         for g in GROUPS if g in by and by[g]["n"] >= min_n])


def measure_picker(key: str) -> str:
    m = MEASURES[st.radio("Count a commenter for a paragraph when they", list(MEASURES), horizontal=True, key=key)]
    st.markdown(f"<p class='quiet'>{MEASURE_HELP[m]}</p>", unsafe_allow_html=True)
    return m


st.title("Who moves the rule?")
st.markdown("<p class='finding' style='color:#5b6675'>When the EPA turns a proposed rule into a final one, do the "
            "parts the public commented on get rewritten more often? And does it matter who commented? This "
            f"dashboard answers that for {N_RULES} major EPA rules whose public comment periods ran in 2023 and whose "
            "final versions came out in 2024.</p>",
            unsafe_allow_html=True)

start, matter, who, read, how = st.tabs(["Start here", "Did comments matter?", "Who commented",
                                          "Read the changes", "How it works"])

with start:
    sim, cit = res["measures"]["similarity"], res["measures"]["citation"]
    rates = pd.DataFrame([{"rule": RULES[k], **sim[k]["revision_rate"], "n": sim[k]["n"]} for k in RULES])
    hi_r, lo_r = rates.loc[rates.rate.idxmax()], rates.loc[rates.rate.idxmin()]
    def by_group_sentence(measure_: str, verb: str) -> str:
        R_ = res["measures"][measure_]["all"]
        rows_ = [(t, R_[f"rate_if_{t}"]) for t in ["regulated_industry", "government", "advocacy", "individual"]
                 if f"rate_if_{t}" in R_]
        said = {t: verdict(v["rr_lo"], v["rr_hi"]) for t, v in rows_}
        clear_ = [(t, v) for t, v in rows_ if said[t] != "no clear difference"]
        if not clear_:
            return f"no group's paragraphs stood out as rewritten clearly more or less often"
        if len(clear_) == len(rows_) and len(set(said.values())) == 1:
            lo_, hi_ = min(v["rr"] for _, v in rows_), max(v["rr"] for _, v in rows_)
            return (f"paragraphs {verb} every group were rewritten {said[rows_[0][0]]} ({times(lo_)} to {times(hi_)}), "
                    "so no single group stands out")
        parts_ = [f"paragraphs {verb} <b>{TYPES[t].lower()}</b> were rewritten {said[t]} ({times(v['rr'])}, range "
                  f"{span(v['rr_lo'], v['rr_hi'])})" for t, v in clear_]
        rest = [TYPES[t].lower() for t, _ in rows_ if said[t] == "no clear difference"]
        return "; ".join(parts_) + (f"; for {', '.join(rest)}, no clear difference" if rest else "")

    st.subheader("What we found")
    st.markdown(
        f"<p class='finding'>How much the EPA rewrote between proposal and final rule varied widely: from "
        f"<b>{lo_r.rate:.0%}</b> of the proposed paragraphs and tables ({in_text(lo_r.rule)}) to <b>{hi_r.rate:.0%}</b> "
        f"({in_text(hi_r.rule)}). So every comparison below is made within a rule, never across rules.</p>",
        unsafe_allow_html=True)
    for measure_, label in [("similarity", "whose wording matched what commenters wrote"),
                            ("citation", "whose section commenters cited by number")]:
        rr = res["measures"][measure_]["all"].get("rr_any_vs_none")
        if rr:
            per_rule = {k: res["measures"][measure_][k].get("rr_any_vs_none") for k in RULES}
            more = [in_text(RULES[k]) for k, v in per_rule.items() if v and verdict(v["lo"], v["hi"]) == "more often"]
            less = [in_text(RULES[k]) for k, v in per_rule.items() if v and verdict(v["lo"], v["hi"]) == "less often"]
            parts_ = ([f"more often for {', '.join(more)}"] if more else []) + \
                     ([f"less often for {', '.join(less)}"] if less else [])
            where = (f" Rule by rule: clearly {'; clearly '.join(parts_)}; no clear difference for the rest."
                     if parts_ else " No single rule showed a clear difference.")
            st.markdown(
                f"<p class='finding'>Paragraphs {label} were rewritten <b>{times(rr['rr'])}</b> as often as "
                f"paragraphs no one addressed (95% range {span(rr['lo'], rr['hi'])}): "
                f"<b>{verdict(rr['lo'], rr['hi'])}</b>.{where}</p>", unsafe_allow_html=True)
    st.markdown(
        "<p class='finding'>By who commented: counting text matches, "
        f"{by_group_sentence('similarity', 'addressed by')}. Counting citations by number, "
        f"{by_group_sentence('citation', 'cited by')}.</p>", unsafe_allow_html=True)
    st.markdown(f"<p class='quiet'>These are patterns in {N_RULES} rules, not proof that comments caused or prevented "
                "changes. Contested sections attract comments and also change for other reasons.</p>",
                unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Paragraphs compared", f"{res['n_paragraphs']:,}",
                help=f"Every paragraph and table of the {N_RULES} proposed rules, compared with the final rules.")
    c[1].metric("Rewritten", f"{sim['all']['revision_rate']['rate']:.0%}",
                help="Less than 75% of the proposed wording survives anywhere in the final rule.")
    c[2].metric("Distinct commenters", f"{comments.commenter.nunique():,}",
                help="Identical form letters count once; multi-part filings by one organization count once.")
    c[3].metric("People who commented", f"{int(comments.dup_count.sum()):,}",
                help="Counts every signer of a mass comment campaign.")

    st.subheader(f"The {N_RULES} rules")
    people = comments.groupby("rule").dup_count.sum()
    distinct = comments.groupby("rule").commenter.nunique()
    overview = pd.DataFrame([{"Rule": RULES[k], "EPA office": RULE_META[k][1], "Proposed": RULE_META[k][2],
                              "Final": RULE_META[k][3], "Paragraphs": sim[k]["n"],
                              "Distinct commenters": int(distinct.get(k, 0)), "People": int(people.get(k, 0))}
                             for k in RULES])
    st.dataframe(overview, hide_index=True, column_config={
        "Paragraphs": st.column_config.NumberColumn(format="localized"),
        "Distinct commenters": st.column_config.NumberColumn(format="localized"),
        "People": st.column_config.NumberColumn("People incl. campaigns", format="localized")})
    st.altair_chart(rewrite_chart(rates).properties(title="How much of each proposed rule was rewritten"),
                    width="stretch")

    st.subheader("What “rewritten” looks like")
    ex = paras[(paras.rule == "pfas") & paras.revised & paras.best_final_text.ne("") & paras.n_chars.between(150, 700)
               & paras.best_ratio.between(0.3, 0.72) & ~paras.text.str.startswith("[Table]")]
    ex = ex.sort_values(["cite_attention", "attention"], ascending=False).iloc[0]
    st.markdown(f"<p class='redline-meta'>PFAS rule, {section_name(ex.section)}. Proposed in 2023, final in 2024. "
                f"Kept {ex.best_ratio:.0%} of its wording, so it counts as rewritten.</p>"
                + legend_line() + redline_html(ex.text, ex.best_final_text), unsafe_allow_html=True)
    st.markdown("<p class='quiet'>Every proposed paragraph and table in every rule was compared like this. Open "
                "<b>Read the changes</b> to see any of them, and who commented on it.</p>", unsafe_allow_html=True)

with matter:
    st.subheader("Were paragraphs with more commenters rewritten more often?")
    m = measure_picker("att_measure")
    R = res["measures"][m]
    v = R["all"].get("rr_any_vs_none")
    if v:
        st.markdown(f"<p class='finding'>All {N_RULES} rules, comparing within each rule: paragraphs with commenters "
                    f"were rewritten <b>{times(v['rr'])}</b> as often as those without (95% range "
                    f"{span(v['lo'], v['hi'])}), <b>{verdict(v['lo'], v['hi'])}</b>.</p>", unsafe_allow_html=True)
    for col, k in zip(grid(len(RULES)), RULES):
        r = R[k]
        with col:
            st.altair_chart(rate_chart(group_rows(r), RULES[k], "Distinct commenters on the paragraph"),
                            width="stretch")
            if "rr_any_vs_none" in r:
                v = r["rr_any_vs_none"]
                st.markdown(f"<p class='quiet'>With any commenters vs none: rewritten {times(v['rr'])} as often "
                            f"(95% range {span(v['lo'], v['hi'])}), {verdict(v['lo'], v['hi'])}.</p>",
                            unsafe_allow_html=True)
            else:
                st.markdown("<p class='quiet'>Too few paragraphs had no commenters under this count (fewer than "
                            "5), so there is no fair “none” group to compare against.</p>", unsafe_allow_html=True)
    st.markdown("<p class='quiet'>Bars show the share rewritten, with the number of paragraphs in brackets; the "
                "black lines show the 95% range from resampling, so overlapping ranges mean the difference could be "
                "chance. Groups of fewer than 5 paragraphs are not shown. The rules are never "
                "pooled directly: some changed far more than others overall, which would distort a combined bar.</p>",
                unsafe_allow_html=True)
    with st.expander("See the numbers"):
        T = pd.concat([group_rows(R[k], min_n=1).assign(Rule=RULES[k]) for k in RULES])
        st.dataframe(T[["Rule", "group", "n", "rate", "lo", "hi"]], hide_index=True, column_config={
            "group": "Commenters", "n": "Paragraphs", "rate": st.column_config.NumberColumn("Rewritten", format="percent"),
            "lo": st.column_config.NumberColumn("Range low", format="percent"),
            "hi": st.column_config.NumberColumn("Range high", format="percent")})

with who:
    st.subheader("Who took part")
    for col, k in zip(grid(len(RULES)), RULES):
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
    for panel, key in [("All rules, within-rule comparison", "all"), *((RULES[k], k) for k in RULES)]:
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
    q = f3.text_input("Search the proposed text", placeholder="for example: monitoring, Hazard Index, respirator",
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
    n_checked = len(pd.read_csv("data/type_overrides.csv")) if os.path.exists("data/type_overrides.csv") else 0
    steps = [
        ("Pick the rules.", f"The {N_RULES} EPA rules listed under Start here were proposed in 2023 and finalized in "
         "2024, and the Federal Register prints both versions of their regulatory text section by section, so the two "
         "can be compared line by line. They come from "
         f"{WORDS.get(len({m[1] for m in RULE_META.values()}), 'several')} different EPA offices."),
        ("Compare the rule text.", "Every paragraph and table of each proposed rule is matched to the closest text in "
         "the final rule. If less than 75% of its wording survives anywhere in the final rule, it counts as rewritten. "
         "Renumbered or moved text is not counted as a change, and a placeholder such as “[DATE 90 DAYS AFTER "
         "PUBLICATION]” filled in with the actual date is not counted as a change either."),
        ("Collect the comments.", f"{len(comments):,} public submissions from Regulations.gov, via the public "
         "Mirrulations archive, including the text of attached PDF and Word files; scanned letters were read with "
         "OCR. A submission counts when it arrived between 30 days before the proposal was published and the day "
         "the final rule was published, which leaves out comments on older or later actions in the same docket."),
        ("Count each commenter once.", "Identical form letters are grouped, and multi-part filings by one organization "
         "are merged. A local language model sorted organizations into industry and utilities, government agencies, "
         f"advocacy groups and researchers; {n_checked} filings by large commenters were checked and corrected by "
         "hand."),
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
                         "±": round(ev[k].get(f"{mm}_sd", {}).get("acc@1", float("nan")), 3),
                         "Right section in top 5": ev[k][mm]["acc@5"], "Answer-key passages": ev[k]["n_labeled_chunks"],
                         "Comments": ev[k]["n_labeled_comments"]}
                        for k in RULES for mm in METHODS])
    st.dataframe(acc, hide_index=True, column_config={
        "First guess right": st.column_config.NumberColumn(format="percent"),
        "±": st.column_config.NumberColumn(format="percent", help="Standard deviation: for random picks, over 200 "
                                           "draws; for the matchers, over 1,000 resamples of whole comments."),
        "Right section in top 5": st.column_config.NumberColumn(format="percent")})
    pooled = ev["pooled"]
    st.markdown(
        "<p class='quiet'>Only confident matches are kept: the cutoff is set where "
        f"{pooled['precision_above']:.0%} of the answer-key passages above it name exactly the right section "
        "(near misses in a neighbouring section count as wrong), 10 points better than keeping every passage's best "
        f"match ({pooled.get('base_precision', 0):.0%}). Above the cutoff: " +
        "; ".join(f"{RULES[k]}, " + (f"{ev[k]['precision_above']:.0%} right on {ev[k]['labeled_above']} passages"
                                     if ev[k]["precision_above"] is not None else "no answer-key passages")
                  + f", {ev[k]['chunks_matched']:,} of {ev[k]['chunks_total']:,} comment passages kept"
                  for k in RULES) + ".</p>", unsafe_allow_html=True)
    few = [in_text(RULES[k]) for k in RULES if ev[k]["n_labeled_chunks"] < 50]
    if few:
        st.markdown(f"<p class='quiet'>Few comments cite sections by number for {', '.join(few)}, so the "
                    f"text-match results for {'that rule are' if len(few) == 1 else 'those rules are'} the least "
                    "certain.</p>", unsafe_allow_html=True)

    with st.expander("Advanced: regression results"):
        def forest(rows, title):
            rows = rows[~rows.term.str.startswith("rule:") & (rows.term != "paragraph length (log chars)")]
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
        if res.get("sensitivity"):
            st.markdown("**Does the answer depend on where “rewritten” is drawn?** Same within-rule comparison "
                        "(paragraphs with any commenters vs none), with stricter and looser cutoffs.")
            st.dataframe(pd.DataFrame([{
                "Rewritten means less than": f"{r_['threshold']:.0%} of wording kept",
                "Share rewritten": r_["share_rewritten"],
                "Text match": f"{times(r_['similarity']['rr'])} ({span(r_['similarity']['lo'], r_['similarity']['hi'])})",
                "Named the section": f"{times(r_['citation']['rr'])} ({span(r_['citation']['lo'], r_['citation']['hi'])})"}
                for r_ in res["sensitivity"]]), hide_index=True,
                column_config={"Share rewritten": st.column_config.NumberColumn(format="percent")})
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
        f"- {N_RULES.capitalize()} rules from one year, so this describes these rules, not EPA rulemaking in general. "
        "Rules whose proposals were not printed section by section could not be compared and were skipped.\n"
        "- Patterns, not causes: contested paragraphs draw comments and also change for other reasons, such as court "
        "decisions, new data or White House review.\n"
        "- Text matching is approximate, and its answer key comes from technical comments that cite sections.\n"
        "- Only the rule text is compared; the EPA's explanations in the preamble are not.\n"
        "- Sources: Federal Register API; Regulations.gov comments via the Mirrulations public archive.")
    st.caption(" ".join(f"{RULES[k]}: {RULE_META[k][4]} (proposed {RULE_META[k][2]}, final {RULE_META[k][3]})."
                        for k in RULES))

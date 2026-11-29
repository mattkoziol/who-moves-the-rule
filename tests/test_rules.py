import pandas as pd
from rules import paragraphs, revision

PROP = b"""<PRORULE><REGTEXT>
<SECTION><SECTNO>\xc2\xa7 141.61</SECTNO><SUBJECT>Maximum contaminant levels.</SUBJECT>
<P>(a) The maximum contaminant level for PFOA is 4.0 nanograms per liter in community water systems.</P>
<P>(b) [Reserved]</P>
<P>(c) Systems must monitor quarterly for the first year and annually thereafter unless waived by the State.</P>
</SECTION>
<SECTION><SECTNO>\xc2\xa7 141.900</SECTNO>
<P>(a) This subpart applies to all community and non-transient non-community water systems serving people.</P>
</SECTION></REGTEXT></PRORULE>"""

FINAL = b"""<RULE><REGTEXT>
<SECTION><SECTNO>\xc2\xa7 141.61</SECTNO>
<P>(a) The maximum contaminant level for PFOA is 4.0 nanograms per liter in community water systems.</P>
<P>(c) Systems must complete initial monitoring within three years using samples from two consecutive quarters.</P>
</SECTION></REGTEXT></RULE>"""


def test_paragraphs_parse_sections_and_drop_short():
    p = paragraphs(PROP)
    assert list(p.columns[:3]) == ["section", "idx", "text"]
    assert p["section"].tolist() == ["141.61", "141.61", "141.900"]
    assert not p["text"].str.contains("Reserved").any()


def test_identical_paragraph_not_revised():
    r = revision(paragraphs(PROP), paragraphs(FINAL)).set_index("idx")
    row = r[r.section == "141.61"].iloc[0]
    assert row.best_ratio == 1.0 and not row.revised


def test_rewritten_paragraph_revised():
    r = revision(paragraphs(PROP), paragraphs(FINAL))
    row = r[r.text.str.contains("quarterly")].iloc[0]
    assert row.best_ratio < 0.75 and row.revised


def test_missing_section_searches_whole_final_rule():
    r = revision(paragraphs(PROP), paragraphs(FINAL))
    row = r[r.section == "141.900"].iloc[0]
    assert row.revised and row.best_final_text != ""


def test_renumbered_section_not_revised():
    final = paragraphs(FINAL.replace(b"141.61", b"141.902"))
    r = revision(paragraphs(PROP), final)
    assert not r[r.text.str.contains("PFOA")].iloc[0].revised


def test_empty_final_counts_as_removed():
    r = revision(paragraphs(PROP), paragraphs(b"<RULE></RULE>"))
    assert (r.best_ratio == 0).all() and r.revised.all()


def test_only_non_date_placeholders_are_flagged():
    prop = paragraphs(PROP)
    prop.loc[len(prop)] = ["141.61", 9, "(4) The effective date for paragraph (c) is [DATE OF PUBLICATION OF FINAL RULE IN THE FEDERAL REGISTER]."]
    prop.loc[len(prop)] = ["141.61", 10, "(5) Systems must report the [NAME OF THE STATE PRIMACY AGENCY] by the deadline."]
    r = revision(prop, paragraphs(FINAL))
    assert r.placeholder.tolist() == [False, False, False, False, True]


TABLES = b"""<PRORULE><REGTEXT>
<SECTION><SECTNO>\xc2\xa7 141.XX.</SECTNO>
<P>(a) Each system shall report the results of monitoring to the State within ten days after the end of the quarter.</P>
<FP>Systems serving 3,300 or fewer persons may request a waiver of the second year of quarterly monitoring requirements.</FP>
<GPOTABLE><TTITLE>Table 1</TTITLE><BOXHD><CHED>Compound</CHED><CHED>MCL (ppt)</CHED></BOXHD>
<ROW><ENT>PFOA</ENT><ENT>4.0</ENT></ROW><ROW><ENT>PFOS</ENT><ENT>4.0</ENT></ROW></GPOTABLE>
</SECTION></REGTEXT></PRORULE>"""


def test_units_include_flush_paragraphs_and_tables_and_clean_sectno():
    p = paragraphs(TABLES)
    assert p.section.unique().tolist() == ["141.XX"]
    assert len(p) == 3
    table = p.text.iloc[2]
    assert table.startswith("[Table]") and "PFOA | 4.0" in table and "PFOS | 4.0" in table


def test_paragraph_moved_to_other_existing_section_not_revised():
    final = paragraphs(FINAL + b"")
    moved = PROP.replace(b"\xc2\xa7 141.900", b"\xc2\xa7 141.61")  # 141.900 text now sits under 141.61 in the proposal
    final = paragraphs(b"""<RULE><REGTEXT><SECTION><SECTNO>\xc2\xa7 141.61</SECTNO><P>(z) unrelated text about laboratory certification for analytical methods.</P></SECTION>
<SECTION><SECTNO>\xc2\xa7 141.905</SECTNO><P>(a) This subpart applies to all community and non-transient non-community water systems serving people.</P></SECTION></REGTEXT></RULE>""")
    r = revision(paragraphs(moved), final)
    row = r[r.text.str.contains("This subpart applies")].iloc[0]
    assert not row.revised and row.best_ratio == 1.0


def test_filled_in_date_placeholder_is_not_a_rewrite():
    import pandas as pd
    prop = pd.DataFrame({"section": ["751.107"], "idx": [0], "text": [
        "(1) After [DATE 90 DAYS AFTER DATE OF PUBLICATION OF FINAL RULE IN THE FEDERAL REGISTER ], all persons are "
        "prohibited from manufacturing methylene chloride for consumer use."]})
    final = pd.DataFrame({"section": ["751.107"], "idx": [0], "text": [
        "(1) After August 6, 2024, all persons are prohibited from manufacturing methylene chloride for consumer use."]})
    r = revision(prop, final)
    assert not r.revised.iloc[0] and r.best_ratio.iloc[0] > 0.95
    assert r.best_final_text.iloc[0].startswith("(1) After August 6, 2024")


def test_normalize_dates_replaces_placeholders_and_written_dates():
    from rules import normalize_dates
    assert normalize_dates("before [DATE 150 DAYS AFTER DATE OF PUBLICATION OF FINAL RULE IN THE FEDERAL REGISTER ] and") == "before DATE and"
    assert normalize_dates("Beginning on May 8, 2025, each person") == "Beginning on DATE, each person"

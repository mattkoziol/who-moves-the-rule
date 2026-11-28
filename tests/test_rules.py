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


def test_missing_section_counts_as_removed():
    r = revision(paragraphs(PROP), paragraphs(FINAL))
    row = r[r.section == "141.900"].iloc[0]
    assert row.best_ratio == 0.0 and row.revised and row.best_final_text == ""

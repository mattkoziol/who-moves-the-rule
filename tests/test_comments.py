from comments import campaigns, clean_text, looks_like_org, submitter_from_title


def test_submitter_from_title():
    assert submitter_from_title("Comment submitted by Edison Electric Institute (EEI)") == "Edison Electric Institute (EEI)"
    assert submitter_from_title("Mass Comment Campaign sponsored by Clean Water Action. (web)") == "Clean Water Action"
    assert submitter_from_title("Comment submitted by Minnesota Pollution Control Agency  (MPCA)") == "Minnesota Pollution Control Agency (MPCA)"
    assert submitter_from_title("Anonymous public comment") == "Anonymous"
    assert submitter_from_title("Mass comment campaign submitted by Arthur Bell") == "Arthur Bell"
    assert submitter_from_title("Comment submitted by F. T. (no surname provided)") == "F. T."


def test_looks_like_org():
    for org in ["Fairfax Water", "Town of Petersburgh, NY", "National Association of Clean Water Agencies (NACWA)",
                "Monterey One Water", "Toyota Motor North America, Inc.", "Sierra Club", "Earthjustice"]:
        assert looks_like_org(org), org
    for person in ["David Patton", "Jonathan O'Donnell", "Nancy Anne Earl", "Anonymous", "Virginia Lee"]:
        assert not looks_like_org(person), person


def test_clean_text_strips_html_and_boilerplate():
    assert clean_text("<p>See attached file(s)</p>") == ""
    assert clean_text("<b>PFAS</b>  must&nbsp;go") == "PFAS must go"


def test_campaigns_group_near_duplicates():
    base = "I urge EPA to finalize the strongest possible limits on PFAS in drinking water to protect my family. " * 3
    texts = [base, base.replace("my family", "my kids"), "Completely different technical comment about monitoring "
             "frequency and laboratory capacity for small systems in rural areas." * 3, ""]
    ids = campaigns(texts)
    assert ids[0] == ids[1] and ids[2] != ids[0] and ids[3] not in (ids[0], ids[2])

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


def test_org_key_merges_multipart_submissions():
    from comments import org_key
    a = org_key("Earthjustice et al. Appendix (Part 2 of 4)")
    assert a == org_key("Earthjustice et al. (Part 1 of 4)") == org_key("Earthjustice et al.")
    assert org_key("Environmental and Public Health Organizations [Batch 4 of 20]") == \
        org_key("Environmental and Public Health Organizations (Batch 13 of 20)")
    assert org_key("California Air Resources Board (CARB) (Part 1 of 5)") == org_key("California Air Resources Board (CARB)")
    assert org_key("Sierra Club") != org_key("Earthjustice")


def test_campaigns_ignore_punctuation_runs():
    toc = "Table of Contents " + "." * 600 + " 1 " + "-" * 400
    a = toc + " Honda supports a longer phase-in for medium-duty vans and asks EPA to revise the PHEV utility factor."
    b = toc + " Growth Energy urges EPA to credit ethanol blends and low-carbon fuels in the greenhouse gas standards."
    ids = campaigns([a, b])
    assert ids[0] != ids[1]


def test_campaigns_do_not_chain():
    words = [f"word{i}" for i in range(500)]
    a = " ".join(words[:300])
    b = " ".join(words[100:400])
    c = " ".join(words[200:500])
    ids = campaigns([a, b, c], threshold=0.6)
    assert len(set(ids)) >= 2


def test_campaigns_require_similar_length():
    letter = "I support the strongest possible PFAS limits to protect drinking water for every community. " * 4
    long_doc = letter + " ".join(f"technical point {i} about laboratory capacity and treatment costs" for i in range(300))
    ids = campaigns([letter, long_doc])
    assert ids[0] != ids[1]


def test_comment_window_starts_30_days_before_proposal_and_ends_at_final():
    from comments import comment_window
    assert comment_window("2023-03-29", "2024-04-26") == ("2023-02-27", "2024-04-26")


def test_received_date_falls_back_to_posted_date():
    from comments import received_date
    assert received_date({"receiveDate": "2023-05-15T04:00:00Z", "postedDate": "2023-06-13T04:00:00Z"}) == "2023-05-15"
    assert received_date({"receiveDate": None, "postedDate": "2023-06-13T04:00:00Z"}) == "2023-06-13"


def test_load_comments_keeps_only_the_rulemaking_window(tmp_path, monkeypatch):
    import json

    import comments
    monkeypatch.setattr(comments, "RAW", tmp_path)
    (tmp_path / "D" / "comments").mkdir(parents=True)
    for cid, day in [("D-1", "2022-04-01"), ("D-2", "2023-03-01"), ("D-3", "2024-04-25"), ("D-4", "2024-04-26")]:
        rec = {"data": {"id": cid, "attributes": {"receiveDate": day + "T04:00:00Z", "title": "Anonymous public comment",
                                                    "comment": "A substantive comment about the proposed standard."}}}
        (tmp_path / "D" / "comments" / f"{cid}.json").write_text(json.dumps(rec))
    df = comments.load_comments("D", window=("2023-02-27", "2024-04-26"))
    assert df.comment_id.tolist() == ["D-2", "D-3"]
    assert df.received.tolist() == ["2023-03-01", "2024-04-25"]

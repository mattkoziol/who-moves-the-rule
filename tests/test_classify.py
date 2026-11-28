from classify import TYPES, commenter_type, parse_label


def test_parse_label():
    assert parse_label('{"type": "advocacy"}') == "advocacy"
    assert parse_label('{"type": "Regulated industry"}') == "regulated_industry"
    assert parse_label("nonsense") == "other"


def test_short_individual_comments_skip_the_model():
    calls = []
    assert commenter_type("Jo Rodgers", False, 400, llm=lambda n: calls.append(n)) == "individual"
    assert commenter_type("Anonymous", False, 90_000, llm=lambda n: calls.append(n)) == "individual"
    assert calls == []


def test_long_filings_with_person_like_names_use_the_model():
    assert commenter_type("Mercedes-Benz AG", False, 40_000, llm=lambda n: "regulated_industry") == "regulated_industry"


def test_overrides_win():
    over = {"PFAS Regulatory Coalition": "regulated_industry"}
    assert commenter_type("PFAS Regulatory Coalition", True, 9_000, llm=lambda n: "advocacy",
                          overrides=over) == "regulated_industry"


def test_orgs_use_the_model():
    assert commenter_type("Sierra Club", True, 300, llm=lambda n: "advocacy") == "advocacy"
    assert set(TYPES) == {"regulated_industry", "government", "advocacy", "academic", "individual", "other"}

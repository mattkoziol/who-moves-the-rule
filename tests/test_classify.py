from classify import TYPES, commenter_type, parse_label


def test_parse_label():
    assert parse_label('{"type": "advocacy"}') == "advocacy"
    assert parse_label('{"type": "Regulated industry"}') == "regulated_industry"
    assert parse_label("nonsense") == "other"


def test_individuals_skip_the_model():
    calls = []
    assert commenter_type("Jo Rodgers", False, llm=lambda n: calls.append(n)) == "individual"
    assert commenter_type("Anonymous", False, llm=lambda n: calls.append(n)) == "individual"
    assert calls == []


def test_orgs_use_the_model():
    assert commenter_type("Sierra Club", True, llm=lambda n: "advocacy") == "advocacy"
    assert set(TYPES) == {"regulated_industry", "government", "advocacy", "academic", "individual", "other"}

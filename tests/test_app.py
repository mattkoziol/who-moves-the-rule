import os

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(__file__))
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data/app/results.json")),
                                reason="run 05_export.py first")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def test_start_here_states_findings_and_scale(app):
    labels = [m.label for m in app.metric]
    assert "Paragraphs compared" in labels and "Distinct commenters" in labels
    text = " ".join(m.value for m in app.markdown)
    assert "rewrote" in text and "Kept" in text


def test_did_comments_matter_each_measure(app):
    for v in app.radio(key="att_measure").options:
        app.radio(key="att_measure").set_value(v).run()
        assert not app.exception


def test_who_commented_each_measure_and_rule(app):
    for v in app.radio(key="who_measure").options:
        app.radio(key="who_measure").set_value(v).run()
        assert not app.exception
    for v in app.radio(key="cm_rule").options:
        app.radio(key="cm_rule").set_value(v).run()
        assert not app.exception


def test_read_the_changes_filters_and_empty_search(app):
    for rule in app.radio(key="ex_rule").options:
        app.radio(key="ex_rule").set_value(rule).run()
        for show in app.radio(key="ex_show").options:
            app.radio(key="ex_show").set_value(show).run()
            assert not app.exception
    app.text_input(key="ex_q").input("zzzz-no-such-text").run()
    assert not app.exception and any("No paragraphs match" in i.value for i in app.info)


def test_explorer_survives_stale_row_selection(app):
    app.radio(key="ex_rule").set_value(app.radio(key="ex_rule").options[1]).run()
    app.session_state["ex_table"] = {"selection": {"rows": [400], "columns": [], "cells": []}}
    app.radio(key="ex_rule").set_value(app.radio(key="ex_rule").options[0]).run()
    assert not app.exception
    app.session_state["ex_table"] = {"selection": {"rows": [400], "columns": [], "cells": []}}
    app.run()
    assert not app.exception


def test_every_rule_is_shown_and_selectable(app):
    from config import RULES
    overview = next(d.value for d in app.dataframe if "EPA office" in d.value.columns)
    assert len(overview) == len(RULES)
    assert len(app.radio(key="ex_rule").options) == len(RULES)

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


def test_overview_metrics(app):
    labels = [m.label for m in app.metric]
    assert "Proposed paragraphs" in labels and any(l.startswith("Risk ratio: commented vs. not") for l in labels)


def test_every_rule_filter_renders(app):
    for v in app.radio(key="ov_rule").options:
        app.radio(key="ov_rule").set_value(v).run()
        assert not app.exception
    for v in app.radio(key="who_rule").options:
        app.radio(key="who_rule").set_value(v).run()
        assert not app.exception


def test_explorer_filters_and_empty_search(app):
    for rule in app.selectbox(key="ex_rule").options:
        app.selectbox(key="ex_rule").set_value(rule).run()
        for show in app.selectbox(key="ex_show").options:
            app.selectbox(key="ex_show").set_value(show).run()
            assert not app.exception
    app.text_input(key="ex_q").input("zzzz-no-such-text").run()
    assert not app.exception and any("No paragraphs match" in i.value for i in app.info)


def test_commenters_tab_each_rule(app):
    for rule in app.selectbox(key="cm_rule").options:
        app.selectbox(key="cm_rule").set_value(rule).run()
        assert not app.exception


def test_measure_toggle_renders_every_tab(app):
    for v in app.radio(key="measure").options:
        app.radio(key="measure").set_value(v).run()
        assert not app.exception
        app.selectbox(key="ex_show").set_value("Commented on only").run()
        assert not app.exception


def test_explorer_survives_stale_row_selection(app):
    app.selectbox(key="ex_rule").set_value("Vehicle emissions (MY 2027+)").run()
    table_key = "ex_table"
    app.session_state[table_key] = {"selection": {"rows": [400], "columns": [], "cells": []}}
    app.selectbox(key="ex_rule").set_value("PFAS drinking water").run()
    assert not app.exception
    app.session_state[table_key] = {"selection": {"rows": [400], "columns": [], "cells": []}}
    app.run()
    assert not app.exception

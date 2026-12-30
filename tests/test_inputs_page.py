"""The box on Run and review that ranks the inputs."""

import json

import pytest

from openeap.hec import input_tests, session
from test_fema_page import SCRIPT
from test_longer import button, dam, fake, ran, researched, words  # noqa: F401


def test_the_box_says_what_comes_starts_it_and_shows_the_ranking(dam, fake, monkeypatch):  # noqa: F811
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    run = ran(dam)
    began = []
    monkeypatch.setattr(session, "start_inputs", lambda path, outdir: began.append(path))
    at = AppTest.from_string(SCRIPT.replace("web_fema", "web_inputs"), default_timeout=90)
    at.session_state["file"] = str(dam.path)
    at.run()
    assert not at.exception and "times in 1D" in words(at)
    button(at, "inputs-go").click().run()
    assert began == [dam.path]
    test = {"key": "roughness", "name": "Roughness of the whole valley", "low": "20% smoother", "high": "20% rougher", "basis": "HEC's dam break guidance"}
    found = {"sdf": {"rank": [{"key": "roughness", "middle_ft": 1.4, "most_ft": 2.0}], "places": []}}
    to = dam.path.parent / "out" / "hec" / "ras" / input_tests.DONE
    to.write_text(json.dumps({"mark": "then", "tests": [test], "floods": found, "failed": {}, "own_method": "2d"}))
    at.run()
    assert not at.exception and "older version of the model" in words(at) and "These runs are in 1D and your model is 2D" in words(at)
    assert [d.value["Change at the middle section, ft"][0] for d in at.dataframe] == [1.4]
    assert run is not None

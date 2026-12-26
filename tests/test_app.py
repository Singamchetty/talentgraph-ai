"""The web app: bring your own key, chat, shortlist and resume library."""

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import llm as llm_module
from conftest import ROOT


@pytest.fixture
def app(cohere_api, workspace, monkeypatch):
    real = llm_module.CohereLLM
    client = httpx.Client(transport=httpx.MockTransport(cohere_api.handle))
    monkeypatch.setattr(llm_module, "CohereLLM", lambda key: real(key, httpx_client=client, sleep=lambda s: None))
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def open_view(app, name):
    app.session_state["view"] = name
    app.run()
    assert not app.exception


def search(app, cohere_api):
    app.text_input[0].input("user-key")
    press(app, "Connect")
    cohere_api.needs(must=["React"], years=3, title="React Developer")
    app.chat_input[0].set_value("React, 3+ years").run()
    assert not app.exception


def test_key_is_required_then_chat_works(app, cohere_api):
    assert not app.exception and not app.chat_input  # locked without a key
    search(app, cohere_api)
    text = " ".join(m.value for m in app.markdown)
    assert "React Developer" in text and "user-key" not in text
    press(app, "Forget key")
    assert not app.chat_input and "agent" not in app.session_state


def test_resumes_can_be_browsed_without_a_key(app):
    open_view(app, "Resumes")
    assert any("Showing 100 of 100" in c.value for c in app.caption)
    next(t for t in app.text_input if t.label.startswith("Filter")).input("Jane Smith").run()
    assert any("Showing 1 of 100" in c.value for c in app.caption)
    assert "jane.smith@example.com" in app.text[0].value


def test_shortlist_controls_drive_the_agent(app, cohere_api):
    search(app, cohere_api)
    open_view(app, "Shortlist")
    assert [m.value for m in app.metric][0] == "100"
    press(app, "Re-rank")
    assert any("Nothing changed" in i.value for i in app.info)

    cohere_api.call("refine_requirements", min_years_experience=8)
    app.slider(key="req_years").set_value(8.0)
    press(app, "Re-rank")
    assert app.session_state["view"] == "Chat"
    assert app.session_state["chat"][-2]["text"].endswith("set the minimum experience to 8 years")
    assert app.session_state["agent"].state["requirements"]["min_years_experience"] == 8

    open_view(app, "Shortlist")
    cohere_api.call("compare_candidates",
                    candidate_ids=[c["id"] for c in app.session_state["agent"].state["shortlist"][:2]])
    cohere_api.say("Compared.")
    press(app, "Compare")
    assert app.session_state["chat"][-1]["text"] == "Compared."

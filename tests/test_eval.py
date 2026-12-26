"""The evaluation script, against the fake server."""

import json
import os
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "eval"))
_cwd = os.getcwd()
import run_eval  # noqa: E402
os.chdir(_cwd)


@pytest.fixture
def ready(workspace, llm, cohere_api, monkeypatch):
    for name in ("eval", "docs"):
        (workspace / name).mkdir()
    monkeypatch.setattr(run_eval, "ROOT", workspace)
    monkeypatch.setattr(run_eval, "CohereLLM", lambda key: llm)
    monkeypatch.setattr(sys, "argv", ["run_eval.py"])
    monkeypatch.setenv("COHERE_API_KEY", "x")
    backend = {"must_have_skills": ["Python"], "nice_to_have_skills": [], "min_years_experience": 1,
               "education_level": "any"}
    for want in [j["expected"] for j in run_eval.QUESTIONS["jobs"]] + [backend]:
        cohere_api.requirements.append({"is_candidate_search": True, "title": "T", **want})
    for _ in run_eval.QUESTIONS["chat"]:
        cohere_api.say("Here is what I found.")
    return workspace


def test_full_run_measures_all_38_questions(ready):
    with pytest.raises(SystemExit) as end:
        run_eval.main()
    assert end.value.code == 0
    result = json.loads((ready / "eval" / "results.json").read_text())
    assert (result["questions"], result["errors"]) == (38, 0)
    assert result["summary"]["chat"]["faithfulness"] == 0.5  # the fake judge rejects half
    assert result["summary"]["ranking"]["skills_f1"] == 1
    assert "Complete: 38 of 38" in (ready / "docs" / "evaluation.md").read_text()


def test_failures_are_reported_not_skipped(ready, cohere_api):
    cohere_api.fail["judge"] = [500]
    with pytest.raises(SystemExit) as end:
        run_eval.main()
    assert end.value.code == 1
    text = (ready / "docs" / "evaluation.md").read_text()
    assert "INCOMPLETE: 37 of 38" in text and "- c01:" in text


def test_every_question_has_labels(workspace):
    labels = run_eval.Labels()
    for q in run_eval.QUESTIONS["search"]:
        assert labels.match(q["relevant_if"]), q["id"]
    for j in run_eval.QUESTIONS["jobs"]:
        assert labels.match(j["qualified_if"], j.get("min_years", 0), j.get("degree", "")), j["id"]

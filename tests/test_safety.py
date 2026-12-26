"""Grounding, failure handling and safety limits."""

import json

import pytest

from llm import CohereLLM, LLMError
from matching_agent import apply_changes, clean_requirements
from scoring import find_skill, parse_resume, years_of_experience
from datetime import date

PYTHON_KAFKA = dict(must=["Python", "Django"], nice=["Kafka"], years=2)


def analysis_requests(api):
    return [b["messages"][1]["content"] for k, b in api.requests if k == "analysis"]


def test_invented_quotes_do_not_change_scores(agent, cohere_api):
    cohere_api.needs(**PYTHON_KAFKA)
    fake = [{"label": f"R{i}", "strengths": [], "gaps": [], "improvement_suggestions": [],
             "skills": [{"skill": "Kafka", "level": "demonstrated",
                         "evidence": "Ran the world's largest Kafka cluster"}]} for i in range(1, 6)]
    cohere_api.analyses = [{"candidates": fake}, {"candidates": fake}]
    agent.ask("python job")
    jane = next(c for c in agent.state["shortlist"] if c["id"] == "jane_smith")
    assert jane["nice_to_have"]["Kafka"]["level"] == "missing"


def test_contact_details_never_reach_cohere(agent, cohere_api):
    cohere_api.needs(**PYTHON_KAFKA)
    agent.ask("python job")
    sent = json.dumps([b for k, b in cohere_api.requests if k in ("embed", "analysis")])
    assert analysis_requests(cohere_api)
    assert "@example.com" not in sent and "(555)" not in sent and "John Doe" not in sent


def test_embeddings_are_cached_on_disk(agent, cohere_api):
    agent.index.load()
    first = sum(k == "embed" for k, _ in cohere_api.requests)
    agent.index.load()
    assert first and sum(k == "embed" for k, _ in cohere_api.requests) == first


def test_deep_analysis_uses_two_calls_and_is_reused(agent, cohere_api):
    cohere_api.needs(**PYTHON_KAFKA)
    full = {"candidates": [{"label": f"R{i}", "skills": [], "strengths": [], "gaps": [],
                            "improvement_suggestions": []} for i in range(1, 6)]}
    cohere_api.analyses = [full, full]
    agent.ask("python job")
    assert len(analysis_requests(cohere_api)) == 2
    cohere_api.call("refine_requirements", min_years_experience=1)  # skills unchanged
    agent.ask("1 year is enough")
    kept = {c["id"] for c in agent.state["previous_shortlist"]} >= {c["id"] for c in agent.state["shortlist"]}
    assert len(analysis_requests(cohere_api)) == (2 if kept else 3)


@pytest.mark.parametrize("broken", ["embed", "analysis"])
def test_pipeline_survives_a_cohere_outage(agent, cohere_api, broken):
    cohere_api.fail[broken] = [500] * 10
    cohere_api.needs(**PYTHON_KAFKA)
    agent.ask("python job")
    assert len(agent.state["shortlist"]) == 10


def test_failed_turn_leaves_the_conversation_usable(agent, cohere_api):
    cohere_api.fail["requirements"] = [500]
    assert "could not read" in agent.ask("python job")
    cohere_api.call("start_new_search", request="python job")
    cohere_api.needs(**PYTHON_KAFKA)
    agent.ask("try again")
    assert agent.state["shortlist"]


def test_rate_limit_is_retried_then_reported(llm, cohere_api):
    cohere_api.fail["chat"] = [429, 429]
    cohere_api.say("ok")
    assert llm.chat([{"role": "user", "content": "hi"}]).text == "ok"
    cohere_api.fail["chat"] = [429] * 4
    with pytest.raises(LLMError, match="rate limit"):
        llm.chat([{"role": "user", "content": "hi"}])


def test_bad_key_error_does_not_contain_the_key(llm, cohere_api):
    cohere_api.fail["chat"] = [401]
    with pytest.raises(LLMError) as err:
        llm.chat([{"role": "user", "content": "hi"}])
    assert "test-key" not in str(err.value)


@pytest.mark.parametrize("path", ["matching_agent.py", "resumes/x.txt", "reports/../app.py", "/etc/x"])
def test_agent_writes_only_to_output_folders(agent, path):
    assert agent._tool_functions({})["write_file"](path, "x")["success"] is False


def test_tool_loop_is_capped(agent, cohere_api):
    cohere_api.needs(search=False)
    for _ in range(10):
        cohere_api.call("list_files", directory="jobs")
    assert "too many steps" in agent.ask("loop")


def test_bad_tool_calls_are_reported_not_raised(agent, cohere_api):
    cohere_api.needs(search=False)
    cohere_api.call("no_such_tool")
    cohere_api.call("compare_candidates", wrong=1)
    cohere_api.call("compare_candidates", candidate_ids=["Nobody Here", "Jane"])
    cohere_api.call("refine_requirements", add_must_have=["Go"])
    cohere_api.say("Sorry.")
    assert agent.ask("hello") == "Sorry."


def test_requirement_edits():
    req = clean_requirements({"must_have_skills": ["Python", "python", " "],
                              "nice_to_have_skills": ["Kafka", "Python"], "min_years_experience": "x"})
    assert (req["must_have_skills"], req["nice_to_have_skills"]) == (["Python"], ["Kafka"])
    assert req["min_years_experience"] == 0
    assert apply_changes(req, {"remove_skills": ["kafka"]})["nice_to_have_skills"] == []
    assert apply_changes(req, {"min_years_experience": 0, "add_must_have": ["Kafka"]})["nice_to_have_skills"] == []


def test_years_count_overlaps_once():
    text = "A (2018 - 2021)\nB (2020 - 2022)\nC (Jan 2024 - Present)"
    assert years_of_experience(text, date(2026, 1, 1)) == 6.0


def test_skill_matching():
    r = parse_resume("x", "x.txt", "X\nEXPERIENCE\n- Helped teams go live with React.js\nSKILLS\nPostgres, C++, JavaScript")
    assert find_skill(r, "React")["level"] == "demonstrated"
    assert find_skill(r, "SQL")["level"] == "listed"
    assert find_skill(r, "AWS or Postgres")["level"] == "listed"
    assert [find_skill(r, s)["level"] for s in ("Go", "Java", "C")] == ["missing"] * 3

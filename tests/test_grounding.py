"""Claim-level grounding of model text, at unit level and through the graph."""

import pytest

from grounding import Grounder
from rag import ResumeIndex
from scoring import score_candidate, decide

REQ = {"title": "x", "must_have_skills": ["Python", "FastAPI or Django", "Docker"],
       "nice_to_have_skills": ["Kafka"], "min_years_experience": 4, "education_level": "any"}


@pytest.fixture(scope="module")
def grounder():
    import os
    from conftest import ROOT
    old = os.getcwd()
    os.chdir(ROOT / "resumes" / "..")
    try:
        index = ResumeIndex()
        index.load()
    finally:
        os.chdir(old)
    shortlist = [{**(s := score_candidate(index.resumes[c], REQ)), "rank": i, **decide(s, REQ)}
                 for i, c in enumerate(["john_doe", "jane_smith", "emma_pereira"], 1)]
    return Grounder(index.resumes, shortlist, REQ, evidence="John Doe score 92.9; score_gap 12.5",
                    extra_numbers={12.5})


@pytest.mark.parametrize("text", [
    "John has demonstrated Kafka, but Jane lacks Kafka.",
    "John shows Kafka experience, which Jane does not.",
    "Jane Smith has Django and PostgreSQL, with no Kafka.",
    "Jane meets FastAPI or Django.",
    "John Doe leads Jane Smith by 12.5 points.",
    "How has Jane used Kafka in production?",
    "Jane should learn Kafka and Kubernetes.",
    "The role requires Kafka.",
    "**Jane Smith**\n- Django services\n- No Kafka",
    "| Skill | John Doe | Jane Smith |\n| --- | --- | --- |\n| Kafka | demonstrated | missing |",
    "| Candidate | Missing must-haves |\n| --- | --- |\n| John Doe | None |",
])
def test_true_or_uncheckable_text_passes(grounder, text):
    assert grounder.check(text).unsupported == []


@pytest.mark.parametrize("text", [
    "Jane has strong Kafka experience.",
    "Jane has Django but John lacks Kafka.",
    "John Doe has 25 years of experience.",
    "Jane Smith scored 99.",
    "John Doe leads Jane Smith by 40 points.",
    "**Jane Smith**\n- Kubernetes in production",
    "| Skill | John Doe | Jane Smith |\n| --- | --- | --- |\n| Kafka | demonstrated | listed |",
    "| Candidate | Score |\n| --- | --- |\n| Jane Smith | 97.3 |",
    "| Candidate | Missing must-haves |\n| --- | --- |\n| John Doe | Docker |",
])
def test_false_claims_are_caught(grounder, text):
    assert len(grounder.check(text).unsupported) == 1


def start(agent, cohere_api):
    cohere_api.needs(must=["Python", "Django"], nice=["Kafka"], years=2)
    agent.ask("python job")


def test_unsupported_answer_is_rewritten_before_the_user_sees_it(agent, cohere_api):
    start(agent, cohere_api)
    cohere_api.say("Jane Smith has strong Kafka experience.")
    cohere_api.say("Jane Smith has no Kafka experience.")
    steps = list(agent.send("Does Jane know Kafka?"))
    assert agent.reply() == "Jane Smith has no Kafka experience."
    assert "strong Kafka" not in " ".join(m.content for m in agent.state["messages"])
    assert [s["node"] for s in steps] == ["agent", "verify_answer", "agent", "verify_answer"]


def test_claim_that_stays_unsupported_is_flagged(agent, cohere_api):
    start(agent, cohere_api)
    for _ in range(2):
        cohere_api.say("Jane Smith has strong Kafka experience.")
    assert "Not confirmed by the resumes" in agent.ask("Does Jane know Kafka?")
    cohere_api.say("Sure.")  # the next turn starts clean
    assert agent.ask("ok") == "Sure."


def test_false_strengths_and_gaps_are_dropped(agent, cohere_api):
    start(agent, cohere_api)
    c = agent._assess("jane_smith", agent.state["requirements"], {
        "strengths": ["Django REST services", "Expert in Kafka"],
        "gaps": ["No Kafka experience", "No Python experience"], "skills": []})
    assert c["strengths"] == ["Django REST services"] and c["gaps"] == ["No Kafka experience"]
    assert c["dropped_claims"] == 2

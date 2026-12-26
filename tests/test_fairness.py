"""Paired runs: the same resumes under different names must give the same results.

Comparing only the final answers would miss leaks in who is retrieved, in what
order, and in what is sent to the model, so each of those is compared too.
"""

import json
import re

import pytest

import fs_tools
from llm import CohereLLM
from matching_agent import MatchingAgent
from rag import ResumeIndex
from scoring import scoring_text

JOBS = [dict(must=["Python", "Docker"], nice=["Kafka"], years=3, education="bachelor"),
        dict(must=["React"], years=0),
        dict(must=["SQL"], nice=["Airflow"], years=5)]


def rename_everyone(workspace):
    """Replace each resume with a text copy carrying another person's name and contact line."""
    files = sorted((workspace / "resumes").iterdir())
    texts = [fs_tools.read_file(f"resumes/{f.name}")["content"] for f in files]
    heads = [t.splitlines()[:2] for t in texts]
    for f in files:
        f.unlink()
    for text, head in zip(texts, reversed(heads)):
        name = re.sub(r"\W+", "_", head[0].lower())
        body = text.splitlines()[2:]
        (workspace / "resumes" / f"resume_{name}.txt").write_text("\n".join(head + body))


def run(llm, api, job):
    api.requests.clear()
    agent = MatchingAgent(llm, ResumeIndex(llm, cache_path=None))
    api.needs(**job)
    agent.ask("job")
    body = {cid: scoring_text(r) for cid, r in agent.index.resumes.items()}
    state = agent.state
    return {
        "retrieved": [body[c] for c in state["retrieved"]],
        "ranking": [(body[c["id"]], c["score"], c["decision"], c["borderline"], c["gaps"])
                    for c in state["shortlist"]],
        "counts": state["funnel"],
        "analysis prompts": [json.dumps(b) for k, b in api.requests if k == "analysis"],
        "embedded text": sorted(t for k, b in api.requests if k == "embed" for t in b["texts"]),
    }


@pytest.mark.parametrize("job", JOBS)
def test_swapping_names_changes_nothing(workspace, llm, cohere_api, job):
    before = run(llm, cohere_api, job)
    rename_everyone(workspace)
    after = run(llm, cohere_api, job)
    for part in before:
        assert before[part] == after[part], part


def test_name_and_contact_details_in_the_body_are_removed(workspace, llm):
    (workspace / "resumes" / "resume_zoe_ray.txt").write_text(
        "Zoe Ray\nzoe@example.com\nSUMMARY\nZoe Ray is an engineer. Mail zoe@example.com or (555) 010-9999.\n"
        "EXPERIENCE\nEngineer, Acme (2020 - Present)\n- Python\n")
    index = ResumeIndex()
    index.load()
    text = scoring_text(index.resumes["zoe_ray"])
    assert "Zoe" not in text and "@" not in text and "9999" not in text

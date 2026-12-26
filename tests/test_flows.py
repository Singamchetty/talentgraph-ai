"""Conversation flows from the assignment, end to end through the LangGraph agent."""

from pathlib import Path

BACKEND = dict(must=["Python", "FastAPI or Django", "PostgreSQL", "Docker"],
               nice=["Kafka", "Kubernetes"], years=4, education="bachelor", title="Backend Engineer")


def names(agent):
    return [c["name"] for c in agent.state["shortlist"]]


def nodes(steps):
    return list(dict.fromkeys(s["node"] for s in steps))


def tool_results(agent, name):
    return [m.content for m in agent.state["messages"] if getattr(m, "name", None) == name]


def test_flow_1_job_description_to_report(agent, cohere_api):
    cohere_api.needs(**BACKEND)
    steps = list(agent.send("Find candidates for jobs/senior_python_backend.txt"))

    assert nodes(steps) == ["parse_jd", "extract_requirements", "search_resumes", "rank_candidates",
                            "deep_analysis", "final_recommendation", "generate_report"]
    kind, body = next(r for r in cohere_api.requests if r[0] == "requirements")
    assert "analytics product" in body["messages"][1]["content"]  # the file was read
    state = agent.state
    assert state["funnel"]["Library"] == 100
    assert state["funnel"]["Round 1"] == len(state["shortlist"]) == 10
    assert names(agent)[:2] == ["John Doe", "Jane Smith"]
    assert state["shortlist"][0]["decision"] == "HIRE"
    borderline = [c for c in state["shortlist"] if c["borderline"]]
    assert borderline and all(len(c["missing_must_haves"]) <= 1 for c in borderline)
    report = Path(state["report_path"]).read_text()
    assert "John Doe" in report and "**Gaps**" in report
    assert "How to become a stronger match" in report


def test_flow_2_natural_language_search(agent, cohere_api):
    cohere_api.needs(must=["React"], years=3)
    agent.ask("Find me candidates with React and 3+ years experience")
    assert len(agent.state["shortlist"]) == 10
    for c in agent.state["shortlist"]:
        if c["decision"] == "HIRE":
            assert c["years"] >= 3 and c["must_have"]["React"]["level"] != "missing"


def test_flow_3_compare_top_three(agent, cohere_api):
    cohere_api.needs(**BACKEND)
    agent.ask("backend job")
    ids = [c["id"] for c in agent.state["shortlist"][:3]]
    cohere_api.call("compare_candidates", candidate_ids=ids)
    cohere_api.say("| table |")
    assert agent.ask("Compare the top 3 matches side by side") == "| table |"
    result = tool_results(agent, "compare_candidates")[0]
    assert all(c["name"] in result for c in agent.state["shortlist"][:3])


def test_flow_4_why_john_over_jane(agent, cohere_api):
    cohere_api.needs(**BACKEND)
    agent.ask("backend job")
    cohere_api.call("compare_candidates", candidate_ids=["John", "Jane"])
    cohere_api.say("John shows Kafka.")
    agent.ask("Why did John rank higher than Jane?")
    result = tool_results(agent, "compare_candidates")[0]
    assert '"higher": "John Doe", "lower": "Jane Smith"' in result
    assert "Kafka: John Doe demonstrated, Jane Smith missing" in result


def test_flow_5_refine_and_explain(agent, cohere_api):
    cohere_api.needs(**BACKEND)
    agent.ask("backend job")
    before = agent.state["shortlist"]
    cohere_api.call("refine_requirements", add_must_have=["Kafka"], min_years_experience=6)
    steps = list(agent.send("Kafka is now mandatory, and I need 6+ years"))

    assert "extract_requirements" in nodes(steps) and "parse_jd" not in nodes(steps)
    req = agent.state["requirements"]
    assert "Kafka" in req["must_have_skills"] and "Kafka" not in req["nice_to_have_skills"]
    assert req["min_years_experience"] == 6
    assert agent.state["previous_shortlist"] == before
    assert "What changed" in agent.reply()
    jane = next(c for c in agent.state["shortlist"] if c["id"] == "jane_smith")
    assert jane["decision"] == "NO HIRE" and "Kafka" in jane["decision_reason"]
    # The conversation continues normally after a re-rank.
    cohere_api.say("Sure.")
    assert agent.ask("thanks") == "Sure."


def test_flow_6_interview_questions(agent, cohere_api):
    cohere_api.needs(**BACKEND)
    agent.ask("backend job")
    cohere_api.call("generate_interview_questions", candidate_id="jane_smith")
    cohere_api.say("Here are the questions.")
    agent.ask("Interview questions for Jane")
    assert "Tell me about Kafka." in tool_results(agent, "generate_interview_questions")[0]


def test_flow_7_file_and_rag_tools_without_a_search(agent, cohere_api):
    cohere_api.needs(search=False)
    cohere_api.call("list_files", directory="resumes", extension="pdf")
    cohere_api.call("search_resumes", query="kafka event pipelines")
    cohere_api.say("Found some.")
    steps = list(agent.send("Which PDFs do we have, and who knows Kafka?"))
    assert "search_resumes" not in nodes(steps)  # the pipeline did not run, only the tool
    assert "resume_john_doe.pdf" in tool_results(agent, "list_files")[0]
    assert "candidate_id" in tool_results(agent, "search_resumes")[0]


def test_flow_8_new_search_then_exit(agent, cohere_api):
    cohere_api.needs(**BACKEND)
    agent.ask("backend job")
    cohere_api.call("start_new_search", request="React developers")
    cohere_api.needs(must=["React"], title="React Developer")
    agent.ask("Now find React developers")
    assert agent.state["requirements"]["title"] == "React Developer"
    assert "What changed" not in agent.reply()
    list(agent.send("done"))
    assert agent.graph.get_state(agent._config).next == ()
    cohere_api.needs(must=["Python"], title="Again")
    agent.ask("Find Python people")
    assert agent.state["requirements"]["title"] == "Again"

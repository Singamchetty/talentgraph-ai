"""Run eight conversation flows against the live Cohere API and save a transcript.

    python scripts/run_scenarios.py

Uses COHERE_API_KEY or asks for your key. About 50 API calls; on a trial key it
pauses whenever the per-minute limit is reached. Writes docs/scenario_transcript.md.
"""

import os
import sys
from getpass import getpass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from llm import CohereLLM, LLMError  # noqa: E402
from matching_agent import MatchingAgent  # noqa: E402

JOB = "Find candidates for jobs/senior_python_backend.txt"
# (title, [(message, text expected somewhere in the reasoning steps)])
SCENARIOS = [
    ("Job description to ranked report", [(JOB, "Round 3")]),
    ("Natural language search", [("Find me candidates with React and 3+ years experience", "Round 3")]),
    ("Side-by-side comparison", [(JOB, "Round 3"),
                                 ("Compare the top 3 matches side by side", "compare_candidates")]),
    ("Explain a ranking", [(JOB, "Round 3"),
                           ("Why did John rank higher than Jane?", "compare_candidates")]),
    ("Refine and re-rank", [(JOB, "Round 3"),
                            ("Kafka is now a must-have and I need 6+ years", "refine_requirements"),
                            ("Actually, drop Kafka again", "refine_requirements")]),
    ("Interview questions and borderline advice", [
        (JOB, "Round 3"),
        ("Generate interview questions for Jane Smith", "generate_interview_questions"),
        ("What should the best borderline candidate improve?", "get_match_report")]),
    ("File tools", [("List the PDF resumes", "list_files"),
                    ("Read John Doe's resume and save a short summary", "write_file")]),
    ("New search in the same chat", [(JOB, "Round 3"),
                                     ("Now find DevOps engineers who know Terraform", "start_new_search")]),
]


def main() -> None:
    key = os.environ.get("COHERE_API_KEY") or getpass("Your Cohere API key (hidden): ").strip()
    llm = CohereLLM(key)
    try:
        llm.check_key()
    except LLMError as exc:
        sys.exit(str(exc))

    lines, passed = ["# Scenario transcript (live Cohere run)", ""], 0
    for number, (title, turns) in enumerate(SCENARIOS, start=1):
        agent, ok = MatchingAgent(llm), True
        lines += [f"## {number}. {title}", ""]
        for message, expected in turns:
            steps = list(agent.send(message))
            found = any(expected in s["text"] for s in steps)
            ok = ok and found
            lines += [f"**User:** {message}", "", "Reasoning:", "",
                      *[f"- `{s['node']}` {s['text']}" for s in steps], "",
                      f"**Agent:** {agent.reply()}", ""]
            if not found:
                lines += [f"**Check failed:** expected `{expected}` in the reasoning.", ""]
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {number}. {title}")
    lines.insert(1, f"\n{passed} of {len(SCENARIOS)} passed.")
    out = ROOT / "docs" / "scenario_transcript.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"{passed}/{len(SCENARIOS)} passed, {llm.calls} API calls. Transcript: {out}")
    sys.exit(passed != len(SCENARIOS))


if __name__ == "__main__":
    main()

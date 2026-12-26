# Demo video plan (5-6 minutes)

Run `streamlit run app.py` and connect your key before recording, so the key is never on screen. Keep
"Agent reasoning" open: it is what the assignment asks you to show.

| Time | Do | Point out |
| --- | --- | --- |
| 0:00 | Show `docs/state_machine.png` | The matching pipeline, the tool loop, and the human feedback loop |
| 0:35 | Open **Resumes**, filter by a skill, upload one resume | 100 samples plus your own; the new one joins the next search |
| 0:55 | In **Chat**: `Find candidates for jobs/senior_python_backend.txt` | Each node runs in turn; 100 resumes become 10, then hire or no hire |
| 1:45 | Download and open the report | Evidence quotes, strengths, gaps, and advice for borderline candidates |
| 2:30 | `Compare the top 3 matches side by side` | The agent chooses `compare_candidates` |
| 3:00 | `Why did John rank higher than Jane?` | The answer uses points and evidence, not opinion |
| 3:25 | Open the reasoning for that answer | `verify_answer` checked each claim against the resumes |
| 3:40 | `Kafka is now a must-have and I need 6+ years` | The graph goes back to `extract_requirements`; "What changed" explains each move |
| 4:30 | `Generate interview questions for Jane Smith` | Questions target the gaps found |
| 5:00 | `Now find React developers with 3+ years` | A new search in the same chat |
| 5:20 | Show `docs/evaluation.md` | Search methods compared, and faithfulness on all questions |
| 5:40 | Show `AgentState` and `_build` in `matching_agent.py` | State design and graph structure |

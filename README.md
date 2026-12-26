# TalentGraph AI

An AI recruiting agent built with LangGraph and Cohere. Describe a role in plain language and it
searches 100 resumes, screens them in three rounds, explains every ranking, and re-ranks when you
change your mind.

## Setup

Needs Python 3.12 or newer and a Cohere API key ([free trial key](https://dashboard.cohere.com/api-keys)).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py      # web chat
python cli.py             # or: terminal chat
```

**Bring your own key.** The web app asks each user for their own Cohere key. It is checked with
Cohere, kept in memory for that session only, and never saved. **Forget key** removes it. The
terminal version reads `COHERE_API_KEY`, or asks for the key with hidden input.

## Try it

| Say | What happens |
| --- | --- |
| `Find candidates for jobs/senior_python_backend.txt` | Loads the job description and runs all three rounds |
| `Find me candidates with React and 3+ years experience` | Searches from plain language |
| `Compare the top 3 matches side by side` | Calls `compare_candidates` |
| `Why did John rank higher than Jane?` | Explains the gap in points and evidence |
| `Kafka is now a must-have and I need 6+ years` | Re-ranks and lists what changed |
| `Generate interview questions for Jane Smith` | Calls `generate_interview_questions` |
| `done` | Ends the conversation |

The web app has three views:

- **Chat**: talk to the agent and watch its reasoning.
- **Shortlist**: scores, a report per candidate, and controls to change the requirements.
- **Resumes**: browse, filter and read the library, and upload your own PDF, DOCX, TXT or MD files.
  Uploads are saved in `uploads/`, which git ignores. Everyone using the same running app shares them.

## State machine

Drawn from the compiled LangGraph graph.

![State machine](docs/state_machine.png)

- `verify_answer` checks each answer against the resumes and can send it back for one rewrite.
- `human_feedback` pauses the graph with LangGraph's `interrupt()` until the user replies.
- `agent` and `tools` form the tool-calling loop, limited to 6 rounds per message.
- Changing a requirement goes back to `extract_requirements`; a new job goes back to `parse_jd`.

The state (`AgentState` in `matching_agent.py`) holds the conversation history, the job
requirements, the shortlist with its evidence, the previous shortlist, and a trace of each step.

## Three screening rounds

1. **Initial screen.** RAG search (Cohere embeddings plus keywords) narrows the library to at most
   40 resumes. Code scores them and keeps the top 10.
2. **Deep analysis.** Cohere reads those 10 and quotes evidence for each skill. A quote counts only
   if it really appears in the resume.
3. **Recommendation.** Code re-ranks and recommends HIRE or NO HIRE. Borderline candidates also get
   improvement suggestions.

### Scoring

The model finds evidence; `scoring.py` calculates the score, so results can be explained.

| Part | Weight | Measured by |
| --- | --- | --- |
| Must-have skills | 55 | Demonstrated in work 1.0, listed only 0.7, related skill 0.4, missing 0 |
| Experience | 20 | Years worked against the minimum; overlapping jobs count once |
| Nice-to-have skills | 15 | Same levels as must-haves |
| Education | 10 | Degree level against the requirement |

Weights are re-scaled to 100 when a job leaves a part out. HIRE needs a score of 75 or more, every
must-have, and the minimum years. NO HIRE is borderline when the score is 50 or more
and at most one must-have is missing.

## Grounding checks

Every model-written claim that can be checked by code is checked while the app runs, at no API cost
(`grounding.py`):

- **Skill evidence** counts only if the quote appears in the resume.
- **Strengths and gaps** that contradict the resume are dropped.
- **Chat answers** are split into claims about one candidate. Skills, scores, points and years must match
  the data. An unsupported answer is rewritten once; anything still unsupported is flagged to the user.

Questions, advice and sentences about several people are not checked at runtime. The evaluation below
covers those with a model judge.

## Evaluation

```bash
python eval/run_eval.py             # all 38 questions, needs a key, 5-10 minutes on a trial key
python eval/run_eval.py --offline   # keyword search baseline only, saves nothing
```

| Part | Questions | Compares or measures |
| --- | --- | --- |
| Search | 20 (10 exact, 10 paraphrased) | Keyword, semantic and hybrid search |
| Jobs | 8 | Requirement extraction, and ranking before and after the deep analysis round |
| Chat | 10 | Share of claims supported by the evidence, expected facts and tool choice |

The full run writes `docs/evaluation.md` and `eval/results.json`. A question that fails is reported as an
error and the report is marked INCOMPLETE, so nothing is skipped quietly.

## Tools

| From | Tools |
| --- | --- |
| Milestone 1, file system | `read_file`, `list_files`, `write_file`, `search_in_file` |
| Milestone 2, RAG | `search_resumes` |
| Milestone 3 | `extract_requirements`, `compare_candidates`, `generate_interview_questions`, `get_match_report`, `refine_requirements`, `start_new_search` |

## Files

| File | Purpose |
| --- | --- |
| `matching_agent.py` | State, graph, nodes, tools and reports |
| `grounding.py` | Claim checks for model-written text |
| `scoring.py` | Resume parsing, scoring, hire rules, ranking changes |
| `rag.py` | Resume index and hybrid search |
| `llm.py` | Cohere client with rate-limit retries |
| `fs_tools.py` | Milestone 1 file tools |
| `library.py` | Lists, adds and removes resumes |
| `app.py`, `cli.py` | Streamlit and terminal chat |
| `scripts/run_scenarios.py` | Runs 8 conversation flows on the live API |
| `eval/` | Labelled questions and evaluation script |
| `docs/demo_script.md` | Plan for the demo video |

## Tests

```bash
pip install -r requirements-dev.txt
pytest                              # offline: real Cohere SDK, fake server
python scripts/run_scenarios.py     # 8 conversation flows on the live API, needs a key
```

## Safety and limits

- The contact block, full name, emails and phone numbers are removed before resumes are embedded or analysed. If you
  ask the assistant to read a resume file, its full text is sent to Cohere.
- Paired tests give every resume a different name and check that who is retrieved, the order, the scores
  and the text sent to Cohere stay identical. Schools, dates and other hints in a resume are not hidden.
- Prompts tell the model to ignore protected attributes and any instructions inside resumes.
- The agent can write only to `reports/` and `summaries/`.
- All resumes are fictional. Recommendations are advice; a person makes the hiring decision.
- Trial keys allow about 20 chat calls a minute. A search uses about 3, and unchanged analyses are reused.
- Skill matching relies on names and a small synonym list in `scoring.py`, so unusual wording can be
  missed in round 1. Conversations are kept in memory and end with the session.

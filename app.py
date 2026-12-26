"""TalentGraph AI web app.

    streamlit run app.py

Each user brings their own Cohere key. It stays in the browser session's server
memory: it is never written to disk, logged, or shared with other sessions.
"""

import streamlit as st

import library
from fs_tools import read_file
from llm import CHAT_MODEL, CohereLLM, LLMError
from matching_agent import MatchingAgent, candidate_report, describe
from scoring import find_skill

KEY_URL = "https://dashboard.cohere.com/api-keys"
CHAT, SHORTLIST, RESUMES = "Chat", "Shortlist", "Resumes"
DEGREES = {"any": "Not found", "bachelor": "Bachelor", "master": "Master", "phd": "PhD"}
STARTERS = {
    "Screen for a sample job": "Find candidates for jobs/senior_python_backend.txt",
    "React, 3+ years": "Find me candidates with React and 3+ years experience",
    "DevOps with Terraform": "Find DevOps engineers who know Terraform and Kubernetes",
}
FOLLOW_UPS = {
    "Compare the top 3": "Compare the top 3 matches side by side",
    "Why is #1 ahead of #2?": "Why did the first candidate rank higher than the second?",
    "Interview questions for #1": "Generate interview questions for the top candidate",
}

st.set_page_config(page_title="TalentGraph AI", page_icon=":material/hub:", layout="wide")


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Reading resumes")
def resumes(version: tuple) -> dict[str, dict]:
    return library.load_resumes()  # version is the cache key


def connected() -> bool:
    return "agent" in st.session_state


def send_to_chat(prompt: str) -> None:
    """Button callback: open the chat and send this message."""
    st.session_state.pending = prompt
    st.session_state.view = CHAT


def library_changed() -> None:
    if connected():
        st.session_state.agent.index.refresh()


def show_steps(steps: list[dict]) -> None:
    for step in steps:
        st.markdown(f"**{step['node']}**: {step['text']}")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def connect(key: str) -> None:
    llm = CohereLLM(key)
    llm.check_key()
    st.session_state.agent = MatchingAgent(llm)
    st.session_state.chat = []


def new_chat() -> None:
    st.session_state.agent = MatchingAgent(st.session_state.agent.llm)
    st.session_state.chat = []
    st.session_state.view = CHAT


def key_panel() -> None:
    st.subheader("Your Cohere API key")
    if connected():
        st.success("Connected")
        st.caption(f"Model: {CHAT_MODEL}. API calls this session: {st.session_state.agent.llm.calls}")
        left, right = st.columns(2)
        left.button("New chat", width="stretch", on_click=new_chat)
        right.button("Forget key", width="stretch", on_click=st.session_state.clear)
        return
    with st.form("key", clear_on_submit=True):
        key = st.text_input("API key", type="password", placeholder="Paste your key")
        submitted = st.form_submit_button("Connect", type="primary", width="stretch")
    st.caption(f"[Get a free trial key]({KEY_URL}). It is kept for this session only and never saved.")
    if submitted:
        if not key.strip():
            st.error("Paste a key first.")
            return
        try:
            with st.spinner("Checking the key"):
                connect(key.strip())
        except LLMError as exc:
            st.error(str(exc))
        else:
            st.rerun()


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #
def handle(text: str) -> None:
    agent = st.session_state.agent
    st.session_state.chat.append({"role": "user", "text": text})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        steps = []
        try:
            with st.status("Working", expanded=True) as status:
                for step in agent.send(text):
                    steps.append(step)
                    show_steps([step])
                status.update(label=f"Agent reasoning ({len(steps)} steps)", state="complete")
            answer = agent.reply() or "Conversation finished. Send a message to start a new search."
        except Exception as exc:  # keep the session alive; show no internals
            print(f"Agent error: {type(exc).__name__}")
            answer = "Something went wrong while handling that. Please try again."
    st.session_state.chat.append({"role": "assistant", "text": answer, "steps": steps})
    st.rerun()  # redraw with the new shortlist


def chat_view(state: dict) -> None:
    if not connected():
        st.info("Connect your own Cohere API key in the sidebar to start chatting. "
                "You can browse and add resumes without one.")
        return
    if not st.session_state.chat:
        st.markdown("Describe a role, paste a job description, or pick an example.")
    for turn in st.session_state.chat:
        with st.chat_message(turn["role"]):
            if turn.get("steps"):
                with st.expander(f"Agent reasoning ({len(turn['steps'])} steps)"):
                    show_steps(turn["steps"])
            st.markdown(turn["text"])

    typed = st.chat_input("Paste a job description, ask a question, or change a requirement")
    text = st.session_state.pop("pending", None) or typed
    if text:
        handle(text)
    prompts = FOLLOW_UPS if state.get("shortlist") else STARTERS
    for column, (label, prompt) in zip(st.columns(len(prompts)), prompts.items()):
        column.button(label, width="stretch", on_click=send_to_chat, args=(prompt,))


# --------------------------------------------------------------------------- #
# Shortlist
# --------------------------------------------------------------------------- #
def requirement_changes(req: dict, must: list[str], nice: list[str], years: float) -> str:
    """Describe edits made in the form as a message for the agent; empty if nothing changed."""
    parts = []
    added_must = [s for s in must if s not in req["must_have_skills"]]
    added_nice = [s for s in nice if s not in req["nice_to_have_skills"] and s not in must]
    removed = [s for s in req["must_have_skills"] + req["nice_to_have_skills"] if s not in must + nice]
    if added_must:
        parts.append(f"make {', '.join(added_must)} must-have")
    if added_nice:
        parts.append(f"make {', '.join(added_nice)} nice-to-have")
    if removed:
        parts.append(f"remove {', '.join(removed)}")
    if years != req["min_years_experience"]:
        parts.append(f"set the minimum experience to {years:g} years")
    return "Change the requirements: " + "; ".join(parts) if parts else ""


def apply_requirement_form(req: dict) -> None:
    form = st.session_state
    message = requirement_changes(req, form.req_must, form.req_nice, form.req_years)
    if message:
        send_to_chat(message)
    else:
        form.notice = "Nothing changed, so the ranking stays the same."


def shortlist_view(state: dict) -> None:
    ranked = [c for c in state.get("shortlist") or [] if "rank" in c]
    if not state.get("requirements"):
        st.info("No search yet. Describe a role in Chat and the ranked candidates appear here.")
        return
    req = state["requirements"]
    st.subheader(req["title"])
    st.caption(describe(req))
    for column, (name, count) in zip(st.columns(len(state["funnel"])), state["funnel"].items()):
        column.metric(name, count, border=True)

    with st.expander("Change the requirements"):
        with st.form("requirements"):
            for label, key, skills in (("Must-have skills", "req_must", req["must_have_skills"]),
                                       ("Nice-to-have skills", "req_nice", req["nice_to_have_skills"])):
                st.multiselect(label, sorted({*req["must_have_skills"], *req["nice_to_have_skills"]}),
                               default=skills, key=key, accept_new_options=True,
                               placeholder="Pick a skill, or type a new one")
            st.slider("Minimum years of experience", 0.0, 20.0,
                      min(20.0, float(req["min_years_experience"])), 0.5, key="req_years", format="%g")
            st.form_submit_button("Re-rank", type="primary", on_click=apply_requirement_form, args=(req,))
        if notice := st.session_state.pop("notice", None):
            st.info(notice)

    if not ranked:
        st.warning("No candidate matched. Try relaxing the requirements.")
        return
    st.dataframe(
        [{"#": c["rank"], "Candidate": c["name"], "Score": c["score"], "Years": c["years"],
          "Recommendation": c["decision"].capitalize() + (" (borderline)" if c["borderline"] else ""),
          "Missing must-haves": ", ".join(c["missing_must_haves"]) or "None"} for c in ranked],
        hide_index=True, width="stretch",
        column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})

    names = {c["id"]: f"{c['rank']}. {c['name']}" for c in ranked}
    by_id = {c["id"]: c for c in ranked}
    left, right = st.columns([3, 2], gap="large")
    with left:
        chosen = by_id[st.selectbox("Open a candidate", list(names), format_func=names.get)]
        with st.container(border=True):
            st.markdown(candidate_report(chosen))
    with right:
        st.button(f"Interview questions for {chosen['name']}", width="stretch", on_click=send_to_chat,
                  args=(f"Generate interview questions for {chosen['name']} (id: {chosen['id']})",))
        picked = st.multiselect("Compare candidates", list(names), default=list(names)[:2],
                                format_func=names.get, max_selections=4)
        st.button("Compare", width="stretch", disabled=len(picked) < 2, on_click=send_to_chat,
                  args=("Compare these candidates side by side: "
                        + ", ".join(f"{by_id[p]['name']} (id: {p})" for p in picked),))
        st.download_button("Download full report", state["report"], "match_report.md", width="stretch")


# --------------------------------------------------------------------------- #
# Resumes
# --------------------------------------------------------------------------- #
def upload_panel() -> None:
    version = st.session_state.setdefault("uploader", 0)
    with st.form("upload", border=True):
        files = st.file_uploader("Add resumes", type=["pdf", "docx", "txt", "md"],
                                 accept_multiple_files=True, key=f"files_{version}")
        submitted = st.form_submit_button("Add to library", type="primary")
    st.caption("Everyone using this running app can see added resumes. Their text is sent to Cohere "
               "when you search, without the contact details at the top.")
    if submitted and not files:
        st.warning("Choose at least one file first.")
    elif submitted:
        added, problems = 0, []
        for f in files:
            try:
                library.add_resume(f.name, f.getvalue())
                added += 1
            except ValueError as exc:
                problems.append(str(exc))
        if added:
            library_changed()
        st.session_state.upload_result = (added, problems)
        st.session_state.uploader = version + 1  # a new key empties the file picker
        st.rerun()
    if result := st.session_state.pop("upload_result", None):
        added, problems = result
        if added:
            st.success(f"Added {added} resume{'s' if added > 1 else ''}. Run a search again to include "
                       f"{'them' if added > 1 else 'it'}.")
        for problem in problems:
            st.error(problem)


def resumes_view() -> None:
    upload_panel()
    people = resumes(library.fingerprint())
    uploads = sum(library.is_upload(r) for r in people.values())
    a, b, c = st.columns([2, 1, 1])
    query = a.text_input("Filter by name, job title or skill", placeholder="e.g. Kafka").strip()
    years = b.slider("Minimum years", 0, 15, 0)
    source = c.selectbox("Source", ["All", "Samples", "Added"])
    shown = {
        cid: r for cid, r in people.items()
        if r["years"] >= years
        and (source == "All" or library.is_upload(r) == (source == "Added"))
        and (not query or query.lower() in f"{r['name']} {r['title']}".lower()
             or find_skill(r, query)["level"] != "missing")}
    st.caption(f"Showing {len(shown)} of {len(people)} resumes ({uploads} added by you or others)")
    if not shown:
        st.info("No resume matches these filters.")
        return
    st.dataframe(
        [{"Name": r["name"], "Latest role": r["title"] or "Not found", "Years": r["years"],
          "Education": DEGREES[r["education"]],
          "Skills": " ".join(r["sections"].get("skills", "").split()), "File": r["file"]}
         for r in shown.values()],
        hide_index=True, width="stretch", height=320)

    cid = st.selectbox("Open a resume", list(shown), format_func=lambda i: shown[i]["name"])
    resume = shown[cid]
    with st.container(border=True):
        st.text(read_file(resume["file"]).get("content") or "This resume could not be read.")
    if library.is_upload(resume) and st.button(f"Remove {resume['name']} from the library"):
        library.remove_upload(resume)
        library_changed()
        st.rerun()


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
with st.sidebar:
    key_panel()

st.title(":material/hub: TalentGraph AI")
st.caption("Find the right people for a role, and see why they rank where they do.")
st.session_state.setdefault("view", CHAT)
view = st.segmented_control("View", [CHAT, SHORTLIST, RESUMES], key="view", required=True,
                            label_visibility="collapsed")
state = st.session_state.agent.state if connected() else {}
if view == RESUMES:
    resumes_view()
elif view == SHORTLIST:
    shortlist_view(state)
else:
    chat_view(state)

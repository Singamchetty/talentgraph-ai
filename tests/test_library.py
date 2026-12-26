"""Adding, listing and removing resumes."""

import pytest

import library

NEW = b"Zed Quill\nzed@example.com\nEXPERIENCE\nEngineer, Acme (2015 - Present)\n- Built Haskell compilers.\n"


def test_added_resume_is_listed_searched_and_removed(agent, cohere_api):
    cohere_api.needs(must=["Haskell"])
    agent.ask("haskell")
    assert agent.state["shortlist"] == []

    path = library.add_resume("Zed Quill CV.txt", NEW)
    agent.index.refresh()
    assert path == "uploads/Zed_Quill_CV.txt" and len(library.load_resumes()) == 101
    cohere_api.call("start_new_search", request="haskell")
    cohere_api.needs(must=["Haskell"])
    agent.ask("search again")
    assert [c["name"] for c in agent.state["shortlist"]] == ["Zed Quill"]

    # Removing someone who is still on the shortlist must not break the chat.
    library.remove_upload(library.load_resumes()["zed_quill_cv"])
    agent.index.refresh()
    cohere_api.call("get_match_report", candidate_id="Zed Quill")
    cohere_api.say("Not in the library any more.")
    assert agent.ask("Tell me about Zed") == "Not in the library any more."
    assert len(library.load_resumes()) == 100


@pytest.mark.parametrize("name, data, reason", [
    ("run.exe", b"x", "PDF, DOCX"),
    ("bad.pdf", b"not a pdf", "no readable text"),
    ("empty.txt", b"  ", "no readable text"),
    ("resume_john_doe.txt", NEW, "already in the library"),
    ("big.txt", b"x" * 5_000_001, "5 MB"),
    ("???.txt", NEW, "rename"),
])
def test_bad_uploads_are_refused_and_leave_nothing(workspace, name, data, reason):
    with pytest.raises(ValueError, match=reason):
        library.add_resume(name, data)
    assert not list(workspace.glob("uploads/*"))


@pytest.mark.parametrize("name", ["../../evil.txt", "/etc/evil.txt", "..\\evil.txt"])
def test_upload_names_cannot_escape_the_folder(workspace, name):
    assert library.add_resume(name, NEW) == "uploads/evil.txt"


def test_samples_cannot_be_removed(workspace):
    library.remove_upload(library.load_resumes()["john_doe"])
    assert "john_doe" in library.load_resumes()

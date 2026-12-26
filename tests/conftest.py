"""Tests use the real Cohere SDK against a fake HTTP server, so no key or network is needed."""

import json
import re
import shutil
import sys
import zlib
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm import CohereLLM  # noqa: E402
from matching_agent import MatchingAgent  # noqa: E402
from rag import ResumeIndex  # noqa: E402

DIM = 512


def vector(text: str) -> list[float]:
    out = [0.0] * DIM
    for word in re.findall(r"[a-z+#.]{2,}", text.lower()):
        out[zlib.crc32(word.encode()) % DIM] += 1.0
    return out


class FakeCohere:
    """Replays scripted model turns and checks that every request is well formed."""

    def __init__(self):
        self.turns, self.requirements, self.analyses = [], [], []
        self.requests, self.fail = [], {}  # fail: {"chat" | "analysis" | "embed": [status, ...]}

    # scripting helpers
    def call(self, name, **args):
        self.turns.append({"tool_calls": [(name, args)]})

    def say(self, text):
        self.turns.append({"text": text})

    def needs(self, must=(), nice=(), years=0, education="any", search=True, title="Test role"):
        self.requirements.append({
            "is_candidate_search": search, "title": title, "must_have_skills": list(must),
            "nice_to_have_skills": list(nice), "min_years_experience": years,
            "education_level": education})

    # server
    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content)
        if request.url.path.endswith("/embed"):
            self.requests.append(("embed", body))
            if self.fail.get("embed"):
                return httpx.Response(self.fail["embed"].pop(0), json={"message": "no"})
            assert len(body["texts"]) <= 96
            return httpx.Response(200, json={
                "id": "e", "response_type": "embeddings_by_type",
                "embeddings": {"float": [vector(t) for t in body["texts"]]}, "texts": body["texts"]})

        schema = body.get("response_format", {}).get("json_schema", {}).get("properties", {})
        kind = ("requirements" if "is_candidate_search" in schema else "analysis" if "candidates" in schema
                else "questions" if "questions" in schema else "judge" if "claims" in schema else "chat")
        self.requests.append((kind, body))
        if self.fail.get(kind):
            return httpx.Response(self.fail[kind].pop(0), json={"message": "no"})
        if kind == "requirements":
            return self._message(text=json.dumps(self.requirements.pop(0)))
        if kind == "analysis":
            data = self.analyses.pop(0) if self.analyses else {"candidates": []}
            return self._message(text=json.dumps(data))
        if kind == "judge":
            return self._message(text=json.dumps({"claims": [
                {"claim": "a", "supported": True}, {"claim": "b", "supported": False}]}))
        if kind == "questions":
            return self._message(text=json.dumps({"questions": [
                {"question": "Tell me about Kafka.", "purpose": "Gap", "good_answer": "Partitions"}]}))
        self._check_pairing(body["messages"])
        return self._message(**self.turns.pop(0))

    @staticmethod
    def _check_pairing(messages):
        """Cohere rejects tool calls without a matching result right after them."""
        waiting = set()
        for m in messages:
            if m["role"] == "tool":
                waiting.remove(m["tool_call_id"])
                continue
            assert not waiting, "tool call left unanswered"
            waiting = {c["id"] for c in m.get("tool_calls", [])}
            assert m.get("content") or m.get("tool_calls")
        assert not waiting

    def _message(self, text="", tool_calls=()):
        message = {"role": "assistant"}
        if text:
            message["content"] = [{"type": "text", "text": text}]
        if tool_calls:
            message["tool_plan"] = "I will use a tool."
            message["tool_calls"] = [
                {"id": f"{name}_{len(self.requests)}_{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(tool_calls)]
        return httpx.Response(200, json={
            "id": "m", "finish_reason": "TOOL_CALL" if tool_calls else "COMPLETE", "message": message})


@pytest.fixture
def cohere_api():
    return FakeCohere()


@pytest.fixture
def llm(cohere_api):
    client = httpx.Client(transport=httpx.MockTransport(cohere_api.handle))
    return CohereLLM("test-key", httpx_client=client, sleep=lambda s: None)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A temp folder holding a copy of the sample data, so tests never write to the repo."""
    for name in ("resumes", "jobs"):
        shutil.copytree(ROOT / name, tmp_path / name)
    monkeypatch.delenv("FS_TOOLS_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def agent(llm, workspace):
    """An agent on the real 100-resume library."""
    return MatchingAgent(llm, ResumeIndex(llm))

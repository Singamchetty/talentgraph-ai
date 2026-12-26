"""Claim-level grounding: check what the model writes against the resumes.

Each sentence, bullet and table cell is split into small claims about one
candidate. Two kinds can be checked with certainty and without another API call:

- skills: "Jane has Kafka experience" or "Jane lacks Docker"
- figures: scores, points, percentages and years

Questions, advice and sentences about several people at once are left unchecked,
so a pass means "nothing contradicts the data", not "every word is proven".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from scoring import ALIASES, _pattern, find_skill, scoring_text

_NEGATIVE = re.compile(r"\b(no|not|lacks?|lacking|without|missing|absent|none|never|cannot|neither|nor)\b"
                       r"|n't\b|[✗✘❌]", re.I)
_SKIP = re.compile(r"\b(should|could|would|might|may|if|ask|probe|recommend|suggest|consider|requires?|"
                   r"required|requirement|the role|the job|limited|little|improve|learn|gain)\b", re.I)
_SPLIT = re.compile(r";|\s[—–]\s|,?\s+(?:but|while|whereas|although|though|however|yet|which)\b"
                    r"|,?\s+(?=(?:and\s+|with\s+)?(?:lacks?|without|has no|with no|no evidence|does not|doesn't)\b)",
                    re.I)
_FIGURE = re.compile(r"(\d+(?:\.\d+)?)\+?\s*(?:/\s*100\b|points?\b|pts\b|years?\b|yrs\b|%)"
                     r"|\bscor(?:e|es|ed|ing)\b[^.\n\d]{0,25}(\d+(?:\.\d+)?)", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_FIGURE_LABEL = re.compile(r"score|years|points|must-have skills|nice-to-have skills|^experience$|^education$", re.I)
_MISSING_LABEL = re.compile(r"missing|gap|lack", re.I)


@dataclass
class Grounding:
    checked: int = 0
    unsupported: list[str] = field(default_factory=list)


def numbers_in(text: str) -> set[float]:
    return {float(n) for n in _NUMBER.findall(text)}


def _known(value: float, allowed: set[float]) -> bool:
    """Exact match, or the same number rounded to a whole one."""
    return any(abs(value - a) < 0.051 or (value.is_integer() and value in (round(a), int(a)))
               for a in allowed)


class Grounder:
    """Checks text against the parsed resumes, the shortlist and this turn's tool results."""

    def __init__(self, resumes: dict[str, dict], shortlist: list[dict] = (), requirements: dict | None = None,
                 evidence: str = "", extra_numbers: set[float] = frozenset()):
        self.resumes = resumes
        self.results = {c["id"]: c for c in shortlist}
        self.requirements = requirements or {}
        self.evidence_numbers = numbers_in(evidence)
        self.extra_numbers = set(extra_numbers) | numbers_in(json.dumps(self.requirements))
        self.wanted = [*self.requirements.get("must_have_skills", []),
                       *self.requirements.get("nice_to_have_skills", [])]
        vocabulary = {s.strip() for r in resumes.values()
                      for s in re.split(r"[,\n]", r["sections"].get("skills", "")) if 1 < len(s.strip()) < 30}
        vocabulary |= {a for a in ALIASES if len(a) > 3}
        lowered = {w.lower() for w in self.wanted}
        # Longest first, so "Spring Boot" is read before "Spring".
        self.vocabulary = self.wanted + sorted((v for v in vocabulary if v.lower() not in lowered),
                                               key=lambda v: (-len(v), v))
        self._first_names: dict[str, list[str]] = {}
        for cid in self.results:
            if cid in resumes:
                self._first_names.setdefault(resumes[cid]["name"].split()[0], []).append(cid)

    # ---------------------------------------------------------------- lookups
    def _people(self, text: str) -> list[str]:
        found = [cid for cid, r in self.resumes.items()
                 if re.search(rf"\b{re.escape(r['name'])}\b", text) or re.search(rf"\b{re.escape(cid)}\b", text)]
        for first, ids in self._first_names.items():
            if len(ids) == 1 and ids[0] not in found and re.search(rf"\b{re.escape(first)}\b", text):
                # "Emma Sato" is not the shortlisted "Emma Pereira".
                if not any(self.resumes[c]["name"].startswith(first + " ") for c in found):
                    found.append(ids[0])
        return found

    def _has(self, cid: str, skill: str) -> bool:
        if find_skill(self.resumes[cid], skill)["level"] != "missing":
            return True
        result = self.results.get(cid, {})
        level = ({**result.get("nice_to_have", {}), **result.get("must_have", {})}.get(skill) or {}).get("level")
        return level not in (None, "missing")

    def _numbers_for(self, cid: str) -> set[float]:
        resume = self.resumes[cid]
        known = numbers_in(scoring_text(resume)) | {float(resume["years"])} | self.extra_numbers
        return known | numbers_in(json.dumps(self.results.get(cid, {})))

    # ----------------------------------------------------------------- claims
    def _check_clause(self, clause: str, people: list[str], out: Grounding, source: str,
                      negative: bool | None = None) -> None:
        figures = [float(a or b) for a, b in _FIGURE.findall(clause)]
        if figures:
            allowed = self._numbers_for(people[0]) if len(people) == 1 else self.evidence_numbers | self.extra_numbers
            for value in figures:
                self._record(_known(value, allowed), out, source)
        if len(people) != 1 or _SKIP.search(clause):
            return
        if negative is None:
            negative = bool(_NEGATIVE.search(clause))
        rest = clause
        for skill in self.vocabulary:
            pattern = re.compile(_pattern(skill).pattern, 0 if len(skill) < 5 else re.IGNORECASE)
            if pattern.search(rest):
                rest = pattern.sub(" ", rest)
                self._record(self._has(people[0], skill) != negative, out, source)

    @staticmethod
    def _record(supported: bool, out: Grounding, source: str) -> None:
        out.checked += 1
        source = re.sub(r"[*_`#]", "", source).strip(" -•")
        if not supported and source not in out.unsupported:
            out.unsupported.append(source)

    def check(self, text: str, about: str | None = None) -> Grounding:
        """Check a whole answer. ``about`` is the candidate when the text never names them."""
        out, heading, header = Grounding(), [about] if about else [], None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("|"):
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                if header is None:
                    header = cells
                elif not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    self._check_row(header, cells, out)
                continue
            header = None
            if not stripped:
                continue
            bullet = re.match(r"(?:[-*•]|\d+[.)])\s", stripped)
            for sentence in re.split(r"(?<=[.!?])\s+", stripped):
                if sentence.endswith("?"):
                    continue
                subject = heading if bullet or about else []
                for clause in _SPLIT.split(sentence):
                    if not clause:
                        continue
                    subject = self._people(clause) or subject
                    self._check_clause(clause, subject, out, sentence)
            is_heading = stripped.startswith("#") or stripped.endswith((":", ":**")) or re.fullmatch(r"\*\*.+\*\*", stripped)
            if not about and (named := self._people(stripped)):
                if is_heading or bullet:
                    heading = named if len(named) == 1 else []
            elif not about and not bullet and not is_heading:
                heading = []
        return out

    def _check_row(self, header: list[str], cells: list[str], out: Grounding) -> None:
        """A table names candidates either across the top or down the side."""
        columns = [self._people(h) for h in header]
        row_person = next((p for c in cells if len(p := self._people(c)) == 1), [])
        for i, cell in enumerate(cells[:len(header)]):
            if len(columns[i]) == 1 and i > 0:
                person, label = columns[i], cells[0]
            elif row_person and not self._people(cell):
                person, label = row_person, header[i]
            else:
                continue
            source = f"{self.resumes[person[0]]['name']}, {label}: {cell}"
            label = re.sub(r"[*_`]", "", label).strip()
            skill = next((s for s in self.vocabulary if s.lower() == label.lower()), None)
            if skill and cell:
                negative = bool(_NEGATIVE.search(cell)) or cell in {"-", "–", "—"}
                self._record(self._has(person[0], skill) != negative, out, source)
            elif _MISSING_LABEL.search(label):
                if cell.lower() not in {"none", "-", "–", "—", ""}:
                    self._check_clause(cell, person, out, source, negative=True)
            elif _FIGURE_LABEL.search(label) and (numbers := numbers_in(cell)):
                allowed = self._numbers_for(person[0]) | ({100.0} if "/" in cell else set())
                self._record(all(_known(n, allowed) for n in numbers), out, source)
            else:
                self._check_clause(cell, person, out, source)

"""Transparent candidate scoring.

The model never picks a score. For each required skill there is an evidence
*level*, and this module turns levels into points, so every ranking can be
explained and reproduced.

Points (re-scaled to 100 over whichever parts the job actually specifies):

    must-have skills 55 | experience 20 | nice-to-have skills 15 | education 10

Skill levels: ``demonstrated`` in work history 1.0, ``listed`` only 0.7,
``related`` skill only 0.4, ``missing`` 0.
"""

from __future__ import annotations

import re
from datetime import date

WEIGHTS = {"must_have": 55, "experience": 20, "nice_to_have": 15, "education": 10}
LEVELS = {"demonstrated": 1.0, "listed": 0.7, "related": 0.4, "missing": 0.0}
HIRE_SCORE = 75
BORDERLINE_SCORE = 50
EDUCATION_LEVELS = {"any": 0, "bachelor": 1, "master": 2, "phd": 3}

EMPTY_REQUIREMENTS = {
    "title": "", "must_have_skills": [], "nice_to_have_skills": [],
    "min_years_experience": 0, "education_level": "any",
}

SECTIONS = {"summary", "experience", "education", "skills", "projects", "certifications"}

# Each skill maps to other spellings, plus tools that prove the skill (PostgreSQL proves SQL).
ALIASES = {
    "react": ["react.js", "reactjs", "next.js"],
    "javascript": ["js", "typescript"],
    "typescript": ["ts"],
    "node.js": ["node", "nodejs"],
    "vue": ["vue.js", "vuejs"],
    "vue.js": ["vue", "vuejs"],
    "postgresql": ["postgres"],
    "sql": ["postgresql", "postgres", "mysql", "sql server", "bigquery", "snowflake"],
    "sql databases": ["sql", "postgresql", "postgres", "mysql", "sql server"],
    "kubernetes": ["k8s"],
    "aws": ["amazon web services"],
    "gcp": ["google cloud"],
    "azure": ["microsoft azure"],
    "cloud": ["aws", "gcp", "google cloud", "azure"],
    "machine learning": ["ml", "scikit-learn", "pytorch", "tensorflow"],
    "ci/cd": ["jenkins", "github actions", "gitlab ci", "ci pipelines", "ci/cd"],
    "rest apis": ["rest", "rest api", "fastapi", "django", "flask", "express"],
    "rest api": ["rest", "rest apis", "fastapi", "django", "flask", "express"],
    "go": ["golang"],
    "spring boot": ["spring"],
    "mentoring": ["mentored", "coached"],
    "mentoring junior engineers": ["mentored", "coached"],
    "event streaming": ["kafka", "kinesis", "pulsar"],
}
CASE_SENSITIVE = {"go", "r", "c"}  # otherwise "go live" would count as Go

MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}
_RANGE = re.compile(
    r"(?:(?P<m1>[A-Za-z]{3})[a-z]*\.?\s+)?(?P<y1>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
    r"(?:(?P<now>present|current|now)|(?:(?P<m2>[A-Za-z]{3})[a-z]*\.?\s+)?(?P<y2>(?:19|20)\d{2}))",
    re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Reading a resume
# --------------------------------------------------------------------------- #
def split_sections(text: str) -> dict[str, str]:
    """Split a resume on its headings; text above the first one is ``header``."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        heading = line.strip().strip(":").lower()
        if heading in SECTIONS or heading in {"work experience", "technical skills",
                                              "professional experience"}:
            current = heading.split()[-1]
            sections.setdefault(current, [])
        elif line.strip():
            sections[current].append(line.strip())
    return {name: "\n".join(lines) for name, lines in sections.items() if lines}


def years_of_experience(text: str, today: date | None = None) -> float:
    """Total years covered by date ranges, counting overlapping jobs once."""
    today = today or date.today()
    spans = []
    for m in _RANGE.finditer(text):
        start = int(m["y1"]) * 12 + MONTHS.get((m["m1"] or "jan").lower(), 1)
        if m["now"]:
            end = today.year * 12 + today.month
        else:
            end = int(m["y2"]) * 12 + MONTHS.get((m["m2"] or "jan").lower(), 1)
        if end > start:
            spans.append((start, end))
    total, reach = 0, 0
    for start, end in sorted(spans):
        total += max(0, end - max(start, reach))
        reach = max(reach, end)
    return round(total / 12, 1)


def education_level(text: str) -> str:
    if re.search(r"\bph\.?\s?d\b|\bdoctorate\b", text, re.I):
        return "phd"
    if re.search(r"\bm\.?\s?s\b\.?|\bmba\b|\bm\.?tech\b|\bmaster", text, re.I):
        return "master"
    if re.search(r"\bb\.?\s?[sa]\b\.?|\bb\.?tech\b|\bbachelor", text, re.I):
        return "bachelor"
    return "any"


def parse_resume(candidate_id: str, file: str, text: str) -> dict:
    sections = split_sections(text)
    header = sections.get("header", "").splitlines()
    name = header[0] if header else candidate_id.replace("_", " ").title()
    sections = {k: _anonymise(v, name) for k, v in sections.items() if k != "header"}
    experience = sections.get("experience", "")
    return {
        "id": candidate_id,
        "name": name,
        "file": file,
        "title": next((line.split(",")[0] for line in experience.splitlines()
                       if _RANGE.search(line)), ""),
        "years": years_of_experience(experience),
        "education": education_level(sections.get("education", "")),
        # The header (name, email, phone, city) stays out of everything that is scored or embedded.
        "sections": sections,
    }


def _anonymise(text: str, name: str) -> str:
    """Remove the candidate's name and contact details where they appear in the body."""
    text = re.sub(rf"\b{re.escape(name)}\b", "The candidate", text, flags=re.IGNORECASE)
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email]", text)
    return re.sub(r"\+?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b", "[phone]", text)


def scoring_text(resume: dict) -> str:
    """Resume text without the contact header: what the model is allowed to see."""
    return "\n\n".join(f"{name.upper()}\n{body}" for name, body in resume["sections"].items())


# --------------------------------------------------------------------------- #
# Skill evidence
# --------------------------------------------------------------------------- #
def _pattern(term: str) -> re.Pattern:
    flags = 0 if term.lower() in CASE_SENSITIVE else re.IGNORECASE
    word = term.capitalize() if term.lower() in CASE_SENSITIVE else term
    return re.compile(rf"(?<![\w+#.]){re.escape(word)}(?![\w+#])", flags)


def skill_terms(skill: str) -> list[str]:
    """All spellings that satisfy a requirement; 'AWS or GCP' accepts either."""
    terms = []
    for option in re.split(r"\s+or\s+|\s/\s|\|", skill, flags=re.IGNORECASE):
        option = option.strip()
        if option:
            terms += [option, *ALIASES.get(option.lower(), [])]
    return terms


def find_skill(resume: dict, skill: str) -> dict:
    """Keyword evidence for one skill: ``{"level", "evidence"}``."""
    patterns = [_pattern(t) for t in skill_terms(skill)]
    ordered = [("demonstrated", ("experience", "projects")),
               ("listed", ("skills", "summary", "certifications", "education"))]
    for level, names in ordered:
        for name in names:
            for line in resume["sections"].get(name, "").splitlines():
                if any(p.search(line) for p in patterns):
                    evidence = line.lstrip("-•* ")
                    return {"level": level, "evidence": evidence}
    return {"level": "missing", "evidence": ""}


# --------------------------------------------------------------------------- #
# Score and decision
# --------------------------------------------------------------------------- #
def _skill_ratio(evidence: dict[str, dict]) -> float:
    return sum(LEVELS[e["level"]] for e in evidence.values()) / len(evidence)


def score_candidate(resume: dict, requirements: dict, evidence: dict | None = None) -> dict:
    """Score one resume.

    ``evidence`` maps skill -> {"level", "evidence"} and overrides keyword matching
    (round 2 passes the model's verified findings here).
    """
    evidence = evidence or {}
    must = {s: evidence.get(s) or find_skill(resume, s) for s in requirements["must_have_skills"]}
    nice = {s: evidence.get(s) or find_skill(resume, s) for s in requirements["nice_to_have_skills"]}
    min_years = requirements["min_years_experience"]
    wanted = EDUCATION_LEVELS[requirements["education_level"]]

    ratios = {}
    if must:
        ratios["must_have"] = _skill_ratio(must)
    if min_years:
        ratios["experience"] = min(1.0, resume["years"] / min_years)
    if nice:
        ratios["nice_to_have"] = _skill_ratio(nice)
    if wanted:
        ratios["education"] = min(1.0, EDUCATION_LEVELS[resume["education"]] / wanted)

    available = sum(WEIGHTS[k] for k in ratios) or 1
    breakdown = {k: {"points": round(100 * WEIGHTS[k] * r / available, 1),
                     "max": round(100 * WEIGHTS[k] / available, 1)} for k, r in ratios.items()}
    return {
        "id": resume["id"], "name": resume["name"], "file": resume["file"],
        "title": resume["title"], "years": resume["years"], "education": resume["education"],
        "score": round(sum(b["points"] for b in breakdown.values()), 1),
        "breakdown": breakdown, "must_have": must, "nice_to_have": nice,
        "missing_must_haves": [s for s, e in must.items() if e["level"] == "missing"],
    }


def decide(result: dict, requirements: dict) -> dict:
    """Final round: turn a scored candidate into a HIRE / NO HIRE recommendation."""
    reasons = []
    if result["missing_must_haves"]:
        reasons.append("no evidence of " + ", ".join(result["missing_must_haves"]))
    if result["years"] < requirements["min_years_experience"]:
        reasons.append(f"{result['years']:g} years of experience against "
                       f"{requirements['min_years_experience']:g} required")
    if result["score"] < HIRE_SCORE:
        reasons.append(f"score {result['score']:g} is below the hire line of {HIRE_SCORE}")
    hire = not reasons
    return {
        "decision": "HIRE" if hire else "NO HIRE",
        "borderline": (not hire and result["score"] >= BORDERLINE_SCORE
                       and len(result["missing_must_haves"]) <= 1),
        "decision_reason": (f"score {result['score']:g}, with every must-have and the minimum "
                            "experience met" if hire else "; ".join(reasons)),
    }


def ranking_changes(before: list[dict], after: list[dict]) -> list[str]:
    """Explain, candidate by candidate, how a re-rank moved the shortlist."""
    old = {c["id"]: (i, c) for i, c in enumerate(before, start=1)}
    lines = []
    for rank, c in enumerate(after, start=1):
        if c["id"] not in old:
            lines.append(f"{c['name']} is new at #{rank} (score {c['score']:g}).")
            continue
        old_rank, prev = old[c["id"]]
        if rank == old_rank and c["score"] == prev["score"]:
            continue
        move = ("stayed at" if rank == old_rank else "rose to" if rank < old_rank else "fell to")
        moved = f"{c['name']} {move} #{rank}" + ("" if rank == old_rank else f" from #{old_rank}")
        lines.append(f"{moved}: score {prev['score']:g} → {c['score']:g}{_why(prev, c)}.")
    kept = {c["id"] for c in after}
    dropped = [c["name"] for c in before if c["id"] not in kept]
    if dropped:
        lines.append(f"Dropped out of the shortlist: {', '.join(dropped)}.")
    return lines


def _why(prev: dict, now: dict) -> str:
    was = {**prev["nice_to_have"], **prev["must_have"]}
    current = {**now["nice_to_have"], **now["must_have"]}
    notes = [f"{s}: {e['level']}" for s, e in current.items() if s not in was]
    notes += [f"{s} now a {'must-have' if s in now['must_have'] else 'nice-to-have'}"
              for s in current if s in was and (s in now["must_have"]) != (s in prev["must_have"])]
    notes += [f"{s} no longer counted" for s in was if s not in current]
    old_exp, new_exp = (x["breakdown"].get("experience") for x in (prev, now))
    if old_exp != new_exp and new_exp and new_exp["points"] < new_exp["max"]:
        notes.append(f"{now['years']:g} years is under the minimum")
    return f" ({'; '.join(notes)})" if notes else ""

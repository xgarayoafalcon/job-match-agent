"""Compare a job posting's requirements with the candidate's CV.

The model only judges each requirement and quotes the CV as evidence. Scores
are computed here in code, and a quote that is not really in the CV is thrown
away, so the report can't credit experience the candidate doesn't have.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from job_match_agent.llm import LLM
from job_match_agent.tools.job_posting import parse_json_object

# Block id -> (label in the report, weight in the overall score).
BLOCKS: dict[str, tuple[str, int]] = {
    "required_skills": ("Required skills", 50),
    "experience": ("Experience", 20),
    "languages": ("Languages", 10),
    "education": ("Education", 10),
    "nice_to_have_skills": ("Nice-to-have skills", 10),
}
STATUS_POINTS = {"met": 1.0, "partial": 0.5, "missing": 0.0}

MATCH_PROMPT = """You compare a job posting's requirements with a candidate's CV.
For each requirement below, decide if the CV shows it:

- "met": the CV clearly shows it
- "partial": the CV shows something related or weaker (fewer years, a similar tool)
- "missing": the CV does not show it

For "met" and "partial", "evidence" must be a short quote copied EXACTLY from the CV
(a few words, same spelling). For "missing", "evidence" is null. Never assume skills
that are not written in the CV. Equivalent names count (e.g. "Postgres" for
"PostgreSQL"), but quote the CV's own words.

Answer with ONE JSON object and nothing else:
{{"items": [{{"id": "r1", "status": "met", "evidence": "...", "note": "one short sentence"}}]}}

REQUIREMENTS:
{requirements}

CV:
\"\"\"
{cv}
\"\"\"
"""


@dataclass
class RequirementMatch:
    id: str
    block: str
    requirement: str
    status: str = "missing"
    evidence: str | None = None
    note: str | None = None


@dataclass
class BlockScore:
    block: str
    label: str
    score: int
    met: int
    partial: int
    missing: int


@dataclass
class MatchReport:
    overall_score: int
    blocks: list[BlockScore]
    items: list[RequirementMatch]
    strengths: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_items(requirements: dict[str, Any]) -> list[RequirementMatch]:
    """Turn the extracted requirements into one checkable item per requirement."""
    entries: list[tuple[str, str]] = []
    for skill in requirements.get("required_skills") or []:
        entries.append(("required_skills", str(skill)))
    years = requirements.get("min_years_experience")
    if years:
        title = requirements.get("title") or "this role"
        entries.append(("experience", f"At least {years} years of relevant experience for {title}"))
    for language in requirements.get("languages") or []:
        entries.append(("languages", str(language)))
    if requirements.get("education"):
        entries.append(("education", str(requirements["education"])))
    for skill in requirements.get("nice_to_have_skills") or []:
        entries.append(("nice_to_have_skills", str(skill)))
    return [
        RequirementMatch(id=f"r{i}", block=block, requirement=text)
        for i, (block, text) in enumerate(entries, start=1)
    ]


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def evidence_in_cv(evidence: str | None, cv_text: str) -> bool:
    if not evidence or not evidence.strip():
        return False
    return _normalise(evidence) in _normalise(cv_text)


def apply_answer(items: list[RequirementMatch], answer: dict[str, Any], cv_text: str) -> None:
    """Fill each item from the model's answer, keeping only verifiable evidence."""
    by_id = {
        str(a.get("id")): a
        for a in answer.get("items") or []
        if isinstance(a, dict) and a.get("id") is not None
    }
    for item in items:
        verdict = by_id.get(item.id) or {}
        status = str(verdict.get("status") or "missing").lower()
        if status not in STATUS_POINTS:
            status = "missing"
        evidence = verdict.get("evidence")
        evidence = str(evidence).strip() if evidence else None
        note = verdict.get("note")
        item.note = str(note).strip() if note else None
        if status != "missing" and not evidence_in_cv(evidence, cv_text):
            # The model credited something it couldn't quote from the CV.
            status, evidence = "missing", None
            item.note = "Not found in the CV."
        if status == "missing":
            evidence = None
        item.status, item.evidence = status, evidence


def score_blocks(items: list[RequirementMatch]) -> tuple[int, list[BlockScore]]:
    blocks: list[BlockScore] = []
    weighted, total_weight = 0.0, 0
    for block, (label, weight) in BLOCKS.items():
        members = [i for i in items if i.block == block]
        if not members:
            continue
        points = sum(STATUS_POINTS[i.status] for i in members)
        score = round(100 * points / len(members))
        blocks.append(
            BlockScore(
                block=block,
                label=label,
                score=score,
                met=sum(i.status == "met" for i in members),
                partial=sum(i.status == "partial" for i in members),
                missing=sum(i.status == "missing" for i in members),
            )
        )
        weighted += weight * score
        total_weight += weight
    overall = round(weighted / total_weight) if total_weight else 0
    return overall, blocks


def match_cv(
    requirements: dict[str, Any], cv_text: str, llm: LLM, max_retries: int = 1
) -> MatchReport:
    """One model call (two if the first answer isn't JSON) to score the CV."""
    items = build_items(requirements)
    answer: dict[str, Any] = {}
    if items:
        listing = "\n".join(f"- {i.id} [{BLOCKS[i.block][0]}]: {i.requirement}" for i in items)
        prompt = MATCH_PROMPT.format(requirements=listing, cv=cv_text)
        for attempt in range(max_retries + 1):
            try:
                parsed = parse_json_object(llm(prompt))
                if isinstance(parsed, dict):
                    answer = parsed
                    break
            except (json.JSONDecodeError, ValueError):
                if attempt == max_retries:
                    break
    apply_answer(items, answer, cv_text)
    overall, blocks = score_blocks(items)
    strengths = [f"{i.requirement}: \u201c{i.evidence}\u201d" for i in items if i.status == "met"]
    gaps = [
        f"{i.requirement} ({'partial' if i.status == 'partial' else 'not in the CV'})"
        for i in items
        if i.status != "met" and i.block != "nice_to_have_skills"
    ]
    gaps += [
        f"{i.requirement} (nice to have)"
        for i in items
        if i.status == "missing" and i.block == "nice_to_have_skills"
    ]
    return MatchReport(
        overall_score=overall, blocks=blocks, items=items, strengths=strengths, gaps=gaps
    )

"""Write a headline, a summary and a cover letter tailored to one posting.

The model gets the CV, the requirements the CV really meets (with the quote
that proves it) and the gaps. A fixed rule forbids claiming anything that is
not in the CV, and the result is checked in code: length limits, and a
warning whenever a text names a requirement the CV doesn't show.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from job_match_agent.llm import LLM
from job_match_agent.tools.job_posting import parse_json_object

LANGUAGES = {"en": "English", "es": "Spanish"}
TONES = {
    "professional": "professional and confident, without clichés",
    "friendly": "warm and approachable, still professional",
    "concise": "direct and concise, short sentences",
}
MAX_HEADLINE_CHARS = 220
MAX_SUMMARY_SENTENCES = 4
MAX_COVER_LETTER_WORDS = 300
TARGET_COVER_LETTER_WORDS = 250

WRITING_PROMPT = """You write job application material for a candidate.

RULE THAT CANNOT BE BROKEN: every fact about the candidate (skills, tools, years,
jobs, studies, languages, achievements) must come from the CV below. Never invent
experience, numbers or employers, and don't credit the candidate with qualities or
fields the CV doesn't show (e.g. "a strong maths background" from a computing degree).
If a requirement is in the GAPS list, do not claim it; you may say once, in one
sentence, that the candidate is keen to learn it.

Write in {language}, with a {tone} tone.

Answer with ONE JSON object and nothing else, with these keys:
- "headline": one line for LinkedIn or the top of the CV (max {max_headline} characters)
- "summary": a professional summary of 3 or 4 sentences, tailored to this posting
- "cover_letter": a cover letter of about {target_words} words (never more than
  {max_words}), addressed to the company, linking the candidate's real experience to
  the posting's needs. Use plain paragraphs separated by blank lines. Do not invent a
  recipient's name; no placeholders like [Name].

JOB POSTING (structured):
{requirements}

ABOUT THE COMPANY:
{company}

REQUIREMENTS THE CV MEETS (with the CV quote that proves it):
{strengths}

GAPS (not shown in the CV, never claim them):
{gaps}

CV:
\"\"\"
{cv}
\"\"\"
"""

FIX_PROMPT = """Your previous answer had problems: {problems}
Fix them and answer again with ONLY the JSON object.

{original}"""


@dataclass
class ApplicationTexts:
    headline: str
    summary: str
    cover_letter: str
    language: str
    tone: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text))


def sentence_count(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


# Words that show a sentence admits a gap instead of claiming it.
HONEST_CUES = re.compile(
    r"\b(not|no|without|yet|learn\w*|keen|eager|aprender|aprendiendo|sin|todav[ií]a|"
    r"a[uú]n|aunque|deseos[oa]|ganas)\b",
    re.IGNORECASE,
)


def _mentions(text: str, term: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", text.lower()) is not None


def _claims(text: str, term: str) -> bool:
    """True if a sentence names the term without admitting it's a gap."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return any(_mentions(s, term) and not HONEST_CUES.search(s) for s in sentences)


def check_texts(texts: dict[str, str]) -> list[str]:
    """Length limits the texts must respect."""
    problems = []
    headline = texts.get("headline", "")
    if not headline or len(headline) > MAX_HEADLINE_CHARS or "\n" in headline.strip():
        problems.append(f"the headline must be one line of at most {MAX_HEADLINE_CHARS} chars")
    if not texts.get("summary") or sentence_count(texts["summary"]) > MAX_SUMMARY_SENTENCES:
        problems.append(f"the summary must have at most {MAX_SUMMARY_SENTENCES} sentences")
    words = word_count(texts.get("cover_letter", ""))
    if not words or words > MAX_COVER_LETTER_WORDS:
        problems.append(f"the cover letter has {words} words; it must have at most 300")
    return problems


def gap_warnings(texts: dict[str, str], match: dict[str, Any], cv_text: str) -> list[str]:
    """Flag missing requirements the texts seem to claim (named, not admitted as a gap)."""
    warnings = []
    for item in match.get("items") or []:
        term = item["requirement"]
        if item["status"] != "missing" or len(term) > 40 or _mentions(cv_text, term):
            continue
        for key in ("headline", "summary", "cover_letter"):
            if _claims(texts.get(key, ""), term):
                warnings.append(
                    f"The {key.replace('_', ' ')} mentions “{term}”, which is not in your CV: "
                    "check it doesn't claim experience you don't have."
                )
    return warnings


def _bullets(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines) or "- (none)"


def build_prompt(
    requirements: dict[str, Any],
    match: dict[str, Any],
    cv_text: str,
    company_overview: str | None,
    language: str,
    tone: str,
) -> str:
    items = match.get("items") or []
    strengths = [
        f"{i['requirement']}: “{i['evidence']}”" for i in items if i["status"] in {"met", "partial"}
    ]
    gaps = [i["requirement"] for i in items if i["status"] == "missing"]
    posting = {k: v for k, v in requirements.items() if v not in (None, [], "")}
    company = company_overview
    if not company or company.lower().startswith("unknown"):
        company = "No reliable information. Don't describe the company beyond its name."
    return WRITING_PROMPT.format(
        language=LANGUAGES[language],
        tone=TONES[tone],
        max_headline=MAX_HEADLINE_CHARS,
        target_words=TARGET_COVER_LETTER_WORDS,
        max_words=MAX_COVER_LETTER_WORDS,
        requirements=json.dumps(posting, ensure_ascii=False, indent=2),
        company=company,
        strengths=_bullets(strengths),
        gaps=_bullets(gaps),
        cv=cv_text,
    )


def write_application(
    requirements: dict[str, Any],
    match: dict[str, Any],
    cv_text: str,
    llm: LLM,
    company_overview: str | None = None,
    language: str = "en",
    tone: str = "professional",
    max_retries: int = 1,
) -> ApplicationTexts:
    """One model call, plus one retry if the answer isn't JSON or breaks a length limit."""
    if language not in LANGUAGES:
        raise ValueError(f"language must be one of {sorted(LANGUAGES)}")
    if tone not in TONES:
        raise ValueError(f"tone must be one of {sorted(TONES)}")
    prompt = build_prompt(requirements, match, cv_text, company_overview, language, tone)
    current = prompt
    texts: dict[str, str] = {}
    problems: list[str] = []
    for attempt in range(max_retries + 1):
        raw = llm(current)
        try:
            parsed = parse_json_object(raw)
            if not isinstance(parsed, dict):
                raise ValueError("not a JSON object")
            texts = {
                k: str(parsed.get(k) or "").strip() for k in ("headline", "summary", "cover_letter")
            }
            problems = check_texts(texts)
        except (json.JSONDecodeError, ValueError) as error:
            problems = [f"the answer was not valid JSON ({error})"]
        if not problems or attempt == max_retries:
            break
        current = FIX_PROMPT.format(problems="; ".join(problems), original=prompt)

    if not texts:
        raise ValueError(f"The model did not return the texts: {'; '.join(problems)}")
    warnings = [f"Still to fix by hand: {p}." for p in problems]
    warnings += gap_warnings(texts, match, cv_text)
    return ApplicationTexts(**texts, language=language, tone=tone, warnings=warnings)

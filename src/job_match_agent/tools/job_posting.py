"""Read a job posting (URL, file or raw text) and extract its requirements."""

from __future__ import annotations

import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from smolagents import Tool

from job_match_agent.llm import LLM
from job_match_agent.models import JobRequirements

MAX_POSTING_CHARS = 15_000
USER_AGENT = "Mozilla/5.0 (compatible; job-match-agent/0.1)"

EXTRACTION_PROMPT = """You extract structured data from job postings.
Read the posting below and answer with ONE JSON object and nothing else.
Use exactly these keys:

- "title": job title (string or null)
- "company": company name (string or null)
- "location": city/country (string or null)
- "remote_policy": "remote", "hybrid", "on-site" or null
- "seniority": e.g. "junior", "mid", "senior", "lead" or null
- "min_years_experience": minimum years required (integer or null)
- "required_skills": list of must-have skills and technologies
- "nice_to_have_skills": list of optional / "a plus" skills
- "languages": list of spoken languages required, e.g. ["English (C1)"]
- "education": required degree or null
- "responsibilities": list of the main responsibilities (short phrases)

Only use information present in the posting. Use null or [] when something is not stated.

JOB POSTING:
\"\"\"
{posting}
\"\"\"
"""

RETRY_PROMPT = """Your previous answer was not valid JSON ({error}).
Answer again with ONLY the JSON object, no explanations and no markdown.

{original}"""


def html_to_text(html: str) -> str:
    """Strip markup, scripts and page chrome, keeping readable text."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "svg", "form"]):
        tag.decompose()
    lines = (re.sub(r"\s+", " ", piece) for piece in soup.stripped_strings)
    return "\n".join(line for line in lines if line)


def load_posting(source: str, timeout: float = 15.0) -> str:
    """Return the posting's text from a URL, a local file path or raw text."""
    source = source.strip()
    if re.match(r"^https?://", source, re.IGNORECASE):
        response = requests.get(source, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        response.raise_for_status()
        text = html_to_text(response.text)
    elif len(source) < 1024 and "\n" not in source and Path(source).is_file():
        text = Path(source).read_text(encoding="utf-8")
    else:
        text = source
    if not text.strip():
        raise ValueError("The job posting is empty.")
    return text[:MAX_POSTING_CHARS]


def parse_json_object(raw: str) -> dict:
    """Parse the first JSON object in an LLM answer, tolerating ```json fences."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def extract_requirements(posting_text: str, llm: LLM, max_retries: int = 1) -> JobRequirements:
    """Ask the model for the posting's requirements and validate the answer."""
    prompt = EXTRACTION_PROMPT.format(posting=posting_text)
    current = prompt
    for attempt in range(max_retries + 1):
        raw = llm(current)
        try:
            return JobRequirements.from_dict(parse_json_object(raw))
        except (json.JSONDecodeError, ValueError) as error:
            if attempt == max_retries:
                raise ValueError(f"The model did not return valid JSON: {error}") from error
            current = RETRY_PROMPT.format(error=error, original=prompt)
    raise AssertionError("unreachable")


class ExtractJobRequirementsTool(Tool):
    """smolagents tool so the agent can call the extraction itself."""

    name = "extract_job_requirements"
    description = (
        "Reads a job posting from a URL, a local file path or raw text and returns its "
        "requirements as a JSON object: title, company, location, remote_policy, seniority, "
        "min_years_experience, required_skills, nice_to_have_skills, languages, education, "
        "responsibilities."
    )
    inputs = {
        "source": {
            "type": "string",
            "description": "URL of the job posting, path to a text file, or the posting text.",
        }
    }
    output_type = "object"

    def __init__(self, llm: LLM, **kwargs):
        super().__init__(**kwargs)
        self.llm = llm
        self.last_result: dict | None = None

    def forward(self, source: str) -> dict:
        self.last_result = extract_requirements(load_posting(source), self.llm).to_dict()
        return self.last_result

"""The job-match agent: a smolagents CodeAgent with three tools.

The agent decides how to research the company, but the final result is
assembled in code from the tools' own outputs, so a run that runs out of
steps or answers in prose still returns the posting's requirements and the
CV, and the sources can only be URLs the search actually returned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from smolagents import ActionStep, ChatMessage, CodeAgent, LiteLLMModel, Model

from job_match_agent.llm import LLM, NUM_RETRIES, get_model_id, litellm_llm
from job_match_agent.match import match_cv
from job_match_agent.tools import CompanySearchTool, ExtractJobRequirementsTool, ReadCVTool
from job_match_agent.tools.cv import read_cv
from job_match_agent.tools.job_posting import extract_requirements, load_posting
from job_match_agent.writing import write_application

DEFAULT_MAX_STEPS = 8
UNKNOWN_OVERVIEW = "Unknown: no reliable information found about this company."

TASK = """You help a candidate prepare a job application.

The job posting (a URL, a file path or the posting text) is in the variable `posting`.
The path of the candidate's CV file is in the variable `cv_path`.

Steps:
1. Call `extract_job_requirements(source=posting)`.
2. Call `read_cv(path=cv_path)`.
3. Research the company named in the posting with `web_search`. You have at most 2
   searches in total. Include the location or sector from the posting in the query.
4. Call `final_answer` with a dict with exactly these keys:
   - "company_overview": 2-4 sentences about the company, only from the search results
   - "company_sources": list of result URLs you used, copied exactly
   - "company_confidence": "high", "medium" or "low"

The results may describe a different company with the same name. If they do not clearly
match the posting's company (sector, location, products), use "company_overview": "Unknown",
"company_sources": [] and "company_confidence": "low". Never invent facts or URLs.
If the posting names no company, skip step 3 and answer the same way.
"""


FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)\n?```", re.DOTALL)


def normalise_code_blocks(text: str) -> str:
    """Rewrite a Markdown code fence as the <code> block smolagents expects.

    Gemini sometimes answers with ```...``` fences, which smolagents can't parse,
    and the agent then wastes its steps on parsing errors.
    """
    if "<code>" in text:
        return text
    match = FENCE.search(text)
    if not match:
        return text
    return f"{text[: match.start()]}<code>\n{match.group(1)}\n</code>"


class GeminiCodeModel(LiteLLMModel):
    """LiteLLMModel whose answers always use the <code> tags the CodeAgent parses."""

    def generate(self, *args, **kwargs) -> ChatMessage:
        message = super().generate(*args, **kwargs)
        if isinstance(message.content, str):
            message.content = normalise_code_blocks(message.content)
        return message


@dataclass
class AnalysisResult:
    data: dict[str, Any]
    model_calls: int


@dataclass
class JobMatchAgent:
    agent: CodeAgent
    extract_tool: ExtractJobRequirementsTool
    cv_tool: ReadCVTool
    search_tool: CompanySearchTool


def build_agent(
    model: Model | None = None,
    llm: LLM | None = None,
    search_tool: CompanySearchTool | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    api_key: str | None = None,
    verbosity_level: int = 1,
    public: bool = False,
) -> JobMatchAgent:
    """Wire the agent. Pass ``model`` / ``llm`` / ``search_tool`` fakes in tests.

    ``public=True`` is for the web demo: the tools read no local files except the
    uploaded CV, whatever a visitor (or text inside a posting) asks for.
    """
    model_id = get_model_id()
    model = model or GeminiCodeModel(
        model_id=model_id, api_key=api_key, drop_params=True, num_retries=NUM_RETRIES
    )
    llm = llm or litellm_llm(model_id, api_key=api_key)
    extract_tool = ExtractJobRequirementsTool(llm=llm, allow_files=not public)
    cv_tool = ReadCVTool(allowed_paths=set() if public else None)
    search_tool = search_tool or CompanySearchTool()
    agent = CodeAgent(
        tools=[extract_tool, cv_tool, search_tool],
        model=model,
        max_steps=max_steps,
        verbosity_level=verbosity_level,
    )
    return JobMatchAgent(agent, extract_tool, cv_tool, search_tool)


def count_model_calls(agent: CodeAgent) -> int:
    """Agent steps, one model call each. Extraction inside its tool adds one or two more."""
    return sum(isinstance(step, ActionStep) for step in agent.memory.steps)


def _company_fields(answer: Any, seen_urls: set[str]) -> dict[str, Any]:
    unknown = {
        "company_overview": UNKNOWN_OVERVIEW,
        "company_sources": [],
        "company_confidence": "low",
    }
    if not isinstance(answer, dict):
        return unknown
    overview = str(answer.get("company_overview") or "").strip()
    sources = [u for u in answer.get("company_sources") or [] if u in seen_urls]
    confidence = str(answer.get("company_confidence") or "low").lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    if not overview or overview.lower().startswith("unknown") or not sources:
        return unknown
    return {
        "company_overview": overview,
        "company_sources": sources,
        "company_confidence": confidence,
    }


def analyze(
    posting: str,
    cv_path: str,
    job_agent: JobMatchAgent | None = None,
    write: bool = True,
    language: str = "en",
    tone: str = "professional",
) -> AnalysisResult:
    job_agent = job_agent or build_agent()
    # Read the posting before the agent starts: an unreadable URL fails here with a
    # clear message instead of after several model calls, and it's fetched once.
    posting_text = load_posting(posting, allow_files=job_agent.extract_tool.allow_files)
    if job_agent.cv_tool.allowed_paths is not None:
        job_agent.cv_tool.allowed_paths = {cv_path}
    answer = job_agent.agent.run(
        TASK, additional_args={"posting": posting_text, "cv_path": cv_path}
    )

    # Fall back to direct calls if the agent skipped a tool.
    requirements = job_agent.extract_tool.last_result
    if requirements is None:
        requirements = extract_requirements(posting_text, job_agent.extract_tool.llm)
        requirements = requirements.to_dict()
    cv_text = job_agent.cv_tool.last_text or read_cv(cv_path)

    # The CV comparison runs in code, not as an agent step: it always happens
    # and costs exactly one model call.
    match = match_cv(requirements, cv_text, job_agent.extract_tool.llm)

    data = {
        "requirements": requirements,
        "match": match.to_dict(),
        **_company_fields(answer, job_agent.search_tool.seen_urls),
        "cv_text": cv_text,
    }
    if write:
        # Also in code, after the match: the writer needs the verified evidence.
        data["application"] = write_application(
            requirements,
            data["match"],
            cv_text,
            job_agent.extract_tool.llm,
            company_overview=data["company_overview"],
            language=language,
            tone=tone,
        ).to_dict()
    return AnalysisResult(data=data, model_calls=count_model_calls(job_agent.agent))

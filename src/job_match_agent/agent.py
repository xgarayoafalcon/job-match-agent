"""The job-match agent: a smolagents CodeAgent with three tools.

The agent decides how to research the company, but the final result is
assembled in code from the tools' own outputs, so a run that runs out of
steps or answers in prose still returns the posting's requirements and the
CV, and the sources can only be URLs the search actually returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from smolagents import ActionStep, CodeAgent, LiteLLMModel, Model

from job_match_agent.llm import LLM, NUM_RETRIES, get_model_id, litellm_llm
from job_match_agent.match import match_cv
from job_match_agent.tools import CompanySearchTool, ExtractJobRequirementsTool, ReadCVTool
from job_match_agent.tools.cv import read_cv
from job_match_agent.tools.job_posting import extract_requirements, load_posting
from job_match_agent.writing import write_application

DEFAULT_MAX_STEPS = 8
UNKNOWN_OVERVIEW = "Unknown: no reliable information found about this company."

TASK = """You help a candidate prepare a job application.

Job posting (URL, file path or text): {posting!r}
Candidate CV file: {cv_path!r}

Steps:
1. Call `extract_job_requirements` on the job posting.
2. Call `read_cv` on the CV file.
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
) -> JobMatchAgent:
    """Wire the agent. Pass ``model`` / ``llm`` / ``search_tool`` fakes in tests."""
    model_id = get_model_id()
    model = model or LiteLLMModel(model_id=model_id, drop_params=True, num_retries=NUM_RETRIES)
    llm = llm or litellm_llm(model_id)
    extract_tool = ExtractJobRequirementsTool(llm=llm)
    cv_tool = ReadCVTool()
    search_tool = search_tool or CompanySearchTool()
    agent = CodeAgent(
        tools=[extract_tool, cv_tool, search_tool],
        model=model,
        max_steps=max_steps,
        verbosity_level=1,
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
    answer = job_agent.agent.run(TASK.format(posting=posting, cv_path=cv_path))

    # Fall back to direct calls if the agent skipped a tool.
    requirements = job_agent.extract_tool.last_result
    if requirements is None:
        requirements = extract_requirements(load_posting(posting), job_agent.extract_tool.llm)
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

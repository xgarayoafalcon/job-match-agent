"""The job-match agent: a smolagents CodeAgent with three tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from smolagents import ActionStep, CodeAgent, DuckDuckGoSearchTool, LiteLLMModel, Model, Tool

from job_match_agent.llm import LLM, get_model_id, litellm_llm
from job_match_agent.tools import ExtractJobRequirementsTool, ReadCVTool

DEFAULT_MAX_STEPS = 6

TASK = """You help a candidate prepare a job application.

Job posting (URL, file path or text): {posting!r}
Candidate CV file: {cv_path!r}

Steps:
1. Call `extract_job_requirements` on the job posting.
2. Call `web_search` once or twice to learn about the company (sector, size, products,
   recent news). Skip it if the posting names no company.
3. Call `read_cv` on the CV file.
4. Call `final_answer` with a dict with exactly these keys:
   - "requirements": the dict returned in step 1, unchanged
   - "company_overview": 2-4 sentences about the company, only from what you found
   - "company_sources": list of the URLs you used for the overview
   - "cv_text": the CV text returned in step 3, unchanged

Be economical: every step is a paid model call on a free quota.
"""


@dataclass
class AnalysisResult:
    data: dict[str, Any]
    model_calls: int


def build_tools(llm: LLM, search_tool: Tool | None = None) -> list[Tool]:
    return [
        ExtractJobRequirementsTool(llm=llm),
        search_tool or DuckDuckGoSearchTool(max_results=5),
        ReadCVTool(),
    ]


def build_agent(
    model: Model | None = None,
    llm: LLM | None = None,
    search_tool: Tool | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> CodeAgent:
    """Wire the agent. Pass ``model`` / ``llm`` / ``search_tool`` fakes in tests."""
    model_id = get_model_id()
    model = model or LiteLLMModel(model_id=model_id, drop_params=True)
    llm = llm or litellm_llm(model_id)
    return CodeAgent(
        tools=build_tools(llm, search_tool),
        model=model,
        max_steps=max_steps,
        verbosity_level=1,
    )


def count_model_calls(agent: CodeAgent) -> int:
    """Agent steps, one model call each. Extraction calls inside tools add one or two more."""
    return sum(isinstance(step, ActionStep) for step in agent.memory.steps)


def analyze(posting: str, cv_path: str, agent: CodeAgent | None = None) -> AnalysisResult:
    agent = agent or build_agent()
    result = agent.run(TASK.format(posting=posting, cv_path=cv_path))
    if not isinstance(result, dict) or "requirements" not in result:
        raise ValueError(f"The agent returned an unexpected answer: {result!r}")
    return AnalysisResult(data=result, model_calls=count_model_calls(agent))

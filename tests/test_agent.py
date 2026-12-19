import json

from smolagents import ChatMessage, Model

from job_match_agent.agent import TASK, UNKNOWN_OVERVIEW, analyze, build_agent
from job_match_agent.tools.company_search import BUDGET_EXHAUSTED, CompanySearchTool
from job_match_agent.tools.cv import read_cv

REQUIREMENTS = {"title": "AI Engineer", "company": "Nimbo Analytics", "required_skills": ["Python"]}
RESULTS = [
    {"title": "Nimbo Analytics", "href": "https://nimbo.example", "body": "Retail forecasting."},
    {"title": "Relative link", "href": "/go/v1/abc", "body": "Should be dropped."},
]


class ScriptedModel(Model):
    """Fake smolagents model that replays one scripted answer per agent step."""

    def __init__(self, *answers: str):
        super().__init__(model_id="scripted")
        self.answers = list(answers)
        self.calls = 0

    def generate(self, messages, stop_sequences=None, **kwargs):
        self.calls += 1
        answer = self.answers.pop(0) if self.answers else "I could not finish."
        return ChatMessage(role="assistant", content=answer)


def fake_search(queries):
    def search(query, max_results):
        queries.append(query)
        return RESULTS

    return search


def code(body: str) -> str:
    return f"Thought: next step.\n<code>\n{body}\n</code>"


def make_cv(tmp_path):
    cv = tmp_path / "cv.md"
    cv.write_text("Alex Doe - Python, RAG, Docker", encoding="utf-8")
    return str(cv)


def first_two_steps(posting, cv):
    return (
        code(f"req = extract_job_requirements(source={posting!r})\nprint(req)"),
        code(f"cv = read_cv(path={cv!r})\nprint(cv[:50])"),
    )


def test_agent_runs_end_to_end_with_fakes(tmp_path, examples_dir):
    cv = make_cv(tmp_path)
    posting = str(examples_dir / "ai_engineer_madrid.txt")
    queries = []
    model = ScriptedModel(
        *first_two_steps(posting, cv),
        code("print(web_search(query='Nimbo Analytics retail Madrid'))"),
        code(
            "final_answer({'company_overview': 'Nimbo Analytics builds retail forecasting.', "
            "'company_sources': ['https://nimbo.example', 'https://invented.example'], "
            "'company_confidence': 'medium'})"
        ),
    )
    job_agent = build_agent(
        model=model,
        llm=lambda prompt: json.dumps(REQUIREMENTS),
        search_tool=CompanySearchTool(search_fn=fake_search(queries)),
    )

    result = analyze(posting, cv, job_agent)

    assert result.data["requirements"]["company"] == "Nimbo Analytics"
    assert "RAG" in result.data["cv_text"]
    assert queries == ["Nimbo Analytics retail Madrid"]
    # Invented URLs are dropped: only URLs the search returned survive.
    assert result.data["company_sources"] == ["https://nimbo.example"]
    assert result.data["company_confidence"] == "medium"
    assert result.model_calls == model.calls == 4


def test_running_out_of_steps_still_returns_requirements_and_cv(tmp_path, examples_dir):
    cv = make_cv(tmp_path)
    posting = str(examples_dir / "ai_engineer_madrid.txt")
    looping_search = code("print(web_search(query='Nimbo'))")
    model = ScriptedModel(*first_two_steps(posting, cv), *[looping_search] * 10)
    job_agent = build_agent(
        model=model,
        llm=lambda prompt: json.dumps(REQUIREMENTS),
        search_tool=CompanySearchTool(search_fn=fake_search([])),
        max_steps=5,
    )

    result = analyze(posting, cv, job_agent)

    assert result.data["requirements"]["title"] == "AI Engineer"
    assert "RAG" in result.data["cv_text"]
    assert result.data["company_overview"] == UNKNOWN_OVERVIEW
    assert result.data["company_sources"] == []
    assert job_agent.search_tool.calls == 2  # the budget held


def test_search_tool_enforces_budget_and_drops_relative_links():
    queries = []
    tool = CompanySearchTool(search_fn=fake_search(queries), max_searches=2)

    first = tool.forward("a")
    tool.forward("b")
    third = tool.forward("c")

    assert "https://nimbo.example" in first
    assert "/go/v1" not in first
    assert third == BUDGET_EXHAUSTED
    assert queries == ["a", "b"]
    assert tool.seen_urls == {"https://nimbo.example"}


def test_unknown_overview_when_agent_says_so(tmp_path, examples_dir):
    cv = make_cv(tmp_path)
    posting = str(examples_dir / "ai_engineer_madrid.txt")
    model = ScriptedModel(
        *first_two_steps(posting, cv),
        code(
            "final_answer({'company_overview': 'Unknown', 'company_sources': [], "
            "'company_confidence': 'low'})"
        ),
    )
    job_agent = build_agent(
        model=model,
        llm=lambda prompt: json.dumps(REQUIREMENTS),
        search_tool=CompanySearchTool(search_fn=fake_search([])),
    )
    assert analyze(posting, cv, job_agent).data["company_overview"] == UNKNOWN_OVERVIEW


def test_agent_wiring():
    job_agent = build_agent(model=ScriptedModel(), llm=lambda p: "{}", max_steps=4)
    assert job_agent.agent.max_steps == 4
    assert {"extract_job_requirements", "web_search", "read_cv"} <= set(job_agent.agent.tools)


def test_task_mentions_every_tool_and_the_budget():
    for name in ("extract_job_requirements", "web_search", "read_cv", "final_answer"):
        assert name in TASK
    assert "at most 2" in TASK


def test_read_cv_reads_text_files(tmp_path):
    cv = tmp_path / "cv.txt"
    cv.write_text("  Python developer  \n", encoding="utf-8")
    assert read_cv(str(cv)) == "Python developer"


def test_markdown_fences_become_code_tags():
    from job_match_agent.agent import normalise_code_blocks

    fenced = "Thought: search.\n```python\nprint(web_search(query='x'))\n```"
    assert normalise_code_blocks(fenced) == (
        "Thought: search.\n<code>\nprint(web_search(query='x'))\n</code>"
    )
    bare = "```\nfinal_answer({})\n```</code>"
    assert normalise_code_blocks(bare) == "<code>\nfinal_answer({})\n</code>"
    tagged = "<code>\nprint(1)\n"
    assert normalise_code_blocks(tagged) == tagged


def test_public_cv_tool_reads_only_the_uploaded_cv(tmp_path):
    import pytest

    from job_match_agent.tools.cv import ReadCVTool

    cv = make_cv(tmp_path)
    other = tmp_path / "other.txt"
    other.write_text("server file", encoding="utf-8")
    tool = ReadCVTool(allowed_paths={cv})
    assert "Python" in tool.forward(cv)
    with pytest.raises(PermissionError):
        tool.forward(str(other))


def test_public_agent_blocks_files(tmp_path):
    job_agent = build_agent(model=ScriptedModel(), llm=lambda p: "{}", public=True)
    assert job_agent.extract_tool.allow_files is False
    assert job_agent.cv_tool.allowed_paths == set()

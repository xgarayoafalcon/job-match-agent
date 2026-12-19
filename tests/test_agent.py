import json

from smolagents import ChatMessage, Model, Tool

from job_match_agent.agent import TASK, analyze, build_agent
from job_match_agent.tools.cv import read_cv

REQUIREMENTS = {"title": "AI Engineer", "company": "Nimbo Analytics", "required_skills": ["Python"]}


class ScriptedModel(Model):
    """Fake smolagents model that replays one scripted answer per agent step."""

    def __init__(self, *answers: str):
        super().__init__(model_id="scripted")
        self.answers = list(answers)
        self.calls = 0

    def generate(self, messages, stop_sequences=None, **kwargs):
        self.calls += 1
        return ChatMessage(role="assistant", content=self.answers.pop(0))


class FakeSearch(Tool):
    name = "web_search"
    description = "Fake web search."
    inputs = {"query": {"type": "string", "description": "query"}}
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.queries = []

    def forward(self, query: str) -> str:
        self.queries.append(query)
        return "[Nimbo Analytics](https://nimbo.example) Forecasting software for retail."


def code(body: str) -> str:
    return f"Thought: next step.\n<code>\n{body}\n</code>"


def test_agent_runs_end_to_end_with_fakes(tmp_path, examples_dir):
    cv = tmp_path / "cv.md"
    cv.write_text("Alex Doe - Python, RAG, Docker", encoding="utf-8")
    posting = str(examples_dir / "ai_engineer_madrid.txt")

    model = ScriptedModel(
        code(f"req = extract_job_requirements(source={posting!r})\nprint(req)"),
        code("info = web_search(query='Nimbo Analytics company')\nprint(info)"),
        code(
            f"cv = read_cv(path={str(cv)!r})\n"
            "final_answer({'requirements': req, "
            "'company_overview': 'Nimbo Analytics builds forecasting software for retail.', "
            "'company_sources': ['https://nimbo.example'], 'cv_text': cv})"
        ),
    )
    search = FakeSearch()
    agent = build_agent(
        model=model, llm=lambda prompt: json.dumps(REQUIREMENTS), search_tool=search
    )

    result = analyze(posting, str(cv), agent=agent)

    assert result.data["requirements"]["company"] == "Nimbo Analytics"
    assert result.data["company_sources"] == ["https://nimbo.example"]
    assert "RAG" in result.data["cv_text"]
    assert search.queries == ["Nimbo Analytics company"]
    assert result.model_calls == model.calls == 3


def test_agent_respects_max_steps():
    agent = build_agent(
        model=ScriptedModel(), llm=lambda p: "{}", search_tool=FakeSearch(), max_steps=4
    )
    assert agent.max_steps == 4
    assert {"extract_job_requirements", "web_search", "read_cv"} <= set(agent.tools)


def test_task_mentions_every_tool():
    for name in ("extract_job_requirements", "web_search", "read_cv", "final_answer"):
        assert name in TASK


def test_read_cv_reads_text_files(tmp_path):
    cv = tmp_path / "cv.txt"
    cv.write_text("  Python developer  \n", encoding="utf-8")
    assert read_cv(str(cv)) == "Python developer"

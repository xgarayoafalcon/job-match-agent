import json

import pytest

from job_match_agent.models import JobRequirements
from job_match_agent.tools import job_posting
from job_match_agent.tools.job_posting import (
    ExtractJobRequirementsTool,
    extract_requirements,
    html_to_text,
    load_posting,
    parse_json_object,
)

SAMPLE_ANSWER = {
    "title": "AI Engineer (LLM Applications)",
    "company": "Nimbo Analytics",
    "location": "Madrid, Spain",
    "remote_policy": "hybrid",
    "seniority": None,
    "min_years_experience": 2,
    "required_skills": ["Python", "LLM APIs", "RAG", "Docker", "FastAPI"],
    "nice_to_have_skills": ["LangGraph", "smolagents"],
    "languages": ["Spanish (native)", "English (B2)"],
    "education": "Degree in Computer Science or similar",
    "responsibilities": ["Ship LLM-powered features"],
}


class FakeLLM:
    """Returns canned answers in order and records the prompts it received."""

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0)


def test_extract_requirements_parses_model_json(examples_dir):
    posting = load_posting(str(examples_dir / "ai_engineer_madrid.txt"))
    llm = FakeLLM(json.dumps(SAMPLE_ANSWER))

    result = extract_requirements(posting, llm)

    assert result.title == "AI Engineer (LLM Applications)"
    assert result.min_years_experience == 2
    assert "RAG" in result.required_skills
    assert "Nimbo Analytics" in llm.prompts[0]  # the posting reached the prompt


def test_extract_requirements_accepts_markdown_fences():
    llm = FakeLLM("```json\n" + json.dumps(SAMPLE_ANSWER) + "\n```")
    assert extract_requirements("posting", llm).company == "Nimbo Analytics"


def test_extract_requirements_retries_once_on_invalid_json():
    llm = FakeLLM("Sure! Here are the requirements.", json.dumps(SAMPLE_ANSWER))

    result = extract_requirements("posting", llm)

    assert result.company == "Nimbo Analytics"
    assert len(llm.prompts) == 2
    assert "not valid JSON" in llm.prompts[1]


def test_extract_requirements_gives_up_after_retries():
    llm = FakeLLM("nope", "still nope")
    with pytest.raises(ValueError, match="valid JSON"):
        extract_requirements("posting", llm)


def test_from_dict_normalises_messy_values():
    result = JobRequirements.from_dict(
        {
            "min_years_experience": "5+ years",
            "required_skills": "PyTorch, SQL; MLflow",
            "languages": ["English", "", None, "English"],
            "title": "  ",
        }
    )
    assert result.min_years_experience == 5
    assert result.required_skills == ["PyTorch", "SQL", "MLflow"]
    assert result.languages == ["English"]
    assert result.title is None
    assert set(result.to_dict()) == set(SAMPLE_ANSWER)


def test_parse_json_object_finds_object_inside_text():
    assert parse_json_object('Answer: {"title": "X"} hope it helps') == {"title": "X"}


def test_html_to_text_drops_scripts_and_navigation():
    html = """
    <html><head><style>body{}</style><script>track()</script></head>
    <body><nav>Home | Jobs</nav><h1>ML Engineer</h1>
    <p>Python   and
    SQL</p><footer>Cookies</footer></body></html>
    """
    text = html_to_text(html)
    assert text == "ML Engineer\nPython and SQL"


def test_load_posting_fetches_urls(monkeypatch):
    class FakeResponse:
        text = f"<html><body><h1>Data Scientist</h1><p>{'Python and SQL. ' * 20}</p></body></html>"

        def raise_for_status(self):
            pass

    calls = {}

    def fake_get(url, headers, timeout):
        calls["url"] = url
        return FakeResponse()

    monkeypatch.setattr(job_posting.requests, "get", fake_get)

    assert load_posting("https://example.com/job/1").startswith("Data Scientist\nPython and SQL.")
    assert calls["url"] == "https://example.com/job/1"


def test_load_posting_accepts_raw_text_and_rejects_empty():
    assert load_posting("Python developer\nRemote") == "Python developer\nRemote"
    with pytest.raises(ValueError):
        load_posting("   ")


def test_tool_returns_a_dict(examples_dir):
    tool = ExtractJobRequirementsTool(llm=FakeLLM(json.dumps(SAMPLE_ANSWER)))
    output = tool.forward(str(examples_dir / "ml_engineer_remote.txt"))
    assert output["company"] == "Nimbo Analytics"
    assert isinstance(output["required_skills"], list)


def test_linkedin_search_links_point_to_the_job_page():
    from job_match_agent.tools.job_posting import normalise_posting_url

    search = (
        "https://www.linkedin.com/jobs/search-results/?currentJobId=4482998950"
        "&keywords=data%20scientist&geoId=103637954"
    )
    assert normalise_posting_url(search) == "https://www.linkedin.com/jobs/view/4482998950/"
    view = "https://www.linkedin.com/jobs/view/4482998950/"
    assert normalise_posting_url(view) == view
    other = "https://example.com/jobs?currentJobId=1"
    assert normalise_posting_url(other) == other


def test_empty_page_gives_a_clear_error(monkeypatch):
    from job_match_agent.tools.job_posting import PostingUnreadableError

    class Response:
        text = "<html><body><nav>Sign in</nav></body></html>"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(job_posting.requests, "get", lambda *a, **k: Response())
    with pytest.raises(PostingUnreadableError, match="paste it instead"):
        load_posting("https://www.linkedin.com/jobs/search-results/?keywords=x")


def test_http_errors_give_a_clear_error(monkeypatch):
    import requests

    from job_match_agent.tools.job_posting import PostingUnreadableError

    def fail(*args, **kwargs):
        response = requests.Response()
        response.status_code = 403
        raise requests.HTTPError(response=response)

    monkeypatch.setattr(job_posting.requests, "get", fail)
    with pytest.raises(PostingUnreadableError, match="blocks automatic reading"):
        load_posting("https://example.com/job")


def test_public_mode_never_reads_local_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("server secret", encoding="utf-8")
    assert load_posting(str(secret)) == "server secret"
    assert load_posting(str(secret), allow_files=False) == str(secret)


def test_linkedin_job_is_read_from_the_guest_page_first(monkeypatch):
    from job_match_agent.tools.job_posting import linkedin_job_id

    assert linkedin_job_id("https://es.linkedin.com/jobs/view/data-scientist-at-acme-123/") == "123"
    assert linkedin_job_id("https://www.linkedin.com/jobs/search-results/?keywords=x") is None
    assert linkedin_job_id("https://example.com/jobs/view/123") is None

    asked = []

    class Response:
        def __init__(self, url):
            self.url = url
            self.status_code = 429 if "jobs-guest" in url else 200
            self.text = f"<p>{'Data Scientist at Acme. Python. ' * 10}</p>"

        def raise_for_status(self):
            if self.status_code >= 400:
                import requests

                raise requests.HTTPError(response=self)

    def fake_get(url, headers, timeout):
        asked.append(url)
        return Response(url)

    monkeypatch.setattr(job_posting.requests, "get", fake_get)
    text = load_posting("https://www.linkedin.com/jobs/search-results/?currentJobId=123&geoId=1")
    assert text.startswith("Data Scientist at Acme.")
    assert asked == [
        "https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/123",
        "https://www.linkedin.com/jobs/view/123/",
    ]

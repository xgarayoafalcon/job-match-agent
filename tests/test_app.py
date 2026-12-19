import os

import pytest

gr = pytest.importorskip("gradio")
app = pytest.importorskip("app")
from job_match_agent import web  # noqa: E402

KEY = "AIzaFAKE-test-key-123"


def test_errors_never_echo_the_key():
    message = web.friendly_error(RuntimeError(f"boom for key {KEY}"), KEY)
    assert KEY not in message and "***" in message


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("API key not valid. Please pass a valid API key.", "rejected the API key"),
        ("429 RESOURCE_EXHAUSTED quota", "quota"),
        ("503 Service Unavailable", "overloaded"),
    ],
)
def test_friendly_errors(raw, expected):
    assert expected in web.friendly_error(RuntimeError(raw), KEY)


def test_missing_inputs_are_rejected_before_any_model_call(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "LOCAL_KEY", None)
    cv = tmp_path / "cv.md"
    cv.write_text("Python developer", encoding="utf-8")
    with pytest.raises(gr.Error):
        app.run("", "posting", str(cv), "en", "professional", True)
    with pytest.raises(gr.Error):
        app.run(KEY, "  ", str(cv), "en", "professional", True)
    with pytest.raises(gr.Error):
        app.run(KEY, "posting", None, "en", "professional", True)


def test_key_goes_to_this_request_only(tmp_path, monkeypatch):
    cv = tmp_path / "cv.md"
    cv.write_text("Python developer", encoding="utf-8")
    seen = {}

    def fake_build_agent(api_key=None, verbosity_level=1, public=False):
        seen["api_key"], seen["verbosity"], seen["public"] = api_key, verbosity_level, public
        return "agent"

    def fake_analyze(posting, cv_path, job_agent, write, language, tone):
        class Result:
            data = {"requirements": {"title": "AI Engineer"}, "company_overview": "Unknown"}

        return Result()

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(web, "build_agent", fake_build_agent)
    monkeypatch.setattr(web, "analyze", fake_analyze)

    report, path = app.run(f"  {KEY} ", "posting", str(cv), "es", "friendly", True)

    assert seen == {"api_key": KEY, "verbosity": 0, "public": True}
    assert "# AI Engineer" in report
    assert path.endswith("job_match_report.md")
    assert "GEMINI_API_KEY" not in os.environ  # the key was never put in the environment


def test_local_key_is_never_used_on_a_space(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "owner-key")
    monkeypatch.setenv("SPACE_ID", "someone/job-match-agent")
    assert app.local_api_key() is None


def test_local_key_comes_from_the_environment_off_a_space(monkeypatch):
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", " owner-key ")
    assert app.local_api_key() == "owner-key"


def test_empty_key_falls_back_to_the_local_key_only(tmp_path, monkeypatch):
    cv = tmp_path / "cv.md"
    cv.write_text("Python developer", encoding="utf-8")
    seen = {}

    def fake_build_agent(api_key=None, verbosity_level=1, public=False):
        seen["api_key"] = api_key
        raise RuntimeError("stop here")

    monkeypatch.setattr(web, "build_agent", fake_build_agent)
    monkeypatch.setattr(app, "LOCAL_KEY", "owner-key")
    with pytest.raises(gr.Error):
        app.run("", "posting", str(cv), "en", "professional", True)
    assert seen["api_key"] == "owner-key"
    # A key typed in the page wins over the local one.
    with pytest.raises(gr.Error):
        app.run(KEY, "posting", str(cv), "en", "professional", True)
    assert seen["api_key"] == KEY

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from job_match_agent import web  # noqa: E402
from job_match_agent.web import UserFacingError  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "demo" / "streamlit_app.py"
spec = importlib.util.spec_from_file_location("streamlit_app", APP)
streamlit_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(streamlit_app)


class Upload:
    def __init__(self, name, data):
        self.name, self.size, self._data = name, len(data), data

    def getvalue(self):
        return self._data


def test_never_uses_a_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "owner-key")
    with pytest.raises(UserFacingError, match="API key"):
        streamlit_app.analyze_upload(
            "", "posting", Upload("cv.md", b"Python"), "en", "professional", True
        )


def test_rejects_missing_or_wrong_uploads():
    with pytest.raises(UserFacingError, match="Upload your CV"):
        streamlit_app.analyze_upload("key", "posting", None, "en", "professional", True)
    with pytest.raises(UserFacingError, match="PDF, Markdown or text"):
        streamlit_app.analyze_upload(
            "key", "posting", Upload("cv.exe", b"x"), "en", "professional", True
        )


def test_upload_is_a_temporary_file_passed_with_the_visitor_key(monkeypatch):
    seen = {}

    def fake_build_agent(api_key=None, verbosity_level=1, public=False):
        seen.update(api_key=api_key, public=public)
        return "agent"

    def fake_analyze(posting, cv_path, job_agent, write, language, tone):
        seen["cv_path"] = cv_path
        seen["cv_text"] = Path(cv_path).read_text(encoding="utf-8")

        class Result:
            data = {"requirements": {"title": "AI Engineer"}}

        return Result()

    monkeypatch.setattr(web, "build_agent", fake_build_agent)
    monkeypatch.setattr(web, "analyze", fake_analyze)
    report = streamlit_app.analyze_upload(
        " visitor-key ", "posting", Upload("CV.MD", b"Python dev"), "en", "professional", True
    )
    assert report.startswith("# AI Engineer")
    assert seen["api_key"] == "visitor-key" and seen["public"] is True
    assert seen["cv_text"] == "Python dev"
    assert not Path(seen["cv_path"]).exists()  # deleted after the run

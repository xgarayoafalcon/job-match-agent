"""What the web demos (Gradio and Streamlit) share: input checks, the run, errors.

Every visitor uses their own free Gemini API key. It is passed to this run's
model calls only: never written to the environment, to disk or to the logs, and
error messages never echo it, so one visitor can't spend another's quota.
"""

from __future__ import annotations

from pathlib import Path

from job_match_agent.agent import analyze, build_agent
from job_match_agent.report import render_report
from job_match_agent.tools.job_posting import PostingUnreadableError

MAX_CV_MB = 5
MAX_POSTING_CHARS = 20_000
CV_TYPES = (".pdf", ".md", ".txt")
KEY_URL = "https://aistudio.google.com/apikey"
REPO_URL = "https://github.com/xgarayoafalcon/job-match-agent"

INTRO = f"""Paste a job posting (text or URL) and upload your CV. An AI agent extracts the
posting's requirements, researches the company, scores how well your CV matches each block
of requirements and drafts a headline, a summary and a cover letter, **using only what your
CV says**.

You need a free Gemini API key: create one in [Google AI Studio]({KEY_URL}) without
enabling billing. Your key and your CV are used only for this request and are not stored.
A run takes about a minute and uses around 8 model calls of your free quota.
[Source code]({REPO_URL})
"""


class UserFacingError(Exception):
    """A problem to show the visitor as it is: short, and without their key."""

    def __init__(self, message: str, title: str = "Error"):
        super().__init__(message)
        self.message = message
        self.title = title


def friendly_error(error: Exception, api_key: str) -> str:
    """A short message for the visitor, never echoing their key."""
    text = str(error).replace(api_key, "***") if api_key else str(error)
    lowered = text.lower()
    if "api key not valid" in lowered or "api_key_invalid" in lowered or "401" in lowered:
        return f"Gemini rejected the API key. Check it, or create a new one at {KEY_URL}."
    if "429" in lowered or "quota" in lowered or "rate limit" in lowered:
        return "Your Gemini free quota is used up for now. Wait a minute and try again."
    if "503" in lowered or "overloaded" in lowered or "unavailable" in lowered:
        return "Gemini is overloaded right now. Try again in a minute."
    return f"Something went wrong: {text[:300]}"


def check_inputs(api_key: str, posting: str, cv_path: str | None) -> None:
    if not api_key:
        raise UserFacingError(f"Paste your free Gemini API key first ({KEY_URL}).")
    if not posting:
        raise UserFacingError("Paste the job posting text or its URL.")
    if len(posting) > MAX_POSTING_CHARS:
        raise UserFacingError(f"The posting is too long (max {MAX_POSTING_CHARS} characters).")
    if not cv_path:
        raise UserFacingError("Upload your CV (PDF, Markdown or text).")
    if Path(cv_path).stat().st_size > MAX_CV_MB * 1024 * 1024:
        raise UserFacingError(f"The CV file is too big (max {MAX_CV_MB} MB).")


def run_analysis(
    api_key: str,
    posting: str,
    cv_path: str | None,
    language: str = "en",
    tone: str = "professional",
    write_texts: bool = True,
) -> str:
    """Check the inputs, run the agent with the visitor's key and return the Markdown report."""
    api_key = (api_key or "").strip()
    posting = (posting or "").strip()
    check_inputs(api_key, posting, cv_path)
    try:
        # public=True: the tools read no local file but the uploaded CV.
        # verbosity 0: the agent's log would print the CV into the server logs.
        job_agent = build_agent(api_key=api_key, verbosity_level=0, public=True)
        result = analyze(
            posting, cv_path, job_agent, write=write_texts, language=language, tone=tone
        )
    except PostingUnreadableError as error:
        raise UserFacingError(str(error), title="Couldn't read the posting") from None
    except Exception as error:
        raise UserFacingError(friendly_error(error, api_key), title="Analysis failed") from None
    return render_report(result.data)

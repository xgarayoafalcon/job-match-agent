"""Web demo (Gradio): paste a job posting, upload a CV, get the match report.

Every visitor uses their own free Gemini API key. The key is passed to this
request's model calls only: it is never written to the environment, to disk
or to the logs, so one visitor can't spend another's (or the owner's) quota.

Run locally:  python app.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Lets the Hugging Face Space import the package without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402

from job_match_agent.agent import analyze, build_agent  # noqa: E402
from job_match_agent.report import render_report  # noqa: E402
from job_match_agent.tools.job_posting import PostingUnreadableError  # noqa: E402
from job_match_agent.writing import LANGUAGES, TONES  # noqa: E402

MAX_CV_MB = 5
MAX_POSTING_CHARS = 20_000
KEY_URL = "https://aistudio.google.com/apikey"
REPO_URL = "https://github.com/xgarayoafalcon/job-match-agent"


def local_api_key() -> str | None:
    """The Gemini key from a local .env, so the app on your own PC doesn't ask for it.

    Never on a Hugging Face Space (it sets SPACE_ID): there every visitor must bring
    their own key, so nobody can spend the owner's quota.
    """
    if os.getenv("SPACE_ID"):
        return None
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return (os.getenv("GEMINI_API_KEY") or "").strip() or None


LOCAL_KEY = local_api_key()

INTRO = f"""# Job match agent

Paste a job posting (text or URL) and upload your CV. An AI agent extracts the posting's
requirements, researches the company, scores how well your CV matches each block of
requirements and drafts a headline, a summary and a cover letter, **using only what your
CV says**.

You need a free Gemini API key: create one in [Google AI Studio]({KEY_URL}) without
enabling billing. Your key and your CV are used only for this request and are not stored.
A run takes about a minute and uses around 8 model calls of your free quota.
[Source code]({REPO_URL})
"""


def friendly_error(error: Exception, api_key: str) -> str:
    """A short message for the visitor, never echoing their key."""
    text = str(error).replace(api_key, "***")
    lowered = text.lower()
    if "api key not valid" in lowered or "api_key_invalid" in lowered or "401" in lowered:
        return f"Gemini rejected the API key. Check it, or create a new one at {KEY_URL}."
    if "429" in lowered or "quota" in lowered or "rate limit" in lowered:
        return "Your Gemini free quota is used up for now. Wait a minute and try again."
    if "503" in lowered or "overloaded" in lowered or "unavailable" in lowered:
        return "Gemini is overloaded right now. Try again in a minute."
    return f"Something went wrong: {text[:300]}"


def run(
    api_key: str,
    posting: str,
    cv_file: str | None,
    language: str,
    tone: str,
    write_texts: bool,
) -> tuple[str, str]:
    api_key = (api_key or "").strip() or (LOCAL_KEY or "")
    posting = (posting or "").strip()
    if not api_key:
        raise gr.Error(f"Paste your free Gemini API key first ({KEY_URL}).")
    if not posting:
        raise gr.Error("Paste the job posting text or its URL.")
    if len(posting) > MAX_POSTING_CHARS:
        raise gr.Error(f"The posting is too long (max {MAX_POSTING_CHARS} characters).")
    if not cv_file:
        raise gr.Error("Upload your CV (PDF, Markdown or text).")
    if Path(cv_file).stat().st_size > MAX_CV_MB * 1024 * 1024:
        raise gr.Error(f"The CV file is too big (max {MAX_CV_MB} MB).")

    try:
        # verbosity 0: the agent's log would print the CV into the Space's logs.
        job_agent = build_agent(api_key=api_key, verbosity_level=0, public=True)
        result = analyze(
            posting, cv_file, job_agent, write=write_texts, language=language, tone=tone
        )
    except gr.Error:
        raise
    except PostingUnreadableError as error:
        raise gr.Error(str(error), title="Couldn't read the posting", duration=None) from None
    except Exception as error:  # shown to the visitor, without the key
        raise gr.Error(
            friendly_error(error, api_key), title="Analysis failed", duration=None
        ) from None

    report = render_report(result.data)
    out_dir = Path(tempfile.mkdtemp(prefix="job-match-"))
    out_file = out_dir / "job_match_report.md"
    out_file.write_text(report, encoding="utf-8")
    return report, str(out_file)


def build_demo() -> gr.Blocks:
    # delete_cache removes uploaded CVs and reports from the server after an hour.
    with gr.Blocks(title="Job match agent", delete_cache=(1800, 3600)) as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                api_key = gr.Textbox(
                    label=(
                        "Gemini API key (optional: using the one in your .env)"
                        if LOCAL_KEY
                        else "Your Gemini API key"
                    ),
                    type="password",
                    # The .env key never reaches the browser: the field stays empty.
                    placeholder=(
                        "Leave empty to use your .env key, or type another one"
                        if LOCAL_KEY
                        else "AIza..."
                    ),
                )
                posting = gr.Textbox(
                    label="Job posting (text or URL)",
                    lines=10,
                    placeholder="Paste the posting here, or its https:// link",
                )
                cv_file = gr.File(
                    label="Your CV",
                    file_types=[".pdf", ".md", ".txt"],
                    type="filepath",
                )
                with gr.Row():
                    language = gr.Dropdown(
                        choices=[(name, code) for code, name in LANGUAGES.items()],
                        value="en",
                        label="Language of the texts",
                    )
                    tone = gr.Dropdown(choices=list(TONES), value="professional", label="Tone")
                write_texts = gr.Checkbox(
                    value=True, label="Write headline, summary and cover letter"
                )
                button = gr.Button("Analyze", variant="primary")
            with gr.Column(scale=2):
                download = gr.DownloadButton("Download report (.md)")
                report = gr.Markdown("The report will appear here.")
        button.click(
            run,
            inputs=[api_key, posting, cv_file, language, tone, write_texts],
            outputs=[report, download],
            concurrency_limit=2,
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()

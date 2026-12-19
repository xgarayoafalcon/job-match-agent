"""Web demo (Gradio): paste a job posting, upload a CV, get the match report.

Every visitor uses their own free Gemini API key (see job_match_agent/web.py).
On your own PC the key can come from .env instead; never on a Hugging Face Space.

Run locally:  python app.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Lets a hosted copy import the package without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402

from job_match_agent.web import INTRO as WEB_INTRO  # noqa: E402
from job_match_agent.web import UserFacingError, run_analysis  # noqa: E402
from job_match_agent.writing import LANGUAGES, TONES  # noqa: E402

INTRO = "# Job match agent\n\n" + WEB_INTRO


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


def run(
    api_key: str,
    posting: str,
    cv_file: str | None,
    language: str,
    tone: str,
    write_texts: bool,
) -> tuple[str, str]:
    api_key = (api_key or "").strip() or (LOCAL_KEY or "")
    try:
        report = run_analysis(api_key, posting, cv_file, language, tone, write_texts)
    except UserFacingError as error:
        raise gr.Error(error.message, title=error.title, duration=None) from None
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

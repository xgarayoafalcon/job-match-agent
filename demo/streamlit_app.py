"""Web demo for Streamlit Community Cloud (free, no card, sign in with GitHub).

Same agent and report as the Gradio app. Every visitor pastes their own Gemini
key: this app never reads a key from the environment, .env or Streamlit secrets.

Run locally:  streamlit run demo/streamlit_app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st  # noqa: E402

from job_match_agent.web import (  # noqa: E402
    CV_TYPES,
    INTRO,
    MAX_CV_MB,
    UserFacingError,
    run_analysis,
)
from job_match_agent.writing import LANGUAGES, TONES  # noqa: E402


def analyze_upload(api_key, posting, upload, language, tone, write_texts) -> str:
    """Save the upload to a temporary file only for this run, then delete it."""
    if upload is None:
        raise UserFacingError("Upload your CV (PDF, Markdown or text).")
    if upload.size > MAX_CV_MB * 1024 * 1024:
        raise UserFacingError(f"The CV file is too big (max {MAX_CV_MB} MB).")
    suffix = Path(upload.name).suffix.lower()
    if suffix not in CV_TYPES:
        raise UserFacingError("The CV must be a PDF, Markdown or text file.")
    with tempfile.TemporaryDirectory(prefix="job-match-") as folder:
        cv_path = Path(folder) / f"cv{suffix}"
        cv_path.write_bytes(upload.getvalue())
        return run_analysis(api_key, posting, str(cv_path), language, tone, write_texts)


def main() -> None:
    st.set_page_config(page_title="Job match agent", page_icon="🧭", layout="wide")
    st.title("Job match agent")
    st.markdown(INTRO)

    left, right = st.columns([1, 2], gap="large")
    with left, st.form("analyze"):
        api_key = st.text_input("Your Gemini API key", type="password", placeholder="AIza...")
        posting = st.text_area(
            "Job posting (text or URL)",
            height=220,
            placeholder="Paste the posting here, or its https:// link",
        )
        upload = st.file_uploader("Your CV", type=[t.lstrip(".") for t in CV_TYPES])
        col1, col2 = st.columns(2)
        language = col1.selectbox(
            "Language of the texts", list(LANGUAGES), format_func=LANGUAGES.get
        )
        tone = col2.selectbox("Tone", list(TONES))
        write_texts = st.checkbox("Write headline, summary and cover letter", value=True)
        submitted = st.form_submit_button("Analyze", type="primary", use_container_width=True)

    with right:
        if submitted:
            with st.spinner("Analyzing: this takes about a minute..."):
                try:
                    st.session_state["report"] = analyze_upload(
                        api_key, posting, upload, language, tone, write_texts
                    )
                except UserFacingError as error:
                    st.session_state.pop("report", None)
                    st.error(f"**{error.title}.** {error.message}")
        report = st.session_state.get("report")
        if report:
            st.download_button(
                "Download report (.md)",
                report,
                file_name="job_match_report.md",
                mime="text/markdown",
            )
            st.markdown(report)
        elif not submitted:
            st.info("The report will appear here.")


if __name__ == "__main__":
    main()

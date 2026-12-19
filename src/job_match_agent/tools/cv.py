"""Read the candidate's CV from a PDF, Markdown or plain text file."""

from __future__ import annotations

from pathlib import Path

from smolagents import Tool

MAX_CV_CHARS = 15_000


def read_cv(path: str) -> str:
    file = Path(path).expanduser()
    if not file.is_file():
        raise FileNotFoundError(f"CV not found: {file}")
    if file.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    else:
        text = file.read_text(encoding="utf-8")
    text = text.strip()
    if not text:
        raise ValueError(f"No text could be read from {file}")
    return text[:MAX_CV_CHARS]


class ReadCVTool(Tool):
    name = "read_cv"
    description = "Reads the candidate's CV (PDF, Markdown or text file) and returns its text."
    inputs = {"path": {"type": "string", "description": "Path to the CV file."}}
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.last_text: str | None = None

    def forward(self, path: str) -> str:
        self.last_text = read_cv(path)
        return self.last_text

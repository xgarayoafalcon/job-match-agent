"""Command line entry point:

python -m job_match_agent.analyze --posting <url | file | text> --cv <cv.pdf> [--output report.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from job_match_agent.agent import DEFAULT_MAX_STEPS, analyze, build_agent
from job_match_agent.report import render_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a job posting against a CV.")
    parser.add_argument("--posting", required=True, help="URL, text file or posting text")
    parser.add_argument("--cv", required=True, help="Path to the CV (PDF, Markdown or text)")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument(
        "--format", choices=["markdown", "json"], default="markdown", help="Report format"
    )
    parser.add_argument("--output", help="Save the report to this file instead of printing it")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    result = analyze(args.posting, args.cv, build_agent(max_steps=args.max_steps))
    if args.format == "json":
        output = {k: v for k, v in result.data.items() if k != "cv_text"}
        text = json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    else:
        text = render_report(result.data)

    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"Report saved to {args.output}")
    else:
        print(text)
    print(f"Agent steps (model calls): {result.model_calls}, plus 1 call for the CV match")


if __name__ == "__main__":
    main()

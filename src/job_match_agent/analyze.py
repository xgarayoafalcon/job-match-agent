"""Command line entry point:

python -m job_match_agent.analyze --posting <url | file | text> --cv <cv.pdf>
"""

from __future__ import annotations

import argparse
import json

from job_match_agent.agent import DEFAULT_MAX_STEPS, analyze, build_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a job posting against a CV.")
    parser.add_argument("--posting", required=True, help="URL, text file or posting text")
    parser.add_argument("--cv", required=True, help="Path to the CV (PDF, Markdown or text)")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    result = analyze(args.posting, args.cv, build_agent(max_steps=args.max_steps))
    output = {k: v for k, v in result.data.items() if k != "cv_text"}
    print(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\nAgent steps (model calls): {result.model_calls}")


if __name__ == "__main__":
    main()

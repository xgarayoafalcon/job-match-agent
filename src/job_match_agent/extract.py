"""Command line entry point: python -m job_match_agent.extract <url | file | text>"""

from __future__ import annotations

import argparse
import json

from job_match_agent.llm import get_model_id, litellm_llm
from job_match_agent.tools.job_posting import extract_requirements, load_posting


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a job posting's requirements as JSON.")
    parser.add_argument("source", help="URL, path to a text file, or the posting text")
    parser.add_argument(
        "--model", default=None, help=f"LiteLLM model id (default {get_model_id()})"
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    requirements = extract_requirements(load_posting(args.source), litellm_llm(args.model))
    print(json.dumps(requirements.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

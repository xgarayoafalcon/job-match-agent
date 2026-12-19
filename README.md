# job-match-agent

An AI agent that reads a job posting, compares it with your CV and writes tailored application material.

> Status: work in progress. Built while following the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course).

## What it does

Give it a job posting (URL or text) and your CV. The agent:

1. Extracts the posting's requirements: role, tech stack, years of experience, languages, location.
2. Searches the web for context about the company.
3. Scores how well the CV matches each block of requirements and lists the gaps.
4. Drafts application material tailored to that posting:
   - a **headline** (one line for LinkedIn or the CV),
   - a **summary** (3–4 sentences),
   - a **cover letter** (~250 words).

Every claim in the generated texts must come from the CV: the agent is instructed never to invent experience.

## Stack (100% free)

| Piece | Tool |
| --- | --- |
| Agent framework | [smolagents](https://github.com/huggingface/smolagents) (`CodeAgent`) |
| LLM | Google Gemini API, free tier (no billing account) · Groq free tier as fallback |
| Web search | DuckDuckGo (no API key) |
| UI | Gradio |
| Demo hosting | Hugging Face Spaces, free CPU |
| CI | GitHub Actions |

The model runs behind an API, so the project works on a modest laptop.

## Getting started

```bash
git clone https://github.com/xgarayoafalcon/job-match-agent
cd job-match-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env   # add your free Gemini API key
```

### Extract a job posting's requirements

```bash
python -m job_match_agent.extract examples/ai_engineer_madrid.txt
python -m job_match_agent.extract "https://example.com/some-job-posting"
```

It prints a JSON object with the title, company, location, remote policy, seniority,
minimum years of experience, required and nice-to-have skills, languages, education
and responsibilities. Each run makes one or two model calls.

Use another free model with `MODEL_ID`, e.g. `MODEL_ID=groq/llama-3.3-70b-versatile`.

### Run the agent (posting + CV)

```bash
python -m job_match_agent.analyze --posting examples/ai_engineer_madrid.txt --cv path/to/your_cv.pdf
```

The agent extracts the posting's requirements, reads your CV and searches the web for the
company (at most 2 searches). It stops after `--max-steps` steps (default 8) and prints how
many model calls it made, so you can keep an eye on the free quota.

The result is assembled in code from the tools' outputs: `company_sources` only contains URLs
the search really returned, and when the results don't clearly match the company in the
posting the overview is "Unknown" with `company_confidence: low`. The postings in `examples/`
are fictional, so expect "Unknown" there; use a real posting to see the company research.

### The match report

`analyze` prints a Markdown report: an overall match score, a score per block
(required skills, experience, languages, education, nice-to-have skills), strengths,
gaps and a requirement-by-requirement table with the quote from the CV that backs
each match. Save it with `--output report.md`, or get raw data with `--format json`.

The model only judges each requirement and quotes the CV; the scores are computed in
code, and a quote that does not appear in the CV is discarded, so the report never
credits experience the CV doesn't show. The comparison costs one extra model call.

Calls to Gemini are retried up to 3 times when the free tier is briefly overloaded (503),
and a search that returns nothing doesn't count against the 2-search budget.

### Headline, summary and cover letter

The report ends with a headline, a 3-4 sentence summary and a cover letter (max 300
words) tailored to the posting, written in one more model call:

```bash
python -m job_match_agent.analyze --posting posting.txt --cv cv.pdf --language es --tone friendly
```

`--language` is `en` or `es`; `--tone` is `professional`, `friendly` or `concise`;
`--no-texts` skips them. The writer only gets the requirements the CV really meets (with
the CV quote) and the gaps, under a fixed rule never to claim what the CV doesn't show.
The texts are then checked in code: length limits (retried once if broken), and a warning
in the report whenever a text names a gap without admitting it's one.

### Run the tests

```bash
pytest
```

Tests use a fake model, so they never spend API quota.

## Roadmap

- [x] Repository setup
- [x] Job posting extraction tool (URL/text → structured JSON)
- [x] Agent with tools: read posting, search company, read CV
- [x] CV match scoring and gap report
- [x] Headline, summary and cover letter generation
- [ ] Gradio app + Hugging Face Space demo
- [x] Tests with a mocked model + CI

## License

MIT

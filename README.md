# job-match-agent

An AI agent that reads a job posting, compares it with your CV and writes tailored application material.

**[Try the live demo](https://job-match-agent-lhl3mse8mw77fny43fz6jh.streamlit.app/)** (bring your own free Gemini API key).

> Status: work in progress. Built while following the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course).

![Demo: paste a posting, upload a CV, get the match report and tailored texts](docs/demo.gif)

## Architecture

```mermaid
flowchart LR
    U["Posting (text or URL) + CV<br/>CLI · Gradio · Streamlit"] --> L["Load posting<br/>LinkedIn links → public job page"]
    L --> A
    subgraph A["smolagents CodeAgent (Gemini via LiteLLM)"]
        direction TB
        T1["extract_job_requirements<br/>LLM → validated JSON"]
        T2["read_cv<br/>PDF / Markdown / text"]
        T3["web_search<br/>Bing via ddgs · max 2 searches"]
    end
    A --> C["Company overview<br/>only URLs the search returned"]
    A --> M["CV match · 1 LLM call<br/>evidence must be quoted from the CV<br/>scores computed in code"]
    M --> W["Headline · summary · cover letter · 1 LLM call<br/>length checks + gap warnings"]
    C --> R["Markdown report"]
    M --> R
    W --> R
```

The agent only decides how to gather information (posting, CV, company research). Everything
that must be reliable runs in plain code around it: the scores, the check that every match is
backed by a quote from the CV, the filter that keeps only real search URLs, and the length and
honesty checks on the generated texts. Each run makes about 8 model calls on Gemini's free tier,
and the tests use fake models, so CI never spends quota.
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

### Web demo (Gradio)

```bash
python app.py   # opens http://127.0.0.1:7860
```

Paste a posting (text or URL), upload a CV (PDF, Markdown or text) and get the same report
in the browser, with a download button. **Each visitor pastes their own free Gemini key**:
it is passed only to that request's model calls, never stored, put in the environment or
logged, and error messages never echo it. The agent's log is turned off in the app, so CVs
don't end up in the server logs, and uploaded files are deleted after an hour.

On your own PC the key field is optional: if .env has `GEMINI_API_KEY`, the app uses it
(the key stays on the server side and never reaches the browser). On a Hugging Face Space
(detected by `SPACE_ID`) the .env/environment key is never used.

#### Publish it for free on Streamlit Community Cloud

Hugging Face now asks for a paid plan to create Gradio Spaces on new accounts, so the public
demo runs on [Streamlit Community Cloud](https://share.streamlit.io) instead: free, no card,
you sign in with GitHub. `demo/streamlit_app.py` is the same agent and report with a
Streamlit UI, and `demo/requirements.txt` holds its dependencies.

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. **Create app** → deploy from this repository, branch `main`, main file
   `demo/streamlit_app.py`. In the advanced settings pick Python 3.12.
3. Add **no secrets**: the Streamlit app never reads a key from the environment, `.env` or
   Streamlit secrets, so every visitor must paste their own key.

It redeploys by itself on every push to `main`. Run it locally with
`streamlit run demo/streamlit_app.py`.

The workflow `.github/workflows/deploy-space.yml` can still publish the Gradio app to a
Hugging Face Space (if your account can create one): add the secret `HF_TOKEN` and the
variable `HF_SPACE` to the repository. Without them it is skipped.
### Run the tests

```bash
pytest
```

Tests use a fake model, so they never spend API quota.

## Roadmap

- [x] Public demo on Streamlit Community Cloud

- [x] Repository setup
- [x] Job posting extraction tool (URL/text → structured JSON)
- [x] Agent with tools: read posting, search company, read CV
- [x] CV match scoring and gap report
- [x] Headline, summary and cover letter generation
- [x] Gradio app + Hugging Face Space demo
- [x] Tests with a mocked model + CI

## License

MIT

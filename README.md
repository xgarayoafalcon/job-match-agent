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
cp .env.example .env   # add your free Gemini API key
```

## Roadmap

- [x] Repository setup
- [ ] Job posting extraction tool (URL/text → structured JSON)
- [ ] Agent with tools: read posting, search company, read CV
- [ ] CV match scoring and gap report
- [ ] Headline, summary and cover letter generation
- [ ] Gradio app + Hugging Face Space demo
- [ ] Tests with a mocked model + CI

## License

MIT

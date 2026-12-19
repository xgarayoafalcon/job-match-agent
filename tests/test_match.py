import json

from job_match_agent.match import build_items, evidence_in_cv, match_cv
from job_match_agent.report import render_report
from job_match_agent.tools.company_search import BUDGET_EXHAUSTED, CompanySearchTool

REQUIREMENTS = {
    "title": "AI Engineer",
    "company": "Nimbo Analytics",
    "location": "Madrid, Spain",
    "min_years_experience": 2,
    "required_skills": ["Python", "RAG", "Kubernetes"],
    "nice_to_have_skills": ["LangGraph"],
    "languages": ["English (B2)"],
    "education": "Degree in Computer Science",
    "responsibilities": ["Ship LLM features"],
}
CV = """Alex Doe - Backend developer
2022-2025: APIs with Python and FastAPI.
Built a RAG chatbot over internal docs.
English C1. BSc in Computer Engineering."""


def answer(*items):
    return json.dumps(
        {"items": [dict(zip(("id", "status", "evidence"), i, strict=True)) for i in items]}
    )


def test_build_items_covers_every_block():
    items = build_items(REQUIREMENTS)
    assert [i.block for i in items] == [
        "required_skills",
        "required_skills",
        "required_skills",
        "experience",
        "languages",
        "education",
        "nice_to_have_skills",
    ]
    assert items[3].requirement.startswith("At least 2 years")


def test_scores_are_computed_from_verified_evidence():
    llm_answer = answer(
        ("r1", "met", "APIs with Python"),
        ("r2", "met", "RAG chatbot"),
        ("r3", "met", "5 years of Kubernetes"),  # invented: not in the CV
        ("r4", "partial", "2022-2025"),
        ("r5", "met", "English C1"),
        ("r6", "partial", "BSc in Computer Engineering"),
        ("r7", "missing", None),
    )
    prompts = []
    report = match_cv(REQUIREMENTS, CV, lambda p: prompts.append(p) or llm_answer)

    by_id = {i.id: i for i in report.items}
    assert by_id["r3"].status == "missing"  # the invented quote was rejected
    assert by_id["r3"].evidence is None
    blocks = {b.block: b.score for b in report.blocks}
    assert blocks == {
        "required_skills": 67,
        "experience": 50,
        "languages": 100,
        "education": 50,
        "nice_to_have_skills": 0,
    }
    # 0.5*67 + 0.2*50 + 0.1*100 + 0.1*50 + 0.1*0
    assert report.overall_score == 58
    assert any("Kubernetes" in g for g in report.gaps)
    assert any("LangGraph (nice to have)" in g for g in report.gaps)
    assert len(prompts) == 1
    assert "r3 [Required skills]: Kubernetes" in prompts[0]


def test_bad_json_twice_means_everything_missing():
    report = match_cv(REQUIREMENTS, CV, lambda p: "not json")
    assert report.overall_score == 0
    assert all(i.status == "missing" for i in report.items)


def test_evidence_match_ignores_case_and_spacing():
    assert evidence_in_cv("rag   CHATBOT", CV)
    assert not evidence_in_cv("", CV)
    assert not evidence_in_cv("Kubernetes", CV)


def test_report_renders_scores_gaps_and_company():
    report = match_cv(REQUIREMENTS, CV, lambda p: answer(("r1", "met", "Python")))
    data = {
        "requirements": REQUIREMENTS,
        "match": report.to_dict(),
        "company_overview": "Unknown: no reliable information found about this company.",
        "company_sources": [],
    }
    md = render_report(data)
    assert md.startswith("# AI Engineer at Nimbo Analytics")
    assert f"## Match: {report.overall_score}%" in md
    assert "| Required skills | 33% | 1 | 0 | 2 |" in md
    assert "“Python”" in md
    assert "## Gaps" in md and "Kubernetes (not in the CV)" in md
    assert "Unknown: no reliable" in md


def test_empty_searches_do_not_use_the_budget():
    queries = []

    def search(query, max_results):
        queries.append(query)
        if query.startswith("empty"):
            raise RuntimeError("No results found.")
        return [{"title": "Nimbo", "href": "https://nimbo.example", "body": ""}]

    tool = CompanySearchTool(search_fn=search, max_searches=2)
    assert "not counted" in tool.forward("empty 1")
    assert "https://nimbo.example" in tool.forward("ok 1")
    assert "not counted" in tool.forward("empty 2")
    # Two empty searches used the free retries; real searches still have budget left.
    assert tool.calls == 1
    assert tool.forward("empty 3") == BUDGET_EXHAUSTED
    assert queries == ["empty 1", "ok 1", "empty 2"]

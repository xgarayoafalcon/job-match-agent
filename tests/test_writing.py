import json

import pytest

from job_match_agent.report import render_report
from job_match_agent.writing import (
    build_prompt,
    check_texts,
    gap_warnings,
    word_count,
    write_application,
)

REQUIREMENTS = {"title": "AI Engineer", "company": "Nimbo Analytics", "required_skills": ["Python"]}
CV = "Alex Doe. Backend developer. Python, FastAPI and a RAG chatbot. English C1."
MATCH = {
    "items": [
        {"requirement": "Python", "status": "met", "evidence": "Python"},
        {"requirement": "RAG", "status": "met", "evidence": "RAG chatbot"},
        {"requirement": "Kubernetes", "status": "missing", "evidence": None},
        {"requirement": "LangGraph", "status": "missing", "evidence": None},
    ]
}
GOOD = {
    "headline": "Backend developer building RAG apps with Python",
    "summary": "Backend developer with Python and FastAPI. Built a RAG chatbot. English C1.",
    "cover_letter": "Dear Nimbo Analytics team,\n\nI build Python backends and a RAG chatbot.\n\n"
    "Best regards,\nAlex",
}


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def test_prompt_has_rule_evidence_gaps_language_and_tone():
    prompt = build_prompt(REQUIREMENTS, MATCH, CV, "Unknown", language="es", tone="friendly")
    assert "Never invent" in prompt
    assert "RAG: “RAG chatbot”" in prompt
    assert "- Kubernetes" in prompt.split("GAPS (not shown")[1]
    assert "Write in Spanish" in prompt and "warm" in prompt
    assert "Don't describe the company" in prompt  # unknown overview isn't passed on


def test_writes_texts_in_one_call():
    llm = FakeLLM(json.dumps(GOOD))
    texts = write_application(REQUIREMENTS, MATCH, CV, llm)
    assert texts.headline == GOOD["headline"]
    assert texts.warnings == []
    assert len(llm.prompts) == 1


def test_too_long_cover_letter_is_retried_with_the_problem():
    long_letter = dict(GOOD, cover_letter="word " * 400)
    llm = FakeLLM(json.dumps(long_letter), json.dumps(GOOD))
    texts = write_application(REQUIREMENTS, MATCH, CV, llm)
    assert "400 words" in llm.prompts[1]
    assert word_count(texts.cover_letter) <= 300
    assert texts.warnings == []


def test_problem_left_after_retry_becomes_a_warning():
    long_letter = dict(GOOD, cover_letter="word " * 400)
    llm = FakeLLM(json.dumps(long_letter), json.dumps(long_letter))
    texts = write_application(REQUIREMENTS, MATCH, CV, llm)
    assert any("400 words" in w for w in texts.warnings)


def test_mentioning_a_gap_raises_a_warning():
    claims = dict(GOOD, summary="Expert in Kubernetes and Python.")
    warnings = gap_warnings(claims, MATCH, CV)
    assert len(warnings) == 1 and "Kubernetes" in warnings[0] and "summary" in warnings[0]
    assert gap_warnings(GOOD, MATCH, CV) == []


def test_admitting_a_gap_is_not_a_warning():
    honest = dict(
        GOOD,
        cover_letter="I build Python APIs.\n\nI have not used Kubernetes yet and I'm keen to "
        "learn it. Aunque no tengo experiencia en LangGraph, aprendo rápido.",
    )
    assert gap_warnings(honest, MATCH, CV) == []


def test_length_checks():
    assert check_texts(GOOD) == []
    bad = {"headline": "x" * 300, "summary": "One. Two. Three. Four. Five.", "cover_letter": ""}
    assert len(check_texts(bad)) == 3


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError):
        write_application(REQUIREMENTS, MATCH, CV, FakeLLM(), language="fr")
    with pytest.raises(ValueError):
        write_application(REQUIREMENTS, MATCH, CV, FakeLLM(), tone="funny")


def test_report_shows_texts_and_warnings():
    texts = write_application(
        REQUIREMENTS, MATCH, CV, FakeLLM(json.dumps(dict(GOOD, headline="Kubernetes pro")))
    )
    md = render_report({"requirements": REQUIREMENTS, "application": texts.to_dict()})
    assert "## Application material" in md
    assert "### Cover letter" in md and "Dear Nimbo Analytics team" in md
    assert "⚠️" in md and "Kubernetes" in md

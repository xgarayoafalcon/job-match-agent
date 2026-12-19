"""Render the analysis as a Markdown report."""

from __future__ import annotations

from typing import Any

STATUS_ICONS = {"met": "✅", "partial": "🟡", "missing": "❌"}


def _cell(text: Any) -> str:
    return str(text or "").replace("|", "\\|").replace("\n", " ")


def render_report(data: dict[str, Any]) -> str:
    req = data.get("requirements") or {}
    match = data.get("match") or {}
    title = req.get("title") or "Job posting"
    company = req.get("company")
    lines = [f"# {title}" + (f" at {company}" if company else ""), ""]

    years = req.get("min_years_experience")
    facts = [
        ("Location", req.get("location")),
        ("Remote policy", req.get("remote_policy")),
        ("Seniority", req.get("seniority")),
        ("Minimum experience", f"{years} years" if years else None),
    ]
    lines += [f"- **{label}:** {value}" for label, value in facts if value]
    lines.append("")

    if match:
        lines += [f"## Match: {match.get('overall_score', 0)}%", ""]
        lines += ["| Block | Score | Met | Partial | Missing |", "| --- | --- | --- | --- | --- |"]
        for b in match.get("blocks") or []:
            lines.append(
                f"| {b['label']} | {b['score']}% | {b['met']} | {b['partial']} | {b['missing']} |"
            )
        lines.append("")

        lines += ["## Strengths", ""]
        lines += [f"- {s}" for s in match.get("strengths") or []] or ["- None found in the CV."]
        lines.append("")

        lines += ["## Gaps", ""]
        lines += [f"- {g}" for g in match.get("gaps") or []] or ["- No gaps found."]
        lines.append("")

        lines += [
            "## Requirement by requirement",
            "",
            "| Requirement | Status | Evidence from the CV |",
            "| --- | --- | --- |",
        ]
        for item in match.get("items") or []:
            icon = STATUS_ICONS.get(item["status"], "")
            evidence = f"“{item['evidence']}”" if item.get("evidence") else item.get("note") or ""
            lines.append(f"| {_cell(item['requirement'])} | {icon} | {_cell(evidence)} |")
        lines.append("")

    app = data.get("application")
    if app:
        lines += ["## Application material", ""]
        for warning in app.get("warnings") or []:
            lines.append(f"> ⚠️ {warning}")
        if app.get("warnings"):
            lines.append("")
        lines += ["### Headline", "", app.get("headline") or "", ""]
        lines += ["### Summary", "", app.get("summary") or "", ""]
        lines += ["### Cover letter", "", app.get("cover_letter") or "", ""]

    lines += ["## About the company", "", data.get("company_overview") or "Unknown.", ""]
    sources = data.get("company_sources") or []
    if sources:
        lines += ["Sources:", ""] + [f"- {url}" for url in sources] + [""]

    responsibilities = req.get("responsibilities") or []
    if responsibilities:
        lines += ["## Responsibilities in the posting", ""]
        lines += [f"- {r}" for r in responsibilities] + [""]

    return "\n".join(lines).rstrip() + "\n"

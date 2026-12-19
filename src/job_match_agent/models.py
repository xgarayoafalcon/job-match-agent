"""Data structures shared by the agent's tools."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _as_list(value: Any) -> list[str]:
    """Normalise an LLM value into a clean list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [part for part in value.replace(";", ",").split(",")]
    if not isinstance(value, (list, tuple)):
        value = [value]
    cleaned = []
    for item in value:
        text = str(item).strip()
        if text and text.lower() not in {"none", "null", "n/a"} and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    return int(digits) if digits else None


@dataclass
class JobRequirements:
    """Structured view of a job posting."""

    title: str | None = None
    company: str | None = None
    location: str | None = None
    remote_policy: str | None = None
    seniority: str | None = None
    min_years_experience: int | None = None
    required_skills: list[str] = field(default_factory=list)
    nice_to_have_skills: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    education: str | None = None
    responsibilities: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobRequirements:
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object, got {type(data).__name__}")
        return cls(
            title=_as_optional_str(data.get("title")),
            company=_as_optional_str(data.get("company")),
            location=_as_optional_str(data.get("location")),
            remote_policy=_as_optional_str(data.get("remote_policy")),
            seniority=_as_optional_str(data.get("seniority")),
            min_years_experience=_as_optional_int(data.get("min_years_experience")),
            required_skills=_as_list(data.get("required_skills")),
            nice_to_have_skills=_as_list(data.get("nice_to_have_skills")),
            languages=_as_list(data.get("languages")),
            education=_as_optional_str(data.get("education")),
            responsibilities=_as_list(data.get("responsibilities")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

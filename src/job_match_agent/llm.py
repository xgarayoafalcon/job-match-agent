"""Thin LLM wrapper.

Tools receive the model as a plain ``Callable[[str], str]`` so tests can pass a
fake function and never spend real API quota.
"""

from __future__ import annotations

import os
from collections.abc import Callable

LLM = Callable[[str], str]

# Gemini free tier (no billing account needed). Override with MODEL_ID,
# e.g. MODEL_ID=groq/llama-3.3-70b-versatile to use Groq's free tier instead.
DEFAULT_MODEL_ID = "gemini/gemini-3.5-flash-lite"


def get_model_id() -> str:
    return os.getenv("MODEL_ID", DEFAULT_MODEL_ID)


def litellm_llm(model_id: str | None = None, temperature: float | None = None) -> LLM:
    """Return a callable that sends one prompt to the model through LiteLLM.

    ``temperature`` is only sent when given: recent Gemini models reject it, and
    ``drop_params`` makes LiteLLM skip any parameter a provider doesn't support.
    """
    import litellm  # imported lazily: tests don't need it

    resolved = model_id or get_model_id()
    extra = {} if temperature is None else {"temperature": temperature}

    def call(prompt: str) -> str:
        response = litellm.completion(
            model=resolved,
            messages=[{"role": "user", "content": prompt}],
            drop_params=True,
            **extra,
        )
        return response.choices[0].message.content or ""

    return call

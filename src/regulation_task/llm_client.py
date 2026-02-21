from __future__ import annotations

import json
from typing import Iterable

from openai import OpenAI, RateLimitError


class LLMQuotaError(RuntimeError):
    """Raised when OpenAI quota is exhausted and LLM calls cannot continue."""


def _is_insufficient_quota_error(exc: RateLimitError) -> bool:
    text = str(exc).lower()
    return "insufficient_quota" in text or "exceeded your current quota" in text


class LLMClient:
    def __init__(self, api_key: str, model: str, embedding_model: str) -> None:
        self.model = model
        self.embedding_model = embedding_model
        self.client = OpenAI(api_key=api_key)

    def json_completion(self, system_prompt: str, user_prompt: str) -> dict:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except RateLimitError as exc:
            if _is_insufficient_quota_error(exc):
                raise LLMQuotaError(
                    "OpenAI quota exceeded during JSON completion request."
                ) from exc
            raise
        content = response.choices[0].message.content or "{}"
        return json.loads(content)

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        payload = list(texts)
        if not payload:
            return []
        try:
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=payload,
            )
        except RateLimitError as exc:
            if _is_insufficient_quota_error(exc):
                raise LLMQuotaError(
                    "OpenAI quota exceeded during embedding request."
                ) from exc
            raise
        return [item.embedding for item in response.data]

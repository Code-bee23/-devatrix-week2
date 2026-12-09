"""Groq API client wrapper for grounded RAG answer generation."""

from __future__ import annotations

import logging
from typing import Any, Optional

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    Groq,
    GroqError,
    RateLimitError,
)

from src.citations import LLMGenerationResult, parse_llm_json_response
from src.config import AppConfig, ConfigurationError, load_config
from src.prompts import STRICT_SYSTEM_PROMPT, build_rag_user_prompt
from src.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class LLMGenerationError(RuntimeError):
    """Raised when Groq answer generation fails or returns unusable output."""


class GroqLLMClient:
    """Wrapper around the official Groq Python SDK with timeout and error handling."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.config = config or load_config(require_api_key=False)
        self._client = client

    def _get_client(self) -> Any:
        """Lazily initialize the Groq SDK client using GROQ_API_KEY from config."""
        if self._client is None:
            if not self.config.groq_api_key:
                raise ConfigurationError(
                    "GROQ_API_KEY is missing. Copy .env.example to .env and add your Groq API key."
                )
            self._client = Groq(
                api_key=self.config.groq_api_key,
                timeout=float(self.config.llm_timeout_seconds),
            )
        return self._client

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> LLMGenerationResult:
        """Generate a structured JSON answer grounded strictly in retrieved_chunks."""
        if not retrieved_chunks:
            raise ValueError("retrieved_chunks must be non-empty before calling Groq.")

        client = self._get_client()
        user_prompt = build_rag_user_prompt(question=question, retrieved_chunks=retrieved_chunks)
        messages = [
            {"role": "system", "content": STRICT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            completion = client.chat.completions.create(
                model=self.config.groq_model,
                messages=messages,
                temperature=self.config.llm_temperature,
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
        except APITimeoutError as exc:
            logger.error("Groq request timed out: %s", exc)
            raise LLMGenerationError("The language model request timed out. Please try again.") from exc
        except RateLimitError as exc:
            logger.warning("Groq rate limit exceeded: %s", exc)
            raise LLMGenerationError("Groq API rate limit reached. Please wait a moment and retry.") from exc
        except APIConnectionError as exc:
            logger.error("Groq network connection error: %s", exc)
            raise LLMGenerationError("Could not connect to Groq API. Check your internet connection.") from exc
        except APIStatusError as exc:
            logger.error("Groq API status error (%s): %s", exc.status_code, exc.message)
            raise LLMGenerationError(
                f"Groq API returned status {exc.status_code}: {exc.message}"
            ) from exc
        except GroqError as exc:
            logger.error("Groq SDK error: %s", exc)
            raise LLMGenerationError(f"Groq API error: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            logger.error("Unexpected LLM error: %s", exc)
            raise LLMGenerationError(f"Unexpected error calling Groq: {exc}") from exc

        raw_content = ""
        if getattr(completion, "choices", None):
            message = completion.choices[0].message
            raw_content = getattr(message, "content", "") or ""

        try:
            return parse_llm_json_response(raw_content)
        except ValueError as exc:
            logger.warning("Invalid JSON from Groq: %s", exc)
            raise LLMGenerationError(f"Model returned malformed output: {exc}") from exc

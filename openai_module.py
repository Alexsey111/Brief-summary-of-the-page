from __future__ import annotations

import logging
import os
import re
from typing import Final

import openai
from dotenv import load_dotenv
from openai import OpenAI

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL: Final[str] = "gpt-4o"
OPENAI_TIMEOUT_SECONDS: Final[float] = 30.0
OPENAI_MAX_RETRIES: Final[int] = 3
SYSTEM_PROMPT: Final[str] = (
    "Ты аналитик. Сформулируй суть текста в 3-5 предложениях. "
    "Отвечай только на русском языке. "
    "Если исходный текст на другом языке, сначала мысленно переведи его на русский, затем кратко перескажи. "
    "Передай только ключевые мысли, без воды, без повторов и без списков. "
    "Максимум 5 предложений."
)


class SummarizationError(Exception):
    """Raised when text summarization fails."""


def build_openai_client() -> OpenAI:
    """
    Create an OpenAI client from environment variables.

    Returns:
        Configured OpenAI client.

    Raises:
        SummarizationError: If API key is missing.
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise SummarizationError(
            "OPENAI_API_KEY is not set. Please provide it via environment variable or .env file."
        )

    return OpenAI(
        api_key=api_key,
        timeout=OPENAI_TIMEOUT_SECONDS,
        max_retries=OPENAI_MAX_RETRIES,
    )


def normalize_summary(text: str) -> str:
    """
    Clean model output and normalize whitespace.

    Args:
        text: Raw model output.

    Returns:
        Cleaned summary string.
    """
    return re.sub(r"\s+", " ", text).strip()


def limit_sentences(text: str, max_sentences: int = 5) -> str:
    """
    Enforce a hard upper bound on the number of sentences.

    Args:
        text: Summary text.
        max_sentences: Maximum allowed number of sentences.

    Returns:
        Summary limited to the first max_sentences sentences.
    """
    sentences = re.split(r"(?<=[.!?…])\s+", text.strip())
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]

    if not sentences:
        return ""

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    return " ".join(sentences[:max_sentences])


def summarize_text(text: str, model: str = DEFAULT_MODEL) -> str:
    """
    Send extracted page text to OpenAI and return a short summary.

    Args:
        text: Cleaned page text.
        model: OpenAI model name.

    Returns:
        Final summary with no more than 5 sentences.

    Raises:
        SummarizationError: If API call fails or summary is empty.
    """
    if not text or not text.strip():
        raise SummarizationError("Cannot summarize empty text.")

    client = build_openai_client()
    user_input = (
        "Ниже текст веб-страницы. "
        "Сформулируй его суть кратко и понятно на русском языке.\n\n"
        f"{text}"
    )

    try:
        response = client.responses.create(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=user_input,
        )

        summary = normalize_summary(response.output_text)
        summary = limit_sentences(summary, max_sentences=5)

        if not summary:
            raise SummarizationError("The model returned an empty summary.")

        return summary

    except openai.RateLimitError as exc:
        LOGGER.error("OpenAI rate limit error: %s", exc)
        raise SummarizationError("OpenAI API rate limit exceeded. Please try again later.") from exc

    except openai.APIConnectionError as exc:
        LOGGER.error("OpenAI connection error: %s", exc)
        raise SummarizationError("Failed to connect to OpenAI API.") from exc

    except openai.APIStatusError as exc:
        LOGGER.error(
            "OpenAI API status error. status_code=%s request_id=%s",
            exc.status_code,
            getattr(exc, "request_id", None),
        )
        raise SummarizationError(
            f"OpenAI API returned an error status: {exc.status_code}."
        ) from exc

    except openai.APIError as exc:
        LOGGER.error("OpenAI API error: %s", exc)
        raise SummarizationError("Unexpected OpenAI API error.") from exc

    except Exception as exc:
        LOGGER.exception("Unexpected summarization error.")
        raise SummarizationError("Unexpected summarization error.") from exc

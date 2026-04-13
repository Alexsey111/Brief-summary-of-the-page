from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from typing import Final
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential

from openai_module import SummarizationError, summarize_text

LOGGER = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS: Final[int] = 15
DEFAULT_MAX_INPUT_CHARS: Final[int] = 12_000
MIN_EXTRACTED_TEXT_CHARS: Final[int] = 80
USER_AGENT: Final[str] = "PageSummarizer/1.0 (+educational-project)"
REMOVABLE_TAGS: Final[tuple[str, ...]] = (
    "script",
    "style",
    "noscript",
    "header",
    "footer",
    "nav",
    "aside",
    "form",
    "svg",
    "canvas",
    "iframe",
)


class PageSummarizerError(Exception):
    """Base exception for page summarizer errors."""


class InvalidURLError(PageSummarizerError):
    """Raised when the provided URL is invalid."""


class FetchPageError(PageSummarizerError):
    """Raised when page fetching fails."""


class ContentExtractionError(PageSummarizerError):
    """Raised when meaningful content cannot be extracted."""


def setup_logging() -> None:
    """Configure basic console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def validate_url(url: str) -> None:
    """
    Validate that a URL is non-empty and uses HTTP/HTTPS.

    Args:
        url: Input URL from CLI.

    Raises:
        InvalidURLError: If the URL is empty or malformed.
    """
    if not url or not url.strip():
        raise InvalidURLError("URL is empty.")

    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise InvalidURLError("URL must start with http:// or https:// and contain a valid host.")


def _is_retryable_request_error(exception: BaseException) -> bool:
    """
    Decide whether a requests exception should be retried.

    Retries are used only for clearly temporary failures:
    - connection issues
    - timeouts
    - HTTP 408 / 429
    - HTTP 5xx

    Args:
        exception: Raised exception.

    Returns:
        True if the request should be retried, otherwise False.
    """
    if isinstance(exception, (requests.ConnectionError, requests.Timeout)):
        return True

    if isinstance(exception, requests.HTTPError) and exception.response is not None:
        status_code = exception.response.status_code
        return status_code in {408, 429} or status_code >= 500

    return False


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception(_is_retryable_request_error),
    before_sleep=before_sleep_log(LOGGER, logging.WARNING),
)
def fetch_html(url: str, timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS) -> str:
    """
    Download HTML from a web page.

    Args:
        url: Page URL.
        timeout_seconds: Request timeout.

    Returns:
        Raw HTML string.

    Raises:
        requests.RequestException: For retryable network/HTTP failures.
        FetchPageError: For non-HTML or empty responses.
    """
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(url, headers=headers, timeout=timeout_seconds)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if "html" not in content_type:
        raise FetchPageError(
            f"URL does not appear to be an HTML page. Content-Type: {content_type or 'unknown'}"
        )

    html = response.text.strip()
    if not html:
        raise FetchPageError("Received an empty HTML response.")

    return html


def clean_text(text: str) -> str:
    """
    Normalize whitespace in extracted text.

    Args:
        text: Raw text.

    Returns:
        Cleaned text with collapsed whitespace.
    """
    return re.sub(r"\s+", " ", text).strip()


def extract_main_text(html: str) -> str:
    """
    Extract the most meaningful text block from HTML.

    The approach is intentionally simple:
    - remove noisy tags
    - collect text from article/main/body
    - choose the longest candidate

    Args:
        html: Raw HTML string.

    Returns:
        Cleaned main text.

    Raises:
        ContentExtractionError: If meaningful content cannot be extracted.
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception as exc:
        LOGGER.exception("Failed to parse HTML.")
        raise ContentExtractionError("Failed to parse HTML content.") from exc

    for tag in soup.find_all(REMOVABLE_TAGS):
        tag.decompose()

    candidate_nodes = []
    for tag_name in ("article", "main", "body"):
        candidate_nodes.extend(soup.find_all(tag_name))

    candidate_texts = [
        clean_text(node.get_text(separator=" ", strip=True))
        for node in candidate_nodes
    ]
    candidate_texts = [text for text in candidate_texts if text]

    best_text = max(candidate_texts, key=len, default="")
    if len(best_text) < MIN_EXTRACTED_TEXT_CHARS:
        raise ContentExtractionError("Could not extract enough meaningful text from the page.")

    return best_text


def truncate_text(text: str, max_chars: int = DEFAULT_MAX_INPUT_CHARS) -> str:
    """
    Truncate long text before sending it to the model.

    Args:
        text: Extracted page text.
        max_chars: Maximum characters allowed.

    Returns:
        Original or truncated text.
    """
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars].rsplit(" ", 1)[0].strip()
    return truncated or text[:max_chars].strip()


def summarize_page(url: str, model: str) -> str:
    """
    Full pipeline: validate URL -> fetch HTML -> extract text -> truncate -> summarize.

    Args:
        url: Page URL.
        model: OpenAI model name.

    Returns:
        Final summary string.

    Raises:
        PageSummarizerError: For validation/fetch/extraction failures.
        SummarizationError: For LLM/OpenAI failures.
    """
    validate_url(url)

    try:
        html = fetch_html(url)
    except FetchPageError:
        raise
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        raise FetchPageError(f"Failed to load page. HTTP status: {status_code}.") from exc
    except requests.RequestException as exc:
        raise FetchPageError("Failed to load page due to a network error.") from exc

    page_text = extract_main_text(html)
    limited_text = truncate_text(page_text)

    LOGGER.info("Extracted %s characters from page.", len(page_text))
    if len(page_text) != len(limited_text):
        LOGGER.info("Text was truncated to %s characters before summarization.", len(limited_text))

    return summarize_text(limited_text, model=model)


def build_parser() -> argparse.ArgumentParser:
    """
    Build CLI argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(description="Summarize a web page from a URL.")
    parser.add_argument("url", help="URL of the page to summarize.")
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-4o"),
        help="OpenAI model name. Default: OPENAI_MODEL env var or gpt-4o.",
    )
    return parser


def main() -> int:
    """CLI entrypoint."""
    load_dotenv()
    setup_logging()
    parser = build_parser()
    args = parser.parse_args()

    try:
        summary = summarize_page(url=args.url, model=args.model)
        print(summary)
        return 0
    except (InvalidURLError, FetchPageError, ContentExtractionError, SummarizationError) as exc:
        LOGGER.error("%s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        LOGGER.exception("Unexpected fatal error.")
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
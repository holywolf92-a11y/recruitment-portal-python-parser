"""Resilient wrapper around OpenAI chat completions.

The CV parser hits OpenAI for text extraction, document classification and
vision parsing. Two distinct 429s can come back:

  * rate_limit_exceeded  — transient; the right response is backoff + retry.
  * insufficient_quota    — a billing problem; retrying cannot help, so we fail
    credit_balance_exhausted  fast with a clear, actionable message instead of
                            burning retries and time.

This helper retries transient 429s / timeouts / connection errors / 5xx with
exponential backoff + jitter (honoring Retry-After when present), and raises
``OpenAIQuotaExhausted`` immediately when the credit is finished.

When OpenAI cannot answer and a Claude key is set, Claude answers instead
(see claude_backup.py).
"""
from __future__ import annotations

import logging
import random
import time

import openai

from claude_backup import claude_chat_completion, claude_first, claude_ready

logger = logging.getLogger("openai_retry")

# Transient error classes that are always safe to retry.
_RETRYABLE = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


class OpenAIQuotaExhausted(RuntimeError):
    """OpenAI has no credit left — needs credits / a higher tier."""


_QUOTA_CODES = ("insufficient_quota", "credit_balance_exhausted")


def _is_quota_error(e: Exception) -> bool:
    """True when a 429 is about credit (billing) rather than a rate limit."""
    body = getattr(e, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    details = [getattr(e, "code", None), getattr(e, "type", None), getattr(e, "message", None), e]
    if isinstance(err, dict):
        details += [err.get("code"), err.get("type")]
    text = " ".join(str(d) for d in details if d).lower()
    return any(code in text for code in _QUOTA_CODES) or "exceeded your current quota" in text


def _sleep_seconds(e: Exception, attempt: int, base_delay: float) -> float:
    """Retry-After header if the server sent one, else exponential backoff + jitter."""
    resp = getattr(e, "response", None)
    if resp is not None:
        try:
            ra = resp.headers.get("retry-after")
            if ra:
                return min(float(ra), 30.0) + random.uniform(0, 0.5)
        except Exception:
            pass
    return min(base_delay * (2 ** (attempt - 1)), 30.0) + random.uniform(0, 1.0)


def chat_completion_with_retry(*, client=None, max_attempts: int = 5, base_delay: float = 2.0, **kwargs):
    """One answer from OpenAI or, when it cannot give one, from Claude.

    Arguments as in ``_openai_with_retry``. Without a Claude key this is OpenAI only.
    """
    if claude_first():
        try:
            return claude_chat_completion(kwargs["messages"])
        except Exception as e:
            logger.error("[openai_retry] Claude could not answer, asking OpenAI: %s", e)
        return _openai_with_retry(client=client, max_attempts=max_attempts, base_delay=base_delay, **kwargs)

    try:
        return _openai_with_retry(client=client, max_attempts=max_attempts, base_delay=base_delay, **kwargs)
    except openai.BadRequestError:
        raise  # the request itself is wrong, so it would fail at Claude as well
    except (openai.OpenAIError, OpenAIQuotaExhausted) as e:
        if not claude_ready():
            raise
        logger.warning("[openai_retry] OpenAI could not answer (%s), asking Claude", type(e).__name__)
        try:
            return claude_chat_completion(kwargs["messages"])
        except Exception as claude_error:
            logger.error("[openai_retry] Claude could not answer either: %s", claude_error)
            raise e


def _openai_with_retry(*, client, max_attempts: int, base_delay: float, **kwargs):
    """Call chat.completions.create with retry/backoff.

    Pass ``client=`` to use an explicit OpenAI() instance; omit it to use the
    module-level default client. All other kwargs are forwarded verbatim
    (model, messages, temperature, ...).
    """
    caller = client if client is not None else openai
    label = kwargs.get("model", "openai")
    attempt = 0
    while True:
        try:
            return caller.chat.completions.create(**kwargs)
        except openai.RateLimitError as e:
            if _is_quota_error(e):
                logger.error("[openai_retry] no credit left on %s — not retrying", label)
                raise OpenAIQuotaExhausted(
                    "OpenAI quota exhausted (no credit left): add credits or raise the "
                    "account tier — retrying cannot help."
                ) from e
            attempt += 1
            if attempt >= max_attempts:
                logger.error("[openai_retry] 429 rate limit on %s — giving up after %d attempts", label, attempt)
                raise
            delay = _sleep_seconds(e, attempt, base_delay)
            logger.warning("[openai_retry] 429 rate limit on %s; retry %d/%d in %.1fs", label, attempt, max_attempts - 1, delay)
            time.sleep(delay)
        except _RETRYABLE as e:
            attempt += 1
            # OpenAI looks down: with a backup there is no reason to wait for all the attempts.
            if attempt >= (min(max_attempts, 2) if claude_ready() else max_attempts):
                logger.error("[openai_retry] %s on %s — giving up after %d attempts", type(e).__name__, label, attempt)
                raise
            delay = _sleep_seconds(e, attempt, base_delay)
            logger.warning("[openai_retry] %s on %s; retry %d/%d in %.1fs", type(e).__name__, label, attempt, max_attempts - 1, delay)
            time.sleep(delay)

"""Claude Sonnet 5.5 stands in when OpenAI cannot answer (no credit, bad key, or down).

Used by openai_retry only. It takes the same messages as an OpenAI chat completion and returns
the same shape (``response.choices[0].message.content``), so the callers stay as they are.

ANTHROPIC_API_KEY   turns the backup on; without it nothing changes.
CLAUDE_FIRST=true   asks Claude first and keeps OpenAI as the backup.
"""
from __future__ import annotations

import base64
import io
import logging
import os
from types import SimpleNamespace

import anthropic
from PIL import Image, ImageOps

logger = logging.getLogger("claude_backup")

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
TIMEOUT_SECONDS = 90.0
# Thinking counts towards this as well; only tokens really used are billed.
MAX_TOKENS = 16000
# Claude shrinks anything larger by itself, and refuses images over 10 MB or 8000 px.
MAX_IMAGE_EDGE = 2576
MAX_IMAGE_BYTES = 7_000_000
SUPPORTED_IMAGES = {"JPEG": "image/jpeg", "PNG": "image/png", "GIF": "image/gif", "WEBP": "image/webp"}


def claude_ready() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())


def claude_first() -> bool:
    return claude_ready() and os.getenv("CLAUDE_FIRST", "").strip().lower() == "true"


def _image_block(data_url: str) -> dict:
    """The type is read from the picture itself: Claude refuses one that is labelled wrongly."""
    raw = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as image:
        media_type = SUPPORTED_IMAGES.get(image.format or "")
        if not media_type or max(image.size) > MAX_IMAGE_EDGE or len(raw) > MAX_IMAGE_BYTES:
            smaller = ImageOps.exif_transpose(image).convert("RGB")
            smaller.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))
            out = io.BytesIO()
            smaller.save(out, "JPEG", quality=90)
            raw, media_type = out.getvalue(), "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": base64.b64encode(raw).decode()}}


def _to_claude(messages: list) -> tuple[str, list]:
    system, turns = [], []
    for message in messages:
        content = message["content"]
        if message["role"] == "system":
            system.append(content)
            continue
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        images = [_image_block(part["image_url"]["url"]) for part in content if part["type"] == "image_url"]
        texts = [{"type": "text", "text": part["text"]} for part in content if part["type"] == "text"]
        turns.append({"role": message["role"], "content": images + texts})
    return "\n\n".join(system), turns


def _json_only(text: str) -> str:
    """Every caller expects one JSON object; drop any words around it."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text


def claude_chat_completion(messages: list) -> SimpleNamespace:
    system, turns = _to_claude(messages)
    response = anthropic.Anthropic(timeout=TIMEOUT_SECONDS, max_retries=2).beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=system or anthropic.omit,
        messages=turns,
        output_config={"effort": "low"},
        # A wrongly declined request is tried again on another Claude model within the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"Claude stopped early ({response.stop_reason})")
    text = "".join(block.text for block in response.content if block.type == "text")
    logger.warning(
        "[claude_backup] %s answered: %d tokens in, %d out",
        response.model, response.usage.input_tokens, response.usage.output_tokens,
    )
    return SimpleNamespace(model=response.model, choices=[SimpleNamespace(message=SimpleNamespace(content=_json_only(text)))])

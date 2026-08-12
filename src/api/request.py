"""Groq API client using Python's standard urllib library."""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from urllib import error, request


DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TIMEOUT_SECONDS = 60

load_dotenv()


def _get_api_key() -> str:
    """Read the Groq API key from the environment.

    The key must be provided via GROQ_API_KEY (or API_KEY). It is never
    hardcoded in the source.
    """
    token = os.getenv("GROQ_API_KEY") or os.getenv("API_KEY")

    if not token:
        raise RuntimeError(
            "No Groq API key found. Set the GROQ_API_KEY (or API_KEY) "
            "environment variable before running the agent."
        )

    return token.strip()


def _normalize_user_content(message: str | dict[str, Any]) -> str:
    """Normalize user input into plain text."""
    if isinstance(message, str):
        content = message.strip()

        if not content:
            raise ValueError("Message content cannot be empty.")

        return content

    if isinstance(message, dict):
        content = message.get("content")

        if isinstance(content, str) and content.strip():
            return content.strip()

        raise ValueError(
            "Message dictionary must contain a non-empty "
            "'content' value."
        )

    raise TypeError(
        "message must be a string or a dictionary "
        "containing a 'content' field."
    )


def _format_groq_error(status_code: int, body: str) -> str:
    """Convert a Groq HTTP error into a useful exception message."""
    normalized_body = body.strip()

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return (
            normalized_body
            or f"Groq API request failed with HTTP {status_code}."
        )

    error_payload = (
        payload.get("error", {})
        if isinstance(payload, dict)
        else {}
    )

    if isinstance(error_payload, dict):
        message = error_payload.get("message")

        if isinstance(message, str) and message.strip():
            return (
                f"Groq API request failed with HTTP "
                f"{status_code}: {message.strip()}"
            )

    return f"Groq API request failed with HTTP {status_code}."


async def call_groq(
    system_prompt: str,
    user_turn: str,
    temperature: float = DEFAULT_TEMPERATURE,
    model: str = DEFAULT_MODEL,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Send a ReAct user turn to Groq and return the raw assistant response."""
    user_content = _normalize_user_content(user_turn)
    token = _get_api_key()

    payload_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    payload = {
        "model": model,
        "messages": payload_messages,
        "temperature": temperature,
    }

    data = json.dumps(payload).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "react-with-tools/1.0",
    }

    req = request.Request(
        DEFAULT_URL,
        data=data,
        headers=headers,
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            result = json.loads(body)

    except error.HTTPError as exc:
        detail = exc.read().decode(
            "utf-8",
            errors="ignore",
        )

        raise RuntimeError(
            _format_groq_error(exc.code, detail)
        ) from exc

    except error.URLError as exc:
        raise RuntimeError(
            f"Network error while contacting Groq: {exc.reason}"
        ) from exc

    except TimeoutError as exc:
        raise RuntimeError(
            f"Groq request timed out after {timeout}s. "
            "The API may be slow or your network may be down. Try again."
        ) from exc

    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Received invalid JSON from Groq API."
        ) from exc

    try:
        assistant_message = result["choices"][0]["message"]
        assistant_content = assistant_message["content"]

    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            "Unexpected response format from Groq API."
        ) from exc

    if (
        not isinstance(assistant_content, str)
        or not assistant_content.strip()
    ):
        raise RuntimeError(
            "Groq returned an empty assistant response."
        )

    return assistant_content.strip()

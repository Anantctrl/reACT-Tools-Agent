from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Union, List


# http hanlded by the urllib library with no  sdk 
from urllib import error, request

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    def load_dotenv() -> bool:
        return False

try:
    from .memory import ChatMemory
except ImportError:
    try:
        from src.api.memory import ChatMemory
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from memory import ChatMemory


DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TIMEOUT_SECONDS = 30

SYSTEM_PROMPT_FILE = Path(__file__).resolve().parents[2] / "SYSTEMPROMPT.md"

memory = ChatMemory()


def _load_system_prompt() -> str:
    """Load the system prompt from SYSTEMPROMPT.md in the repository root."""
    if not SYSTEM_PROMPT_FILE.exists():
        raise FileNotFoundError(
            f"Missing system prompt file: {SYSTEM_PROMPT_FILE}. Create SYSTEMPROMPT.md at the repository root."
        )

    prompt = SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"{SYSTEM_PROMPT_FILE.name} must contain a non-empty system prompt.")

    return prompt


def _ensure_system_prompt(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Inject the system prompt from SYSTEMPROMPT.md before every request."""
    return [{"role": "system", "content": _load_system_prompt()}] + messages


def _load_environment_file() -> None:
    if any(os.getenv(key) for key in ("GROQ_API_KEY", "API_KEY", "API_KE")):
        return

    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _get_api_key() -> str:
    load_dotenv()
    _load_environment_file()
    token = os.getenv("GROQ_API_KEY") or os.getenv("API_KEY") or os.getenv("API_KE")
    if not token:
        raise ValueError(
            "Missing Groq API key. Set GROQ_API_KEY, API_KEY, or API_KE in your environment or .env file."
        )
    return token


def _normalize_user_content(message: Union[str, Dict[str, Any]]) -> str:
    if isinstance(message, str):
        if not message.strip():
            raise ValueError("Message content cannot be empty.")
        return message.strip()

    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        raise ValueError("Message dictionary must include a non-empty 'content' value.")

    raise TypeError("message must be a string or a dictionary with a 'content' field.")


def _format_groq_error(status_code: int, body: str) -> str:
    normalized_body = body.strip()

    if status_code == 403 and normalized_body == "error code: 1010":
        return (
            "Groq rejected the request. This usually means the API key is invalid, expired, "
            "or does not have access to the selected model. Verify the key in your .env or environment."
        )

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return normalized_body or f"Groq API request failed with HTTP {status_code}."

    error_payload = payload.get("error", {}) if isinstance(payload, dict) else {}
    message = error_payload.get("message") if isinstance(error_payload, dict) else None
    error_code = error_payload.get("code") if isinstance(error_payload, dict) else None


    if isinstance(message, str) and message.strip():
        return f"Groq API request failed with HTTP {status_code}: {message.strip()}"

    return f"Groq API request failed with HTTP {status_code}."


def call_groq(
    message: Union[str, Dict[str, Any]],
    temperature: float = DEFAULT_TEMPERATURE,
    model: str = DEFAULT_MODEL,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, str]:
    """Send a user message to Groq and return the assistant response."""

    user_content = _normalize_user_content(message)
    token = _get_api_key()

    messages = memory.build_messages(user_content)
    messages = _ensure_system_prompt(messages)

    headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (compatible; groq-client/1.0)",
}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }

    data = json.dumps(payload).encode("utf-8")
    req = request.Request(DEFAULT_URL, data=data, headers=headers, method="POST")

    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            result = json.loads(body)
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(_format_groq_error(exc.code, detail)) from exc
    except error.URLError as exc:
        raise RuntimeError(f"Network error while contacting Groq: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Received invalid JSON from Groq API.") from exc

    try:
        assistant_message = result["choices"][0]["message"]
        assistant_content = assistant_message.get("content", "")
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Unexpected response format from Groq API.") from exc

    if not isinstance(assistant_content, str) or not assistant_content.strip():
        raise RuntimeError("Groq returned an empty assistant response.")

    memory.add_user_message(user_content)
    memory.add_assistant_message(assistant_content.strip())

    return {
        "assistant": "AIMessage",
        "content": assistant_content.strip(),
    }


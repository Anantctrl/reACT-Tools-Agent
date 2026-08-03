from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ChatMemory:
    """Stores chat history and prepares messages for an LLM request.

    Adds optional support for a 'system' prompt that will be prepended to
    built messages sent to the model. The system prompt is kept separate
    from the rolling conversation history and is not counted toward
    max_history trimming.
    """

    max_history: int = 12
    messages: List[Dict[str, str]] = field(default_factory=list)
    system_prompt: Optional[str] = None

    def set_system_prompt(self, prompt: Optional[str]) -> None:
        """Set or clear the system prompt. Pass None to clear."""
        if prompt is None:
            self.system_prompt = None
            return
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("system prompt must be a non-empty string or None")
        self.system_prompt = prompt.strip()

    def get_system_prompt(self) -> Optional[str]:
        """Return the current system prompt or None if unset."""
        return self.system_prompt

    def add_user_message(self, content: str) -> None:
        self._append_message("user", content)

    def add_assistant_message(self, content: str) -> None:
        self._append_message("assistant", content)

    def append_exchange(self, user_content: str, assistant_content: str) -> None:
        self.add_user_message(user_content)
        self.add_assistant_message(assistant_content)

    def build_messages(self, new_user_content: Optional[str] = None) -> List[Dict[str, str]]:
        """Build the list of messages to send to the LLM.

        Order will be: system prompt (if present), historical messages, and
        optionally the new user content appended at the end.
        """
        messages: List[Dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        # Use a shallow copy of conversation history
        history = list(self.messages)
        if history:
            messages.extend(history)

        if new_user_content is not None:
            if not isinstance(new_user_content, str) or not new_user_content.strip():
                raise ValueError("new_user_content must be a non-empty string when provided")
            messages.append({"role": "user", "content": new_user_content.strip()})

        return messages

    def clear(self) -> None:
        """Clear the conversation history but keep the system prompt."""
        self.messages.clear()

    def clear_all(self) -> None:
        """Clear conversation history and system prompt."""
        self.messages.clear()
        self.system_prompt = None

    def _append_message(self, role: str, content: str) -> None:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must be a non-empty string.")
        if role not in {"user", "assistant"}:
            raise ValueError("Role must be either 'user' or 'assistant'.")

        self.messages.append({"role": role, "content": content.strip()})
        self._trim_history()

    def _trim_history(self) -> None:
        # system_prompt is not counted in max_history
        if self.max_history <= 0:
            self.messages.clear()
            return

        # The messages list contains alternating user/assistant entries; allow up to
        # max_history exchanges (2 entries per exchange). Keep the most recent.
        max_entries = self.max_history * 2
        if len(self.messages) > max_entries:
            self.messages = self.messages[-max_entries:]


__all__ = ["ChatMemory"]
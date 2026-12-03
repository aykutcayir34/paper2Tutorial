"""Abstract base LLM provider with JSON structured output validation and single-retry repair."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from paper2tutorial.config import LLMConfig
from paper2tutorial.exceptions import LLMError

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(
    r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```",
    re.DOTALL,
)


def extract_json_payload(raw_text: str) -> str:
    """Strip Markdown code fences and isolate the outermost JSON object or array.

    Args:
        raw_text: Raw text returned by an LLM.

    Returns:
        Extracted JSON substring ready for ``json.loads``.

    Raises:
        ValueError: If no JSON payload can be found.
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("LLM returned an empty response when JSON was expected.")

    # Prefer content inside a fenced block if present
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        if candidate:
            text = candidate

    # Fast path if already clean JSON boundaries
    if (text.startswith("{") and text.endswith("}")) or (
        text.startswith("[") and text.endswith("]")
    ):
        return text

    # Scan for the first balanced JSON object or array while respecting string escapes
    start_idx = -1
    open_char = ""
    close_char = ""
    for idx, ch in enumerate(text):
        if ch in ("{", "["):
            start_idx = idx
            open_char = ch
            close_char = "}" if ch == "{" else "]"
            break

    if start_idx == -1:
        raise ValueError("No JSON object or array found in LLM response.")

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]

    # Fall back to substring from first brace/bracket to end (let json.loads report precise error)
    return text[start_idx:]


def parse_and_validate_json(raw_text: str, response_model: type[T]) -> T:
    """Extract JSON from ``raw_text`` and validate it against ``response_model``."""
    payload = extract_json_payload(raw_text)
    parsed = json.loads(payload)
    return response_model.model_validate(parsed)


class BaseLLMProvider(ABC):
    """Abstract base class for all LLM providers in paper2Tutorial."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.model = config.resolved_model()

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        """Generate a free-form text completion from the LLM."""

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str = "",
    ) -> T:
        """Request JSON conforming to ``response_model`` with automatic single-retry repair.

        Args:
            prompt: User prompt describing the structured output to produce.
            response_model: Target Pydantic v2 ``BaseModel`` subclass.
            system_prompt: Optional system instructions.

        Returns:
            Validated instance of ``response_model``.

        Raises:
            LLMError: If the provider fails or cannot produce valid JSON after one retry.
        """
        schema_json = json.dumps(response_model.model_json_schema(), indent=2, ensure_ascii=False)
        structured_system = (
            f"{system_prompt.strip()}\n\n" if system_prompt.strip() else ""
        ) + (
            "You MUST respond with ONLY a single valid JSON object matching the provided "
            "JSON Schema. Do not wrap the response in markdown code fences and do not "
            "include any explanation before or after the JSON."
        )
        structured_prompt = (
            f"{prompt.strip()}\n\n"
            f"### Required JSON Schema ({response_model.__name__})\n"
            f"{schema_json}\n\n"
            "Return ONLY valid JSON matching the schema above."
        )

        initial_temp = min(self.config.temperature, 0.2)
        raw_response = self.generate_text(
            prompt=structured_prompt,
            system_prompt=structured_system,
            temperature=initial_temp,
        )

        try:
            return parse_and_validate_json(raw_response, response_model)
        except (json.JSONDecodeError, ValidationError, ValueError) as first_error:
            repair_prompt = (
                "Your previous output failed JSON/schema validation.\n\n"
                f"### Validation Error\n{first_error}\n\n"
                f"### Previous Output\n{raw_response[:4000]}\n\n"
                f"### Required JSON Schema ({response_model.__name__})\n"
                f"{schema_json}\n\n"
                "Fix all issues and return ONLY a single valid JSON object matching the schema."
            )
            repaired_response = self.generate_text(
                prompt=repair_prompt,
                system_prompt=structured_system,
                temperature=0.0,
            )
            try:
                return parse_and_validate_json(repaired_response, response_model)
            except (json.JSONDecodeError, ValidationError, ValueError) as second_error:
                raise LLMError(
                    f"LLM failed to return valid {response_model.__name__} JSON after retry: "
                    f"{second_error}"
                ) from second_error

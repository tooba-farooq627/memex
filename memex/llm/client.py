"""
memex/llm/client.py — Unified LLM Client
==========================================
Wraps LiteLLM to provide a clean, retry-capable interface for
making LLM calls regardless of which provider is configured.

HOW LITELLM ROUTING WORKS:
    LiteLLM uses a model string prefix to route to the right provider:
        "claude-sonnet-4-20250514"           → Anthropic
        "gpt-4o-mini"                        → OpenAI
        "ollama/llama3"                      → Ollama (local)
        "gemini/gemini-1.5-flash"            → Google

    We prepend the provider prefix in _build_model_string() based on
    the user's config.provider setting.

RETRY LOGIC:
    LLM APIs can fail due to rate limits, timeouts, or transient errors.
    We retry up to 3 times with exponential backoff:
        attempt 1: immediate
        attempt 2: wait 2s
        attempt 3: wait 4s

ERROR HANDLING:
    All exceptions are caught and re-raised as LLMError (our type),
    which callers can handle without knowing about LiteLLM internals.
"""

from __future__ import annotations

import os
import time
from typing import Optional

from memex.config import MemexConfig


# Maximum number of retries on transient failures
_MAX_RETRIES = 3

# Base delay for exponential backoff (seconds)
_RETRY_BASE_DELAY = 2.0


class LLMError(Exception):
    """
    Raised when an LLM API call fails after all retries.
    Callers catch this to gracefully degrade (e.g. skip LLM analysis
    for a file rather than crashing the entire scan).
    """
    pass


class LLMClient:
    """
    Unified LLM client with retry and fallback logic.

    Usage:
        client = LLMClient(config=config)
        response = client.complete(prompt="Analyze this code...")
    """

    def __init__(self, config: MemexConfig):
        self.config = config
        self._model_string = _build_model_string(config)

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 1000,
    ) -> str:
        """
        Send a prompt to the configured LLM and return the response text.

        Retries up to _MAX_RETRIES times on transient errors.

        Args:
            prompt:     The user-turn message (the actual question/task).
            system:     Optional system prompt (sets the AI's role/persona).
            max_tokens: Maximum tokens in the response.

        Returns:
            The LLM's response as a plain string.

        Raises:
            LLMError: If all retries fail.
        """
        # Build the messages array LiteLLM expects
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        last_error = None

        for attempt in range(_MAX_RETRIES):
            try:
                response = self._call_litellm(
                    messages=messages,
                    max_tokens=max_tokens,
                )
                return response

            except Exception as e:
                last_error = e

                # Don't retry on auth errors — they won't fix themselves
                if _is_auth_error(e):
                    raise LLMError(
                        f"Authentication failed for {self.config.provider}. "
                        f"Check your API key environment variable."
                    ) from e

                # On the last attempt, give up
                if attempt == _MAX_RETRIES - 1:
                    break

                # Wait before retrying (exponential backoff)
                delay = _RETRY_BASE_DELAY * (2 ** attempt)
                time.sleep(delay)

        raise LLMError(
            f"LLM call failed after {_MAX_RETRIES} attempts: {last_error}"
        ) from last_error

    def _call_litellm(self, messages: list[dict], max_tokens: int) -> str:
        """
        Make the actual LiteLLM API call.

        We import litellm here (not at module top) to keep startup fast
        for `memex status` and other commands that don't need LLM.

        Args:
            messages:   OpenAI-format message list.
            max_tokens: Response length limit.

        Returns:
            Response content string.
        """
        try:
            import litellm
        except ImportError:
            raise LLMError(
                "litellm is required for LLM analysis.\n"
                "Install it with: pip install litellm"
            )

        # Suppress LiteLLM's verbose logging — we handle our own output
        litellm.suppress_debug_info = True
        litellm.set_verbose = False

        response = litellm.completion(
            model=self._model_string,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.1,    # Low temperature for more consistent JSON output
        )

        # Extract the text from the response object
        return response.choices[0].message.content or ""


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_model_string(config: MemexConfig) -> str:
    """
    Build the model string LiteLLM uses to route to the right provider.

    LiteLLM uses a "provider/model" format for most providers.
    Anthropic and OpenAI models are recognized without a prefix.

    Args:
        config: The MemexConfig with provider and model settings.

    Returns:
        A model string like "claude-sonnet-4-20250514" or "ollama/llama3".
    """
    provider = config.provider
    model = config.model

    # Anthropic and OpenAI models are recognized by LiteLLM without prefixes
    if provider == "anthropic":
        return model          # e.g. "claude-sonnet-4-20250514"

    elif provider == "openai":
        return model          # e.g. "gpt-4o-mini"

    elif provider == "ollama":
        # Ollama needs the "ollama/" prefix so LiteLLM routes to localhost:11434
        if not model.startswith("ollama/"):
            return f"ollama/{model}"
        return model

    elif provider == "gemini":
        # Gemini needs the "gemini/" prefix
        if not model.startswith("gemini/"):
            return f"gemini/{model}"
        return model

    # Unknown provider — pass through and let LiteLLM handle it
    return model


def _is_auth_error(e: Exception) -> bool:
    """
    Detect authentication errors that shouldn't be retried.

    Checks the exception message and type for known auth failure patterns
    across different providers.

    Args:
        e: The exception that was raised.

    Returns:
        True if this looks like an auth error.
    """
    error_str = str(e).lower()
    auth_keywords = [
        "unauthorized", "invalid api key", "authentication",
        "forbidden", "403", "401", "api key",
        "permission denied", "invalid_api_key",
    ]
    return any(kw in error_str for kw in auth_keywords)
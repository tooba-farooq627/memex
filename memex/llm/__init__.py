"""
memex/llm/ — LLM Client
=========================
A thin wrapper around LiteLLM that provides a unified interface
for calling any supported AI provider.

WHY LITELLM:
    LiteLLM translates between provider APIs so we write one call
    and it works with Claude, GPT-4o, Gemini, and Ollama.
    Without LiteLLM we'd have separate code paths for each provider.

PROVIDERS SUPPORTED:
    anthropic → claude-sonnet-4-20250514 (default)
    openai    → gpt-4o-mini, gpt-4o
    ollama    → llama3, codellama (local, no API key)
    gemini    → gemini-1.5-flash
"""
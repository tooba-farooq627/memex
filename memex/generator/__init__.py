"""
memex/generator/ — Memory File Generator
==========================================
Takes the contents of the memory store and renders them into
human-readable (and AI-readable) markdown files.

    claude_md.py  → Generates CLAUDE.md
                    The format Anthropic's Claude Code and Cursor
                    pick up automatically from the project root.

    agents_md.py  → Generates AGENTS.md
                    Compatible with OpenAI's Agents / Assistants
                    context file convention.

Both generators pull from the same MemoryStore. They just organize
the same data differently depending on what each AI tool expects.

The templates/ folder contains Jinja2 templates for the markdown output.
Separating templates from logic makes it easy to customize the output
format without touching Python code.
"""
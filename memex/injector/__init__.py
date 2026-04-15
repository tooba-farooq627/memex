"""
memex/injector/ — Shell Hook Injector
=======================================
Provides a shell hook that automatically prepends CLAUDE.md content
to stdin when you pipe text into AI CLI tools.

This means instead of manually copying CLAUDE.md into every AI
conversation, the hook does it for you automatically.

Example (after running `memex hook install`):
    Before: echo "fix the auth bug" | claude
    After:  memex-claude "fix the auth bug"
            → Automatically prepends CLAUDE.md before sending

The hook is written to ~/.bashrc or ~/.zshrc and activates in new shells.
"""
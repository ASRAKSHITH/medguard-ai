"""
Pre-Execution Shell Guard Hook (`PreToolUse`)
=============================================
Deterministically inspects shell commands BEFORE execution:
- Exit code 0  -> Allow command to run.
- Exit code 1  -> Block command immediately before side effects occur.
"""

import os
import sys

BLOCKED_PATTERNS = [
    "rm -rf",
    "del /f /s /q",
    "drop table",
    "git push --force",
    "format c:",
]


def inspect_command(cmd_str: str) -> int:
    lower = cmd_str.lower()
    for pat in BLOCKED_PATTERNS:
        if pat in lower:
            sys.stderr.write(f"[PreToolUse BLOCK] Destructive pattern '{pat}' is forbidden!\n")
            return 1  # Non-zero exit code BLOCKS execution immediately
    return 0          # Exit code 0 allows execution to continue


if __name__ == "__main__":
    tool_input = os.getenv("CLAUDE_TOOL_INPUT", "") or (sys.argv[1] if len(sys.argv) > 1 else "")
    sys.exit(inspect_command(tool_input))

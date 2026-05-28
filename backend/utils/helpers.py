# backend/utils/helpers.py
# ─────────────────────────────────────────────────────────────────────────────
# Helper Utilities
# Small reusable functions used across the whole app.
# ─────────────────────────────────────────────────────────────────────────────

import uuid
import time
from datetime import datetime
from typing import Any


def generate_session_id() -> str:
    """
    Generates a unique session ID for each conversation.
    uuid4() = random UUID, guaranteed globally unique.
    Example output: "f47ac10b-58cc-4372-a567-0e02b2c3d479"
    """
    return str(uuid.uuid4())


def get_timestamp() -> str:
    """Returns current UTC time as ISO 8601 string."""
    return datetime.utcnow().isoformat()


def truncate_text(text: str, max_chars: int = 500) -> str:
    """
    Shortens long text for logging — we don't want 5000-char
    LLM responses cluttering our log lines.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"... [truncated {len(text) - max_chars} chars]"


def clean_llm_output(text: str) -> str:
    """
    Removes common LLM response artifacts:
    - Leading/trailing whitespace
    - Repeated blank lines
    """
    lines = text.strip().splitlines()
    cleaned = []
    prev_blank = False
    for line in lines:
        is_blank = line.strip() == ""
        if is_blank and prev_blank:
            continue   # Skip consecutive blank lines
        cleaned.append(line)
        prev_blank = is_blank
    return "\n".join(cleaned)


class Timer:
    """
    Simple context manager for timing code blocks.

    Usage:
        with Timer() as t:
            do_something()
        print(f"Took {t.elapsed:.2f}s")
    """
    def __enter__(self):
        self.start = time.time()
        self.elapsed = 0.0      # ← initialize so attribute always exists
        return self

    def __exit__(self, *args):
        self.elapsed = round(time.time() - self.start, 3)
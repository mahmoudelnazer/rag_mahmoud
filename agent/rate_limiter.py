"""
Global rate limiter for Gemini API calls.
5 RPM free tier = 1 call per 12s. We use 13s to be safe.
"""
from __future__ import annotations
import threading
import time

_lock = threading.Lock()
_last_call_time: float = 0.0
MIN_INTERVAL = float(13.0)  # seconds between LLM calls


def wait_for_slot():
    """Block until it's safe to make another LLM call."""
    global _last_call_time
    with _lock:
        now = time.time()
        elapsed = now - _last_call_time
        if elapsed < MIN_INTERVAL:
            sleep_for = MIN_INTERVAL - elapsed
            time.sleep(sleep_for)
        _last_call_time = time.time()

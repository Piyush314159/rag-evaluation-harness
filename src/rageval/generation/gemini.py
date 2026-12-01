"""Generate answers using Gemini."""

import os
from pathlib import Path
from random import random
from time import sleep

from .http import RequestError, post_json

MODEL = "gemini-3.5-flash-lite"
INPUT_TOKEN_LIMIT = 1_048_576

KEY_FILE = Path.home() / ".config" / "rageval" / "gemini_api_key"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
SETTINGS = {"maxOutputTokens": 1200}
MAX_ATTEMPTS = 5
INITIAL_RETRY_DELAY = 2


def load_api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key

    try:
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        key = ""
    except (OSError, UnicodeError):
        raise RuntimeError(f"Unable to read the Gemini API key from {KEY_FILE}") from None
    if not key:
        raise RuntimeError(f"Save your Gemini API key in {KEY_FILE} or set GEMINI_API_KEY")
    return key


def generate(prompt):
    key = load_api_key()
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": SETTINGS}
    headers = {"x-goog-api-key": key}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = post_json(URL, payload, headers)
            break
        except RequestError as exc:
            if exc.http_status != 503:
                raise
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"{exc} after {attempt} attempts") from None
            delay = INITIAL_RETRY_DELAY * 2 ** (attempt - 1) + random()
            print(f"Gemini returned {exc}. Retry {attempt + 1}/{MAX_ATTEMPTS} in {delay:.1f}s.", flush=True)
            sleep(delay)
    candidates = result.get("candidates", [])
    candidate = candidates[0] if candidates else {}
    parts = candidate.get("content", {}).get("parts", [])
    answer = "\n".join(part["text"] for part in parts if "text" in part and not part.get("thought")).strip()
    if not answer:
        reason = candidate.get("finishReason") or result.get("promptFeedback", {}).get("blockReason", "unknown")
        raise RuntimeError(f"Gemini returned no answer text ({reason})")

    usage = result.get("usageMetadata", {})
    return {
        "model": result.get("modelVersion", MODEL),
        "answer": answer,
        "finish_reason": candidate.get("finishReason"),
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
        "usage": usage,
        "attempts": attempt,
    }

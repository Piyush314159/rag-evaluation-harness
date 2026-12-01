"""Generate answers using the local Ollama model."""

from .http import post_json

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
URL = "http://127.0.0.1:11434/api/generate"
SETTINGS = {
    "options": {"num_ctx": 16384, "temperature": 0},
    "keep_alive": 0,
    "stream": False,
}


def generate(prompt, *, model=MODEL, think=None, options=None, prevent_context_truncation=False):
    payload = {"model": model, "prompt": prompt} | SETTINGS
    if think is not None:
        payload["think"] = think
    if options is not None:
        payload["options"] = SETTINGS["options"] | options
    if prevent_context_truncation:
        payload.update(truncate=False, shift=False)
    result = post_json(URL, payload)
    answer = result.get("response", "").strip()
    if not answer:
        raise RuntimeError("Ollama returned no answer text")
    return {
        "model": result.get("model", model),
        "answer": answer,
        "finish_reason": result.get("done_reason"),
        "input_tokens": result.get("prompt_eval_count"),
        "output_tokens": result.get("eval_count"),
    }

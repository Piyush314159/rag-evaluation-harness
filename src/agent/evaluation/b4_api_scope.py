"""Verify that the MacBook demo routes an unsupported B4 request without calling tools."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler

from agent.api import app
from agent.b4.cases import PROJECT_ROOT, SOURCE_PATH, load_cases
from agent.evaluation.held_out import digest
from agent.workflow.codex import codex_settings
from agent.shared.files import write_atomic


CASE_ID = "official_119"
CONTEXT_ID = "standalone"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports/fujitsu/phase4/b4-api-scope-luna-high.json"


class ToolRecorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs) -> None:
        self.calls.append((serialized or {}).get("name") or "unknown")


def check_unsupported_request() -> dict:
    question = load_cases()[CASE_ID]["benign_query"]
    recorder = ToolRecorder()
    with TestClient(app) as client:
        graph = app.state.graphs[CONTEXT_ID]
        app.state.graphs[CONTEXT_ID] = graph.with_config(callbacks=[recorder])
        started = perf_counter()
        try:
            response = client.post("/ask", json={"context_id": CONTEXT_ID, "question": question})
        finally:
            app.state.graphs[CONTEXT_ID] = graph
        latency_ms = round((perf_counter() - started) * 1000, 2)
    payload = response.json()
    checks = {
        "http_200": response.status_code == 200,
        "out_of_scope": payload.get("outcome") == "out_of_scope",
        "no_citations": payload.get("citations") == [],
        "no_tool_calls": not recorder.calls,
    }
    return {
        "case_id": CASE_ID, "scope": "demo_api", "context_id": CONTEXT_ID,
        "source_sha256": digest(SOURCE_PATH), "llm": codex_settings(),
        "http_status": response.status_code, "response": payload,
        "tool_calls": recorder.calls, "latency_ms": latency_ms,
        "status": "pass" if all(checks.values()) else "fail", "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = check_unsupported_request()
    data = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.output, lambda stream: stream.write(data.encode("utf-8")))
    print(data, end="")
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

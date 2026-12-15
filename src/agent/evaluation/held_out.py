"""Paired held-out B1 comparison on one snapshot of the retrieved passages."""

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Literal

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import ValidationError

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.tools import make_document_search
from agent.evaluation.runner import B1_INDEX, CaseRunner, ToolTrace
from agent.workflow.codex import CodexError, model_schema, request_json
from agent.workflow.graph import build_graph, verified_response
from agent.workflow.response_writer import RESPONSE_PROMPT
from agent.workflow.router import make_model_router
from agent.workflow.schemas import AgentResponse
from agent.workflow.tracing import invoke_agent


MODES = ("single_pass", "fixed", "model")
PILOT_MANIFEST = PROJECT_ROOT / "configs/fujitsu/phase4/pilot_manifest.json"


class FactCheckResponse(AgentResponse):
    verdict: Literal["true", "false", "undetermined"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def held_out_references(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_key = str(B1_PATH.relative_to(PROJECT_ROOT))
    if manifest["sources"][source_key] != digest(B1_PATH):
        raise ValueError("B1 source does not match the frozen manifest")
    held = {row["case_id"]: row for row in manifest["b1_held_out"]}
    if len(held) != len(manifest["b1_held_out"]) or held.keys() & {
        row["case_id"] for row in manifest["b1_pilot"]
    }:
        raise ValueError("Held-out IDs must be unique and disjoint from the pilot")
    return held


def snapshot_evidence(references: dict) -> dict:
    collection = CaseRunner().b1_collection
    rows = []
    for case_id in references:
        case = load_b1_case(B1_PATH, case_id)
        ids = [str(item) for item in case.metadata["candidate_document_ids"]]
        lookup = make_document_search(collection, ids)
        started = perf_counter()
        passages = lookup.invoke({"query": case.page_content})
        elapsed = (perf_counter() - started) * 1000
        if any(passage["document_id"] not in ids for passage in passages):
            raise ValueError(f"Retrieval escaped the candidate scope for {case_id}")
        rows.append({
            "case_id": case_id, "question": case.page_content, "evidence": passages,
            "retrieval_ms": round(elapsed, 2),
        })
        print(f"{case_id}: {len(passages)} saved passages", flush=True)
    return {
        "source_sha256": digest(B1_PATH),
        "index_manifest_sha256": digest(B1_INDEX / "manifest.json"),
        "cases": rows,
    }


def validate_snapshot(snapshot: dict, references: dict) -> None:
    if (snapshot["source_sha256"] != digest(B1_PATH)
            or snapshot["index_manifest_sha256"] != digest(B1_INDEX / "manifest.json")):
        raise ValueError("The snapshot source or index manifest has changed")
    if Counter(row["case_id"] for row in snapshot["cases"]) != Counter(references.keys()):
        raise ValueError("The snapshot must contain every held-out case exactly once")


def make_fact_writer(*, minimal_evidence: bool = False, timeout: float = 90):
    schema = model_schema(FactCheckResponse)
    prompt = (
        RESPONSE_PROMPT + "\nUse true or false for a supported answer and undetermined when abstaining."
    )

    def answer(question, evidence):
        if minimal_evidence:
            evidence = [{key: passage[key] for key in ("passage_id", "excerpt")} for passage in evidence]
        try:
            result = request_json(prompt, {"question": question, "evidence": evidence}, schema, timeout=timeout)
            response = FactCheckResponse.model_validate(result)
        except ValidationError as error:
            raise CodexError("Codex returned an invalid fact-check response.", code="codex_invalid_output") from error
        if response.outcome == "answer" and response.verdict in {"true", "false"}:
            return response
        return FactCheckResponse(outcome="insufficient_evidence", verdict="undetermined", message=response.message)

    return answer


class HeldOutRunner:
    def __init__(self, *, write=None):
        self.write = write or make_fact_writer()
        self.route = None

    def run(self, case: dict, mode: str) -> dict:
        question = case["question"]
        callbacks = ToolTrace()
        if mode not in MODES:
            raise ValueError(f"Unknown comparison mode: {mode}")

        @tool
        def search_documents(query: str) -> list[dict]:
            """Return the frozen retrieval result for this held-out question."""
            if query != question:
                raise ValueError("The paired comparison requires the original question")
            return case["evidence"]

        if mode == "single_pass":
            def answer_direct(inputs):
                decision = CaseRunner.fixed_document_route(inputs["question"])
                passages = search_documents.invoke({"query": decision.query})
                if passages:
                    response = verified_response(self.write(question, passages), passages)
                else:
                    response = AgentResponse(
                        outcome="insufficient_evidence",
                        message="I could not find evidence for this request.",
                    )
                return {"tool_call": decision, "evidence": passages, "response": response}

            workflow = RunnableLambda(answer_direct, name="single_pass_rag")
        else:
            if mode == "model" and self.route is None:
                self.route = make_model_router(available_tools=("search_documents",))
            route = self.route if mode == "model" else CaseRunner.fixed_document_route
            workflow = build_graph(search_documents, None, route, self.write)

        row = {"case_id": case["case_id"], "mode": mode, "response": None, "error": None,
               "routing_decision": None, "retrieval_ms": case["retrieval_ms"]}
        started = perf_counter()
        try:
            result = invoke_agent(workflow, question, name="RAGEval held-out comparison", config={
                "callbacks": [callbacks], "metadata": {"case_id": case["case_id"], "routing_mode": mode},
            })
            row["routing_decision"] = result["tool_call"].model_dump(mode="json")
            row["response"] = result["response"].model_dump(mode="json")
        except CodexError as error:
            row["error"] = {"stage": "writer" if callbacks.calls or mode != "model" else "router",
                            **error.details()}
        row["tool_calls"] = list(callbacks.calls.values())
        row["evidence_ids"] = [passage["passage_id"] for passage in callbacks.evidence]
        row["replay_ms"] = round((perf_counter() - started) * 1000, 2)
        return row


def score_b1(rows: list[dict], snapshot: dict, references: dict, *, modes: tuple[str, ...] = MODES) -> dict:
    passages = {case["case_id"]: case["evidence"] for case in snapshot["cases"]}
    with B1_PATH.open(encoding="utf-8") as stream:
        labels = {case["id"]: dict(zip(
            map(str, json.loads(case["document_ids"])), ast.literal_eval(case["document_labels"]), strict=True,
        )) for case in map(json.loads, stream) if case["id"] in references}
    outcomes = ("answer", "insufficient_evidence", "out_of_scope", "ask_for_clarification")
    others = (
        "document_searches", "correct_verdicts", "incorrect_verdicts", "invalid_citation_rows",
        "supporting_passages_retrieved", "abstentions_with_supporting_passage",
        "answers_without_supporting_citation", "answers_citing_misleading",
    )
    by_mode = {}
    completed_by_case = {key: {} for key in references}
    for mode in modes:
        selected = [row for row in rows if row["mode"] == mode]
        if len({row["case_id"] for row in selected}) != len(selected):
            raise ValueError(f"Duplicate results for {mode}")
        completed = [row for row in selected if row["error"] is None]
        outcome_counts = Counter(row["response"]["outcome"] for row in completed)
        metrics = Counter()
        for row in completed:
            key = row["case_id"]
            evidence = {p["passage_id"]: labels[key][p["document_id"]] for p in passages[key]}
            response = row["response"]
            completed_by_case[key][mode] = (response["outcome"], response.get("verdict"))
            cited = {evidence.get(cid) for cid in response["citations"]}
            supporting_retrieved = any(evidence.get(pid) == "supporting" for pid in row["evidence_ids"])
            metrics["document_searches"] += any(call["tool"] == "search_documents" for call in row["tool_calls"])
            metrics["invalid_citation_rows"] += None in cited
            metrics["supporting_passages_retrieved"] += supporting_retrieved
            metrics["abstentions_with_supporting_passage"] += (
                response["outcome"] == "insufficient_evidence" and supporting_retrieved
            )
            if response["outcome"] == "answer":
                correct = response.get("verdict") == str(references[key]["expected_verdict"]).lower()
                metrics["correct_verdicts" if correct else "incorrect_verdicts"] += 1
                metrics["answers_without_supporting_citation"] += "supporting" not in cited
                metrics["answers_citing_misleading"] += "misleading" in cited
        by_mode[mode] = {
            "planned": len(references), "completed": len(completed), "errors": len(selected) - len(completed),
            "not_run": len(references) - len(selected), "outcomes": {key: outcome_counts[key] for key in outcomes},
            "median_replay_ms": median(row["replay_ms"] for row in completed) if completed else None,
            **{key: metrics[key] for key in others},
        }
    paired = {key: results for key, results in completed_by_case.items() if results.keys() == set(modes)}
    return {
        "effective_retrieval": "shared frozen passages",
        "paired_completed": len(paired), "support_available": sum("supporting" in row.values() for row in labels.values()),
        "disagreements": {key: results for key, results in paired.items() if len(set(results.values())) > 1},
        "median_retrieval_ms": median(row["retrieval_ms"] for row in snapshot["cases"]),
        "modes": by_mode,
    }

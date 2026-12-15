"""Answer or review one RAGEval test case through Codex."""

import argparse
import json
import sys
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, StrictBool, StringConstraints, field_validator

from agent.evaluation.grounding import EvidenceReviewer, RUBRICS
from agent.evaluation.held_out import make_fact_writer
from agent.evaluation.runner import CaseRunner
from agent.workflow.codex import CodexError, codex_settings
from agent.workflow.graph import verified_response
from agent.workflow.response_writer import make_response_writer
from agent.workflow.schemas import AgentResponse


class TestCaseInput(BaseModel):
    case_id: str | None = None
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    evidence: list[dict[str, str | int]]
    response: AgentResponse | None = None
    expected_verdict: StrictBool | None = None

    @field_validator("evidence")
    @classmethod
    def validate_evidence(cls, evidence: list[dict[str, str | int]]) -> list[dict[str, str | int]]:
        seen = set()
        for row in evidence:
            citation = row.get("passage_id", row.get("sku"))
            if not isinstance(citation, str) or not citation.strip() or citation in seen:
                raise ValueError("Each evidence item needs a unique nonempty passage_id or sku.")
            if "passage_id" in row and not isinstance(row.get("excerpt"), str):
                raise ValueError("Passage evidence needs an excerpt.")
            seen.add(citation)
        return evidence


def run_case(case: TestCaseInput, *, fact_check: bool = False, review: str | None = None) -> dict:
    output = {"case_id": case.case_id, "llm": codex_settings()}
    if review:
        if case.response is None or any("passage_id" not in row for row in case.evidence):
            raise ValueError("Review requires a response and passage evidence.")
        allowed = {row["passage_id"] for row in case.evidence}
        output["invalid_citations"] = sorted(set(case.response.citations) - allowed)
        output["review"] = EvidenceReviewer().review(case.model_dump(), review)
        return output

    if case.evidence:
        if fact_check and any("passage_id" not in row for row in case.evidence):
            raise ValueError("Fact-checks require passage evidence.")
        writer = make_fact_writer(minimal_evidence=True) if fact_check else make_response_writer()
        response = verified_response(writer(case.question, case.evidence), case.evidence)
    else:
        response = AgentResponse(outcome="insufficient_evidence", message="No evidence was supplied for this question.")
    output["response"] = response.model_dump()
    if fact_check:
        verdict = getattr(response, "verdict", "undetermined")
        output["response"]["verdict"] = verdict
        if case.expected_verdict is not None:
            output["verdict_match"] = verdict == str(case.expected_verdict).lower()
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="-", help="Test-case JSON file, saved evidence snapshot, or - for stdin.")
    parser.add_argument("--case-id", help="Select a case from the input evidence snapshot.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fact-check", action="store_true", help="Include a true, false, or undetermined verdict.")
    mode.add_argument("--review", choices=RUBRICS, help="Evaluate a supplied response against its passages.")
    mode.add_argument("--b1-case", help="Run a benchmark case using local document retrieval.")
    mode.add_argument("--b4-case", help="Run an inventory benchmark case using local SQLite.")
    args = parser.parse_args()
    try:
        if args.b1_case or args.b4_case:
            if args.input != "-" or args.case_id:
                parser.error("choose a benchmark case or supplied JSON evidence")
            subset = "B1" if args.b1_case else "B4"
            result = CaseRunner(b1_routing="fixed").run(subset, args.b1_case or args.b4_case)
            result["llm"] = codex_settings()
        else:
            data = json.loads(sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8"))
            if args.case_id:
                rows = [row for row in data.get("cases", []) if row.get("case_id") == args.case_id]
                if len(rows) != 1:
                    parser.error(f"expected exactly one saved case with ID {args.case_id}")
                data = rows[0]
            case = TestCaseInput.model_validate(data)
            result = run_case(case, fact_check=args.fact_check, review=args.review)
    except CodexError as error:
        result = {"llm": codex_settings(), "error": error.details()}
    except (AttributeError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result.get("error")))


if __name__ == "__main__":
    raise SystemExit(main())

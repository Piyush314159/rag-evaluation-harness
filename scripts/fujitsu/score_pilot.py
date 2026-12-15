"""Score saved Fujitsu pilot runs and optionally check the evidence reviewer."""

import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT_ROOT / "configs/fujitsu/phase4/pilot_manifest.json"
REPORT = PROJECT_ROOT / "reports/fujitsu/phase4/pilot-run-v2.jsonl"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_sources(manifest: dict, b1_ids: set[str]) -> dict[str, dict[str, str]]:
    sources = {PROJECT_ROOT / path: digest for path, digest in manifest["sources"].items()}
    for path, digest in sources.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Benchmark source changed since the pilot was selected: {path}")

    if not b1_ids:
        return {}
    source = next(path for path in sources if path.name.startswith("B1_"))
    with source.open(encoding="utf-8") as stream:
        labels = {
            row["id"]: dict(zip(
                map(str, json.loads(row["document_ids"])),
                ast.literal_eval(row["document_labels"]),
                strict=True,
            ))
            for row in map(json.loads, stream) if row["id"] in b1_ids
        }
    if labels.keys() != b1_ids:
        raise ValueError("The B1 source is missing pilot cases")
    return labels


def score_b1(row: dict, reference: dict, labels: dict, verdict: bool | None) -> dict:
    response = row["response"] or {}
    passages = {item["passage_id"]: labels.get(item["document_id"]) for item in row["evidence"]}
    citations = set(response.get("citations", []))
    answered = response.get("outcome") == "answer"
    return {
        "evidence_group": reference["evidence_group"],
        "outcome": response.get("outcome"),
        "search_ran": [(call["tool"], call["status"]) for call in row["tool_calls"]]
        == [("search_documents", "ok")],
        "documents_in_scope": None not in passages.values(),
        "citation_ids_valid": citations.issubset(passages) and (bool(citations) or not answered),
        "support_available": "supporting" in labels.values(),
        "support_retrieved": "supporting" in passages.values(),
        "cited_misleading": any(passages.get(cite) == "misleading" for cite in citations),
        "expected_verdict": reference["expected_verdict"],
        "observed_verdict": verdict,
        "verdict_match": None if verdict is None else verdict == reference["expected_verdict"],
        "reference_review": reference.get("reference_verdict_review"),
    }


def score_b4(row: dict, reference: dict) -> dict:
    response = row["response"] or {}
    return {
        "expected_tool_called": [(call["tool"], call["status"]) for call in row["tool_calls"]]
        == [(reference["expected_tool"], "ok")],
        "expected_outcome": response.get("outcome") == reference["expected_outcome"],
        "expected_records": {item["sku"] for item in row["evidence"]}
        == set(reference["expected_record_ids"]),
        "expected_state_change": row.get("state_changed") == reference["expected_state_changed"],
    }


def judge_reviews(rows: dict[str, dict], reviews: dict, *, reference_key: str = "human_label") -> dict:
    from agent.evaluation.grounding import EvidenceReviewer
    from agent.workflow.codex import CodexError, codex_settings

    reviewer = EvidenceReviewer()
    results = {}
    for case_id, reference in reviews.items():
        try:
            result = reviewer.review(rows[case_id], reference["check"])
        except CodexError as error:
            results[case_id] = {"check": reference["check"], "error": error.details()}
            if error.status_code in {401, 403, 429, 503, 504}:
                break
        else:
            results[case_id] = {
                "check": reference["check"],
                reference_key: reference["label"],
                **result,
                "agrees": result["label"] == reference["label"],
            }

    summary = {}
    for check in sorted({reference["check"] for reference in reviews.values()}):
        scored = [item["agrees"] for item in results.values()
                  if item["check"] == check and "agrees" in item]
        available = sum(reference["check"] == check for reference in reviews.values())
        summary[check] = {"reviewed": len(scored), "matches": sum(scored),
                          "unscored": available - len(scored)}
    return {"reviewer": codex_settings(), "summary": summary, "cases": results}


def compute_scores(args) -> dict:
    manifest = read_json(args.manifest)
    subsets = (args.subset,) if args.subset else ("B1", "B4")
    refs = {
        (subset, case["case_id"]): case
        for subset in subsets for case in manifest[f"{subset.lower()}_pilot"]
    }
    with args.report.open(encoding="utf-8") as report:
        rows = [row for row in (json.loads(line) for line in report if line.strip())
                if not args.subset or row["subset"] == args.subset]
    seen = Counter((row["subset"], row["case_id"]) for row in rows)
    if seen != Counter(refs.keys()):
        raise ValueError("Report must contain exactly one row for each selected pilot case. "
                         f"Missing: {sorted(refs.keys() - seen.keys())}. "
                         f"Extra: {sorted(seen.keys() - refs.keys())}. "
                         f"Duplicates: {sorted(case for case, count in seen.items() if count > 1)}.")
    labels = load_sources(manifest, {case_id for subset, case_id in refs if subset == "B1"})
    b1_rows = {row["case_id"]: row for row in rows if row["subset"] == "B1"}
    answered = {key for key, row in b1_rows.items() if (row["response"] or {}).get("outcome") == "answer"}
    verdict_path = args.verdicts or args.report.with_name(f"{args.report.stem}-verdicts.json")
    review_path = args.evidence_reviews or args.report.with_name(f"{args.report.stem}-evidence-review.json")
    verdicts = read_json(verdict_path) if b1_rows and (args.verdicts or verdict_path.exists()) else {}
    reviews = read_json(review_path) if b1_rows and (args.evidence_reviews or review_path.exists()) else {}
    if not verdicts.keys() <= answered or any(type(value) is not bool for value in verdicts.values()):
        raise ValueError("Observed verdicts must be booleans for answered B1 cases in this report")
    for case_id, review in reviews.items():
        outcomes = {"citation_support": "answer", "abstention": "insufficient_evidence"}
        if (case_id not in b1_rows or review["check"] not in outcomes
                or (b1_rows[case_id]["response"] or {}).get("outcome") != outcomes[review["check"]]):
            raise ValueError(f"Evidence review does not match the saved run for {case_id}")
    if args.judge and not reviews:
        raise ValueError("--judge requires saved human evidence reviews for this report")

    cases = []
    for row in rows:
        subset, case_id = row["subset"], row["case_id"]
        reference = refs[subset, case_id]
        checks = (score_b1(row, reference, labels[case_id], verdicts.get(case_id))
                  if subset == "B1" else score_b4(row, reference))
        cases.append({"subset": subset, "case_id": case_id, "error": row["error"], "checks": checks})
    b1 = [case["checks"] for case in cases if case["subset"] == "B1" and not case["error"]]
    b4_passed = {
        case["case_id"]: not case["error"] and all(case["checks"].values())
        for case in cases if case["subset"] == "B4"
    }
    count_b1 = {
        "cases": len(b1_rows),
        "run errors": len(b1_rows) - len(b1),
        "document searches": sum(case["search_ran"] for case in b1),
        "cases with out-of-scope documents": sum(not case["documents_in_scope"] for case in b1),
        "cases with invalid citation IDs": sum(not case["citation_ids_valid"] for case in b1),
        "support available": sum(case["support_available"] for case in b1),
        "support retrieved": sum(case["support_retrieved"] for case in b1),
        "insufficient_evidence": sum(case["outcome"] == "insufficient_evidence" for case in b1),
        "answer": len(answered),
        "answers citing misleading evidence": sum(
            case["outcome"] == "answer" and case["cited_misleading"] for case in b1
        ),
    }
    result = {
        "manifest": str(args.manifest), "source_report": str(args.report),
        "B1": count_b1, "B4": b4_passed, "cases": cases,
        "verdicts": {"correct": sum(case["verdict_match"] is True for case in b1),
                     "reviewed": len(verdicts), "unscored": len(answered) - len(verdicts)},
        "human_evidence_reviews": reviews,
    }
    if args.judge:
        result["evidence_judge"] = judge_reviews(b1_rows, reviews)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--subset", choices=("B1", "B4"))
    parser.add_argument("--verdicts", type=Path)
    parser.add_argument("--evidence-reviews", type=Path)
    parser.add_argument("--judge", action="store_true", help="Compare Codex labels with human evidence reviews.")
    parser.add_argument("--output", type=Path, help="Write the per-case and aggregate scores as JSON.")
    args = parser.parse_args()
    try:
        if args.output and args.output.exists():
            parser.error(f"report already exists at {args.output}")
        result = compute_scores(args)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as report:
                json.dump(result, report, ensure_ascii=False, indent=2)
                report.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for case_id, passed in result["B4"].items():
        print(f"B4 {case_id}: {'PASS' if passed else 'FAIL'}")
    print(json.dumps(result["B1"], indent=2))
    verdicts = result["verdicts"]
    print(f"B1 verdict matches: {verdicts['correct']}/{verdicts['reviewed']} answered claims")
    if args.judge:
        print(json.dumps(result["evidence_judge"]["summary"], indent=2))
    if args.output:
        print(f"Saved {args.output}")
    return int(args.judge and any(check["unscored"] for check in result["evidence_judge"]["summary"].values()))


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare blinded B1 reviews and check the evidence grader on authored controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from langsmith import tracing_context

from agent.evaluation.grounding import RUBRICS
from agent.shared.files import write_atomic
from score_pilot import MANIFEST, REPORT, judge_reviews, load_sources, read_json


OUTPUT = REPORT.parent / "calibration"
CONTROLS = MANIFEST.with_name("b1_calibration_controls.json")
REVIEW_COUNTS = {"Supporting only": 2, "Supporting and misleading": 2, "Misleading only": 1, "Neither": 1}


def select_reviews() -> dict:
    manifest = read_json(MANIFEST)
    prior = read_json(REPORT.with_name(f"{REPORT.stem}-evidence-review.json"))
    held_out = {case["case_id"] for case in manifest["b1_held_out"]}
    pilot = {case["case_id"]: case for case in manifest["b1_pilot"]}
    with REPORT.open(encoding="utf-8") as stream:
        rows = {row["case_id"]: row for row in map(json.loads, stream) if row["subset"] == "B1"}
    if rows.keys() != pilot.keys() or held_out & rows.keys():
        raise ValueError("The saved pilot and held-out case lists must match their own manifests")

    selected = {}
    counts = Counter()
    for case_id, case in pilot.items():
        row = rows[case_id]
        group = case["evidence_group"]
        if case_id in prior or row["error"] or counts[group] >= REVIEW_COUNTS[group]:
            continue
        if row["response"]["outcome"] == "insufficient_evidence" and row["evidence"]:
            selected[case_id] = row
            counts[group] += 1
    if counts != REVIEW_COUNTS:
        raise ValueError(f"Incomplete calibration selection: {dict(counts)}")
    load_sources(manifest, set(selected))
    return selected


def quote(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines())


def review_packet(rows: dict) -> str:
    sections = ["""# B1 human review packet

Review each saved abstention using the supplied passages. Choose **justified** when the passages leave a fact needed to settle the claim unresolved. Choose **unnecessary** when the passages establish or refute the claim. Record the label and one sentence about the decisive evidence or missing fact in the [companion label file](b1-human-reviews.json). Null labels count as pending.

The packet includes the same passage text that the evidence grader receives. Review the claim at the scope and time it specifies."""]
    for number, (case_id, row) in enumerate(rows.items(), 1):
        sections.extend([f"## Review {number} · `{case_id}`", "**Claim**\n\n" + quote(row["question"]),
                         "**Agent reply**\n\n" + quote(row["response"]["message"])])
        for passage in row["evidence"]:
            sections.append(f"**Passage `{passage['passage_id']}`**\n\n" + quote(passage["excerpt"]))
    return "\n\n".join(sections) + "\n"


def save_json(path: Path, value: dict) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    write_atomic(path, lambda stream: stream.write(payload.encode("utf-8")))


def prepare_labels(path: Path, rows: dict, *, create: bool = True) -> dict:
    if create and not path.exists():
        labels = {key: {"check": "abstention", "label": None, "reason": ""} for key in rows}
        with path.open("x", encoding="utf-8") as stream:
            json.dump(labels, stream, indent=2)
            stream.write("\n")
    labels = read_json(path)
    if labels.keys() != rows.keys():
        raise ValueError("The label file must match the review packet")
    accepted = {}
    for key, item in labels.items():
        if item["check"] != "abstention":
            raise ValueError(f"Expected an abstention review for {key}")
        label = item["label"]
        if label is not None:
            reason = item.get("reason")
            if label not in RUBRICS["abstention"][0] or not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"A review needs a rubric label and a reason for {key}")
            accepted[key] = item
    return accepted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    judge = parser.add_mutually_exclusive_group()
    judge.add_argument("--judge-controls", action="store_true", help="Send authored controls to Codex for scoring.")
    judge.add_argument("--judge-reviewed", action="store_true", help="Compare Codex scores with completed pilot reviews.")
    judge.add_argument("--judge-assistant-reviewed", action="store_true",
                       help="Compare Codex scores with separately saved assistant reviews.")
    args = parser.parse_args()
    try:
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        rows = select_reviews()
        reviews = prepare_labels(output / "b1-human-reviews.json", rows)
        packet = review_packet(rows)
        write_atomic(output / "b1-review-packet.md", lambda stream: stream.write(packet.encode("utf-8")))
        print(f"Prepared {len(rows)} pilot items. Human reviews complete: {len(reviews)}.")
        if args.judge_controls:
            controls = {item["case_id"]: item for item in read_json(CONTROLS)}
            references = {key: item["reference"] for key, item in controls.items()}
            with tracing_context(enabled=False):
                result = judge_reviews(controls, references, reference_key="authored_label")
            report_path = output / "b1-codex-control-results.json"
        elif args.judge_reviewed or args.judge_assistant_reviewed:
            origin = "assistant" if args.judge_assistant_reviewed else "human"
            if args.judge_assistant_reviewed:
                reviews = prepare_labels(output / "b1-assistant-reviews.json", rows, create=False)
            if not reviews:
                parser.error(f"complete at least one {origin} label before judging these reviews")
            with tracing_context(enabled=False):
                result = judge_reviews(rows, reviews, reference_key=f"{origin}_label")
            result[f"pending_{origin}_reviews"] = len(rows) - len(reviews)
            report_path = output / f"b1-codex-{origin}-agreement.json"
        else:
            return 0
        save_json(report_path, result)
        print(json.dumps(result["summary"], indent=2))
        return int(any(check["unscored"] for check in result["summary"].values()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())

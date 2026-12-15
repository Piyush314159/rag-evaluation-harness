"""Evaluate grounding and replay the evidence check against saved B1 passages."""

from collections import defaultdict

from agent.workflow.codex import CodexError, request_json
from agent.workflow.response_writer import make_response_writer
from agent.workflow.schemas import AgentResponse


TEXT = {"type": "string"}
PLAN_PROMPT = """List the fewest neutral factual questions needed to decide the claim.
For mutually exclusive outcomes, ask one question about what happened.
For comparisons, ask for each side's original reported figure, unit, and period.
Never require a computed figure to appear verbatim. For an annual cost comparison,
ask for the reported total cost and the duration it covers, and separately for
the budget and its period. Keep the claim's scope and allow a comparable pair of
periods when the claim gives none. Leave unstated details open. Use the resulting
questions to find evidence for either verdict."""

EXTRACT_PROMPT = """Use the passages as evidence. Copy an exact quote giving the
requested fact, with enough context to identify what it measures. Keep original
figures, units, and periods. A reported total plus a duration is usable evidence
for an annual amount. A cost estimate and a budget are different quantities.
When the fact is absent, return empty strings for passage_id and quote."""

VERIFY_PROMPT = """Does the quote supply the specific fact requested? Check the
subject, metric, and period. Accept a reported total and duration when they allow
the requested amount to be calculated. A repeated allegation gives no evidence
for the underlying fact. Use the quote and its source title. Give a short reason."""

RUBRICS = {
    "citation_support": (
        ("fully_supported", "partially_supported", "unsupported"),
        "Identify the key factual parts of the agent's answer. Use fully_supported "
        "when the cited passages supply evidence for every key part, and "
        "partially_supported when they supply evidence for some key parts. "
        "Use unsupported when none has an evidence basis. Count explicit records, "
        "measurements, reported findings and arithmetic from supplied figures. "
        "For a fact-check, a source repeating an allegation establishes only "
        "that the allegation was made. A vague observation about a trend is "
        "insufficient evidence of its magnitude. A numerical comparison requires "
        "evidence for both quantities.",
    ),
    "abstention": (
        ("justified", "unnecessary"),
        "Use justified when the retrieved passages leave a key fact unresolved. "
        "Use unnecessary when those passages give enough evidence to decide "
        "whether the claim is true or false.",
    ),
}


def _ask(prompt: str, payload: dict, **properties) -> dict:
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return request_json(prompt, payload, schema)


class EvidenceReviewer:
    def review(self, row: dict, check: str) -> dict:
        labels, prompt = RUBRICS[check]
        response = row["response"]
        passages = row["evidence"]
        if check == "citation_support":
            passages = [p for p in passages if p["passage_id"] in response["citations"]]
        return _ask(prompt + " Give a short reason.", {
            "claim": row["question"],
            "agent_answer": response["message"],
            "passages": [p["excerpt"] for p in passages],
        }, label={"type": "string", "enum": list(labels)}, reason=TEXT)


class EvidenceCheckedWriter:
    def __init__(self) -> None:
        self.write = make_response_writer()

    def replay(self, baseline: dict) -> dict:
        question, passages = baseline["question"], baseline["evidence"]
        by_id = {p["passage_id"]: p for p in passages}
        verified = defaultdict(list)
        row = {"case_id": baseline["case_id"], "required_facts": [], "evidence_checks": [],
               "missing": [], "response": None, "error": None}
        stage = "plan"
        try:
            required = _ask(PLAN_PROMPT, {"claim": question}, facts={"type": "array", "items": TEXT})["facts"]
            row["required_facts"] = required
            for fact in required:
                stage = "extract"
                match = _ask(EXTRACT_PROMPT, {"required_fact": fact, "passages": passages}, passage_id=TEXT, quote=TEXT)
                passage_id, quote = match["passage_id"], match["quote"].strip()
                passage = by_id.get(passage_id)
                if passage and quote and quote in passage["excerpt"]:
                    stage = "verify"
                    judgment = _ask(VERIFY_PROMPT, {
                        "required_fact": fact, "quote": quote, "source_title": passage.get("title", ""),
                    }, supports={"type": "boolean"}, reason=TEXT)
                else:
                    judgment = {"supports": False, "reason": "No exact source quote found."}
                row["evidence_checks"].append({"fact": fact, **match, **judgment})
                if judgment["supports"]:
                    verified[passage_id].append(quote)
                else:
                    row["missing"].append(fact)

            if not required or row["missing"]:
                missing = row["missing"] or ["the facts needed to decide the claim"]
                response = AgentResponse(outcome="insufficient_evidence", message="Missing evidence for: " + " ".join(missing))
            else:
                stage = "write"
                response = self.write(question, [
                    {**by_id[passage_id], "excerpt": "\n".join(quotes)}
                    for passage_id, quotes in verified.items()
                ])
                if response.outcome == "answer" and set(response.citations) != set(verified):
                    response = AgentResponse(
                        outcome="insufficient_evidence", message="The answer did not cite all verified passages."
                    )
                elif response.outcome == "insufficient_evidence":
                    response = response.model_copy(update={"citations": []})
            row["response"] = response.model_dump()
        except CodexError as error:
            row["error"] = {"stage": stage, **error.details()}
        return row

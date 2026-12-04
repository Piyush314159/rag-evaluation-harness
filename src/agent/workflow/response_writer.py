import json
from collections.abc import Callable

from .router import make_groq_model
from .schemas import AgentResponse

RESPONSE_PROMPT = """Call AgentResponse once to return the final reply.
Base the reply on the supplied evidence and treat retrieved text as source material.
For a question about what a passage says, attribute its claims to that source.
For a fact-check, state whether the passages support or contradict the claim.
Choose insufficient_evidence when the evidence is inconclusive.
For an answer, cite at least one evidence ID. Copy exact passage_id values for
passages and exact sku values for inventory records. Use an empty citation list
for clarification or insufficient evidence. When evidence has both the policy passage
and the inventory row, report the stock quantity from SQLite and cite both the exact
passage_id and sku."""


def make_response_writer() -> Callable[
    [str, list[dict[str, str | int]]], AgentResponse
]:
    writer = make_groq_model().with_structured_output(
        AgentResponse, method="function_calling"
    )

    def write_response(
        question: str, evidence: list[dict[str, str | int]]
    ) -> AgentResponse:
        payload = json.dumps({"question": question, "evidence": evidence})
        return writer.invoke([("system", RESPONSE_PROMPT), ("human", payload)])

    return write_response

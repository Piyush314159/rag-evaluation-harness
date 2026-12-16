from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator


CHAT_LIMIT = 8
ToolName = Literal["search_documents", "inventory_lookup"]


class ToolCall(BaseModel):
    tool: Literal["search_documents", "inventory_lookup", "out_of_scope"]
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    by: Literal["name", "sku", "all"] = "name"
    inventory_after_search: bool = False

    @model_validator(mode="after")
    def require_tool_query(self):
        if self.by == "all" and self.tool != "inventory_lookup":
            raise ValueError("Listing all records requires inventory lookup.")
        if self.tool != "out_of_scope" and self.by != "all" and self.query is None:
            raise ValueError("A tool call requires a query.")
        return self


class ChatExchange(BaseModel):
    citations: Annotated[list[Annotated[str, StringConstraints(max_length=256)]], Field(max_length=16)] = Field(default_factory=list)
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class ChatToolCall(ToolCall):
    resolved_question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class AgentResponse(BaseModel):
    outcome: Literal["answer", "ask_for_clarification", "insufficient_evidence", "out_of_scope"]
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    citations: list[str] = Field(default_factory=list)


class CaseRoute(BaseModel):
    tool: Literal["search_documents", "lookup_records", "both", "clarify", "missing", "out_of_scope"]
    scenario: str
    query: str
    clarification: str
    quantity_sku: str = ""


class ChatCaseRoute(CaseRoute):
    document_turn: int = Field(default=0, ge=0, le=CHAT_LIMIT, strict=True)
    resolved_question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class CaseResponse(AgentResponse):
    sources: list[dict[str, str]]

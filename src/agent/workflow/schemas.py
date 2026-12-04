from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints, Field


class ToolCall(BaseModel):
    tool: Literal["search_documents", "inventory_lookup"]
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    by: Literal["name", "sku"] = "name"
    inventory_after_search: bool = False

class AgentResponse(BaseModel):
    outcome: Literal["answer", "ask_for_clarification", "insufficient_evidence"]
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    citations: list[str] = Field(default_factory=list)
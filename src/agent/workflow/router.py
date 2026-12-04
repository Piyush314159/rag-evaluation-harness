from collections.abc import Callable
from langchain_groq import ChatGroq
from pathlib import Path
from dotenv import load_dotenv

from .schemas import ToolCall


load_dotenv(Path(__file__).resolve().parents[3] / ".env")

ROUTER_PROMPT = """Call ToolCall once to record the routing decision.
For a document-only question or fact-check, choose search_documents and set
inventory_after_search to false.
When a stock question requires a policy or document to identify the product first,
choose search_documents and set inventory_after_search to true.
For search_documents, use the complete original input as query and set by to name.
For stock about a named product or known SKU, choose inventory_lookup and set
inventory_after_search to false. For a named product, use the singular product
name as query and set by to name. For a known SKU, copy it exactly and set by to sku.
For "How many Apple MacBooks are in stock?", use inventory_lookup, query
"Apple MacBook", by name, and inventory_after_search false.
For "How many of the approved onboarding laptop are in stock?", use
search_documents and inventory_after_search true."""

def make_groq_model() -> ChatGroq:
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0)

def make_model_router() -> Callable[[str], ToolCall]:
    model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    router = model.with_structured_output(ToolCall, method="function_calling")

    def choose_tool(question: str) -> ToolCall:
        decision = router.invoke([("system", ROUTER_PROMPT), ("human", question)])
        if decision.tool == "search_documents":
            return ToolCall(
                tool="search_documents",
                query=question,
                inventory_after_search=decision.inventory_after_search,
            )
        return decision
    
    return choose_tool

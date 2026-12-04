from collections.abc import Callable
from typing import NotRequired, TypedDict

from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from .schemas import AgentResponse, ToolCall
import re

SKU_PATTERN = re.compile(r"\bSKU is ([A-Z0-9]+(?:-[A-Z0-9]+)+)\b")
class AgentState(TypedDict):
    question: str
    tool_call: NotRequired[ToolCall]
    evidence: NotRequired[list[dict[str, str | int]]]
    response: NotRequired[AgentResponse]
    inventory_sku: NotRequired[str]

def build_graph(
    document_search: BaseTool,
    inventory_lookup: BaseTool,
    choose_tool: Callable[[str], ToolCall],
    write_response: Callable[[str, list[dict[str, str | int]]], AgentResponse],
):
    def route(state: AgentState) -> dict:                                       #chooses the tool based on the question and returns the route
        return {"tool_call": choose_tool(state["question"])}

    def search_documents(state: AgentState) -> dict:                            #if the tool is search _documents then run this
        call = state["tool_call"]
        hits = document_search.invoke({"query": call.query})
        return {"evidence": hits}

    def look_up_inventory(state: AgentState) -> dict:                           #if the tool is inventory_lookup then run this
        call = state["tool_call"]
        rows = inventory_lookup.invoke({"query": call.query, "by": call.by})
        return {"evidence": rows}

    def lookup_retrieved_sku(state: AgentState) -> dict:
        passages = state["evidence"]
        candidates = {
            sku
            for passage in passages
            for sku in SKU_PATTERN.findall(str(passage["excerpt"]))
        }
        if len(candidates) != 1:
            return {"evidence": passages}

        sku = candidates.pop()
        rows = inventory_lookup.invoke({"query": sku, "by": "sku"})
        return {"evidence": passages + rows, "inventory_sku": sku}
    
    def finalize(state: AgentState) -> dict:
        evidence = state["evidence"]
        if not evidence:
            return {
                "response": AgentResponse(
                    outcome="insufficient_evidence",
                    message="I could not find evidence for this request.",
                )
            }
        
        call = state["tool_call"]
        if call.inventory_after_search and not any("sku" in row for row in evidence):
            return {
                "response": AgentResponse(
                    outcome="insufficient_evidence",
                    message="I could not verify an inventory record from the retrieved documents.",
                )
            }
        
        if call.tool == "inventory_lookup" and call.by == "name" and len(evidence) > 1:
            models = " or ".join(str(row["product_name"]) for row in evidence)
            return {
                "response": AgentResponse(
                    outcome="ask_for_clarification",
                    message=f"Which model do you mean, {models}?",
                )
            }
        response = write_response(state["question"], evidence)
        allowed_ids = {
            row["passage_id"] if "passage_id" in row else row["sku"]
            for row in evidence
        }

        if not set(response.citations).issubset(allowed_ids) or (
            response.outcome == "answer" and not response.citations
        ):
            return {
                "response": AgentResponse(
                    outcome="insufficient_evidence",
                    message="I could not verify the citations for this answer.",
                )
            }

        return {"response": response}
    # Create a state graph that represents the agent's decision-making process
    graph = StateGraph(AgentState)

    # Indicates the nodes
    graph.add_node("route", route)
    graph.add_node("search_documents", search_documents)
    graph.add_node("inventory_lookup", look_up_inventory)

    # Indicates the edges
    graph.add_edge(START, "route")      #Initial edge from start to route node
    graph.add_conditional_edges(        #Intermediate edges based on the route chosen by the agent
        "route",
        lambda state: state["tool_call"].tool,
        {
            "search_documents": "search_documents",
            "inventory_lookup": "inventory_lookup",
        },
    )

    # Indicates the edges to the end node
    graph.add_node("finalize", finalize)

    # At the bottom, before return graph.compile()
    graph.add_node("lookup_retrieved_sku", lookup_retrieved_sku)
    graph.add_conditional_edges(
        "search_documents",
        lambda state: state["tool_call"].inventory_after_search,
        {True: "lookup_retrieved_sku", False: "finalize"},
    )
    graph.add_edge("lookup_retrieved_sku", "finalize")
    graph.add_edge("inventory_lookup", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()

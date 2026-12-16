from collections.abc import Callable
from typing import NotRequired, TypedDict

from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from agent.b1.tools import AmbiguousTitle, cacheable_fact, query_embedding, short_title_phrase
from agent.cache import AnswerCache, CacheKey, cache_key
from .schemas import AgentResponse, CaseRoute, ChatCaseRoute, ChatExchange, ChatToolCall, ToolCall
import re

SKU_PATTERN = re.compile(r"\bSKU is ([A-Z0-9]+(?:-[A-Z0-9]+)+)\b")
class AgentState(TypedDict):
    question: str
    history: NotRequired[list[ChatExchange]]
    tool_call: NotRequired[ToolCall | CaseRoute]
    evidence: NotRequired[list[dict[str, str | int]]]
    response: NotRequired[AgentResponse]
    inventory_sku: NotRequired[str]
    exact_quantity: NotRequired[bool]
    title_hint: NotRequired[str]
    cache_key: NotRequired[CacheKey]
    cache_hit: NotRequired[bool]


def verified_response(response: AgentResponse, evidence: list[dict[str, str | int]]) -> AgentResponse:
    allowed_ids = {row["passage_id"] if "passage_id" in row else row["sku"] for row in evidence}
    if not set(response.citations).issubset(allowed_ids) or (
        response.outcome == "answer" and not response.citations
    ):
        return AgentResponse(
            outcome="insufficient_evidence",
            message="I could not verify the citations for this answer.",
        )
    return response


def build_graph(
    document_search: BaseTool | None,
    inventory_lookup: BaseTool | None,
    choose_tool: Callable[..., ToolCall | CaseRoute],
    write_response: Callable[[str, list[dict[str, str | int]]], AgentResponse],
    *,
    record_lookup: BaseTool | None = None,
    resolve_title: Callable[[str], str | None] | None = None,
    answer_cache: AnswerCache | None = None,
    inventory_disambiguation_only: bool = False,
):
    def route(state: AgentState) -> dict:                                       #chooses the tool based on the question and returns the route
        history = state.get("history")
        if resolve_title and (not history or short_title_phrase(state["question"])):
            try:
                hint = resolve_title(state["question"])
            except AmbiguousTitle as phrase:
                return {"tool_call": CaseRoute(
                    tool="clarify", query="", scenario="",
                    clarification=f"Several posts mention “{phrase}”. Which post do you mean? "
                                  "Please share its title or another detail.",
                )}
            if hint:
                return {"title_hint": hint, "tool_call": CaseRoute(
                    tool="search_documents", query=state["question"], scenario="", clarification="",
                )}
        call = choose_tool(state["question"], history=history) if history else choose_tool(state["question"])
        if isinstance(call, ChatCaseRoute):
            return {"tool_call": call, "question": call.resolved_question}
        return {"tool_call": call}

    def select_route(state: AgentState) -> str:
        call = state["tool_call"]
        if isinstance(call, CaseRoute):
            if call.tool in {"clarify", "missing"}:
                return "finalize"
            if call.tool in {"both", "lookup_records"}:
                return "lookup_records"
        if call.tool == "search_documents" and document_search is not None:
            if isinstance(call, CaseRoute) or not call.inventory_after_search or inventory_lookup is not None:
                return "search_documents"
        if call.tool == "inventory_lookup" and inventory_lookup is not None:
            return "inventory_lookup"
        return "out_of_scope"

    def out_of_scope(state: AgentState) -> dict:
        return {
            "response": AgentResponse(
                outcome="out_of_scope",
                message="The available tools cannot complete this request.",
            )
        }

    def search_documents(state: AgentState) -> dict:                            #if the tool is search _documents then run this
        call = state["tool_call"]
        args = {"query": call.query.strip() or state["question"]}
        history = state.get("history", [])
        if "title_hint" in state:
            args["citations"] = [state["title_hint"]]
        elif (isinstance(call, ChatCaseRoute) and call.tool == "search_documents"
                and 0 < call.document_turn <= len(history)):
            hints = history[-call.document_turn].citations
            if hints:
                args["citations"] = hints
        fact = cacheable_fact(state["question"]) if answer_cache and not history and "title_hint" in state else None
        if fact:
            args["query_vector"] = query_embedding(args["query"])
        hits = document_search.invoke(args)
        result = {"evidence": state.get("evidence", []) + hits}
        if fact:
            key = cache_key(fact, state["title_hint"], args["query_vector"], hits, answer_cache.revision)
            if key:
                result["cache_key"] = key
        return result

    def lookup_records(state: AgentState) -> dict:
        return {"evidence": record_lookup.invoke({"scenario": state["tool_call"].scenario})}

    def look_up_inventory(state: AgentState) -> dict:                           #if the tool is inventory_lookup then run this
        call = state["tool_call"]
        rows = inventory_lookup.invoke({"query": call.query or "", "by": call.by})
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
        call = state["tool_call"]
        if isinstance(call, CaseRoute) and call.tool == "clarify":
            return {"response": AgentResponse(outcome="ask_for_clarification",
                message=call.clarification.strip() or "Which case or item do you mean?")}
        evidence = state.get("evidence", [])
        if not evidence:
            return {
                "response": AgentResponse(
                    outcome="insufficient_evidence",
                    message="I could not find evidence for this request.",
                )
            }
        
        if isinstance(call, CaseRoute):
            if call.tool == "lookup_records" and call.quantity_sku and not state.get("history"):
                matches = [row for row in evidence if row.get("sku") == call.quantity_sku]
                if len(matches) == 1:
                    row = matches[0]
                    return {"exact_quantity": True, "response": AgentResponse(
                        outcome="answer", citations=[row["passage_id"]],
                        message=f"The simulated inventory lists {row['quantity']} units of {row['title']} in stock.",
                    )}
            if answer_cache and "cache_key" in state:
                cached = answer_cache.lookup(state["cache_key"], evidence)
                if cached:
                    return {"response": verified_response(cached, evidence), "cache_hit": True}
            response = verified_response(write_response(state["question"], evidence), evidence)
            if response.outcome != "answer":
                return {"response": response.model_copy(update={"citations": []})}
            if call.tool == "both" and {c.startswith("B4:") for c in response.citations} != {False, True}:
                return {"response": AgentResponse(outcome="insufficient_evidence",
                    message="I could not verify both the document and the case record.")}
            return {"response": response}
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
        if inventory_disambiguation_only and call.tool == "inventory_lookup":
            return out_of_scope(state)
        question = call.resolved_question if isinstance(call, ChatToolCall) else state["question"]
        response = write_response(question, evidence)
        return {"response": verified_response(response, evidence)}
    # Create a state graph that represents the agent's decision-making process
    graph = StateGraph(AgentState)

    # Indicates the nodes
    graph.add_node("route", route)
    graph.add_node("search_documents", search_documents)
    graph.add_node("inventory_lookup", look_up_inventory)
    graph.add_node("out_of_scope", out_of_scope)

    graph.add_node("lookup_records", lookup_records)
    graph.add_conditional_edges(
        "lookup_records",
        lambda state: "search_documents" if state["tool_call"].tool == "both" and state["evidence"] else "finalize",
        ["search_documents", "finalize"],
    )

    # Indicates the edges
    graph.add_edge(START, "route")      #Initial edge from start to route node
    graph.add_conditional_edges(        #Intermediate edges based on the route chosen by the agent
        "route",
        select_route,
        {
            "search_documents": "search_documents",
            "inventory_lookup": "inventory_lookup",
            "out_of_scope": "out_of_scope",
            "lookup_records": "lookup_records",
            "finalize": "finalize",
        },
    )

    # Indicates the edges to the end node
    graph.add_node("finalize", finalize)

    # At the bottom, before return graph.compile()
    graph.add_node("lookup_retrieved_sku", lookup_retrieved_sku)
    graph.add_conditional_edges(
        "search_documents",
        lambda state: isinstance(state["tool_call"], ToolCall) and state["tool_call"].inventory_after_search,
        {True: "lookup_retrieved_sku", False: "finalize"},
    )
    graph.add_edge("lookup_retrieved_sku", "finalize")
    graph.add_edge("inventory_lookup", "finalize")
    graph.add_edge("finalize", END)
    graph.add_edge("out_of_scope", END)
    return graph.compile()

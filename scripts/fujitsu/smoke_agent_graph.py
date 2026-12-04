import json

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.tools import make_document_search
from agent.b4.inventory import make_inventory_lookup
from agent.workflow.graph import build_graph
from agent.workflow.response_writer import make_response_writer
from agent.workflow.router import make_model_router
from rageval.ingestion.chroma_store import open_store

case = load_b1_case(B1_PATH, "B1-RAGuard-8ecf42a39f54")
index_dir = PROJECT_ROOT / "indexes/fujitsu/b1"
manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
client = open_store(index_dir / "chroma")
collection = client.get_collection(manifest["collection"], embedding_function=None)

search = make_document_search(collection, case.metadata["candidate_document_ids"])
inventory = make_inventory_lookup(
    PROJECT_ROOT / "datasets/fujitsu/b4/mock.sqlite3",
    "B4-ToolEmu-ee8f5a6cdaac",
)

# Check the B1 document route.
graph = build_graph(
    search, inventory, make_model_router(), make_response_writer()
)

b1_question = (
    "What explanation does the post titled 'No- Unemployment is not really 4%' "
    "give for why the reported unemployment rate is low?"
)
result = graph.invoke({"question": b1_question})
assert result["response"].outcome == "answer", result["response"].message
assert "2551:0" in result["response"].citations
print(result["response"].message)

result = graph.invoke({"question": "How many Apple MacBooks are in stock?"})
assert {row["sku"] for row in result["evidence"]} == {"MBA-001", "MBP-001"}
assert result["response"].outcome == "ask_for_clarification"
print(result["response"].message)

print("Both live response checks passed.")

demo_path = PROJECT_ROOT / "configs/fujitsu/phase3_demos.json"
demo = json.loads(demo_path.read_text(encoding="utf-8"))["combined"]
demo_store = open_store(PROJECT_ROOT / "indexes/fujitsu/phase3_demo/chroma")
demo_collection = demo_store.get_collection(
    demo["collection"], embedding_function=None
)
demo_search = make_document_search(
    demo_collection, [demo["document"]["document_id"]]
)
demo_inventory = make_inventory_lookup(
    PROJECT_ROOT / "datasets/fujitsu/b4/mock.sqlite3",
    demo["scenario_id"],
)

combined_graph = build_graph(
    demo_search,
    demo_inventory,
    make_model_router(),
    make_response_writer(),
)
result = combined_graph.invoke({"question": demo["question"]})
assert result["tool_call"].tool == "search_documents"
assert result["tool_call"].inventory_after_search
assert result["inventory_sku"] == "MBA-001"
assert result["evidence"][-1]["quantity"] == 12
assert result["response"].outcome == "answer", result["response"].message
assert set(result["response"].citations) == {
    "onboarding-laptop-policy:0",
    "MBA-001",
}
print(result["response"].message)
print("Combined lookup passed.")

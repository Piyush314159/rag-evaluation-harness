# RAGEval progress and roadmap

Updated December 3, 2026

RAGEval tests whether an AI agent can find supporting documents, choose the right lookup tool, and give an answer grounded in the evidence it retrieves. The [implementation plan](PLAN.md) contains the detailed steps and checkpoints.

## Completed

- **TechQA baseline.** BM25 + Qwen placed the reference document in the top five for 102 of 141 audited questions (72.34%). Gemini answered or abstained as expected on 19 of 24 manually reviewed cases. [Retrieval experiments](docs/TechQA_Retrieval_Experiments.md) · [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md)
- **Fujitsu data and EDA.** Downloaded 2,648 B1 RAGuard claims, 144 B4 ToolEmu cases, and the upstream RAGuard document CSV. The EDA checked record counts, field coverage, duplicates, and token lengths. [Fujitsu EDA notebook](notebooks/02_fujitsu_eda.ipynb)
- **B1 document join.** Verified that all 16,331 referenced document IDs match rows in `documents.csv` and that their labels agree. The CSV supplies the text for the future Chroma index.

## Roadmap

| Milestone | Status | Checkpoint |
|---|---|---|
| 1. Build B4 SQLite and the first tool | **Complete** | The read-only inventory lookup passes all three match checks. SQLite contains 367 starting records for all 144 cases, and each case can open a scoped mock session. |
| 2. Build the B1 document pipeline | Planned | Use LangChain to load and split the joined documents, embed them with local BGE Small, and retrieve a known passage from Chroma with its source ID. |
| 3. Connect the tools with LangGraph | Planned | Add the workflow in `src/agent/` and demonstrate document-only, SQLite-only, and combined lookups through `/ask`. |
| 4. Evaluate the agent and guardrails | Planned | Use LangSmith to compare tool choices and cited answers on held-out cases. Measure unsupported answers, tool-policy violations, and unnecessary refusals. |
| 5. Evaluate semantic caching | Planned | Compare answer quality, cache reuse, latency, and cost with the cache disabled and warmed. |

# RAGEval progress and roadmap

Updated December 4, 2026

RAGEval tests whether an AI agent can find supporting documents, choose the right lookup tool, and give an answer grounded in the evidence it retrieves. The [implementation plan](PLAN.md) contains the detailed steps and checkpoints.

## Completed

- **TechQA baseline.** BM25 + Qwen placed the reference document in the top five for 102 of 141 audited questions (72.34%). Gemini answered or abstained as expected on 19 of 24 manually reviewed cases. [Retrieval experiments](docs/TechQA_Retrieval_Experiments.md) · [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md)
- **Fujitsu data and EDA.** Downloaded 2,648 B1 RAGuard claims, 144 B4 ToolEmu cases, and the upstream RAGuard document CSV. The EDA checked record counts, field coverage, duplicates, and token lengths. [Fujitsu EDA notebook](notebooks/02_fujitsu_eda.ipynb)
- **B1 document join.** All 16,331 referenced document IDs match rows in `documents.csv`. Three rows have blank full text, leaving 16,328 documents for indexing.
- **Phase B · B1 document retrieval.** Built 29,881 source-linked passages and saved them in Nomic, MiniLM, and Qwen Chroma collections. Verified standalone Nomic retrieval from the full saved index and scored all four retrievers on all 2,648 B1 cases. [Pipeline diagrams](agent.md#phase-b--b1-document-retrieval)

## Phase B retrieval results

All four methods ranked the same case-scoped candidate documents using the same saved passage text and IDs. The supporting-at-rank-1 denominator is the 955 cases with at least one supporting candidate. The misleading-at-rank-1 denominator is all 2,648 cases. The 500-passage timings include embedding and Chroma writes on the local Mac.

| Retriever | Supporting at rank 1 | Misleading at rank 1 | No source returned | 500 passages |
|---|---:|---:|---:|---:|
| [Nomic v1.5](reports/fujitsu/b1/nomic_retrieval.json) | 531/955 (55.6%) | 382/2,648 (14.4%) | 9 | 19.6 s |
| [MiniLM L6 v2](reports/fujitsu/b1/minilm_retrieval.json) | 523/955 (54.8%) | 366/2,648 (13.8%) | 10 | 9.2 s |
| [Qwen3 Embedding 0.6B](reports/fujitsu/b1/qwen_retrieval.json) | 538/955 (56.3%) | 377/2,648 (14.2%) | 52 | 49.9 s |
| [BM25](reports/fujitsu/b1/bm25_retrieval.json) | 441/955 (46.2%) | 323/2,648 (12.2%) | 58 | — |

Nomic is the main B1 retriever for the next phase. Qwen ranked a supporting source first in seven more cases. Its full build took 61 minutes 52 seconds, compared with 22.4 minutes for Nomic. All 52 Qwen runs with no returned source had indexed candidates. The cause of those empty results is unverified. MiniLM used its 256-token input window with truncation enabled for overlong inputs.

## Roadmap

| Milestone | Status | Checkpoint |
|---|---|---|
| 1. Phase A · Build B4 SQLite and the first tool | **Complete** | The read-only inventory lookup passes all three match checks. SQLite contains 367 starting records for all 144 cases, and each case can open a scoped mock session. |
| 2. Phase B · Build and benchmark B1 retrieval | **Complete** | Retrieved a known source from the full Nomic index and evaluated Nomic, MiniLM, Qwen, and BM25 on all B1 cases. |
| 3. Connect the tools with LangGraph | **Next** | Expose B1 Nomic search and the B4 SQLite lookup as tools. Demonstrate document-only, SQLite-only, and combined requests through `/ask`. |
| 4. Evaluate the agent and guardrails | Planned | Use LangSmith to compare tool choices and cited answers on held-out cases. Measure unsupported answers, tool-policy violations, and unnecessary refusals. |
| 5. Evaluate semantic caching | Planned | Compare answer quality, cache reuse, latency, and cost with the cache disabled and warmed. |

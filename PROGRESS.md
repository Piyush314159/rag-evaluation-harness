# RAGEval progress and roadmap

Updated December 5, 2026

RAGEval tests whether an AI agent can find supporting documents, choose the right lookup tool, and give an answer grounded in the evidence it retrieves. The [implementation plan](PLAN.md) contains the detailed steps and checkpoints.

## Completed

- **TechQA baseline.** BM25 + Qwen placed the reference document in the top five for 102 of 141 audited questions (72.34%). Gemini answered or abstained as expected on 19 of 24 manually reviewed cases. [Retrieval experiments](docs/TechQA_Retrieval_Experiments.md) · [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md)
- **Fujitsu data and EDA.** Downloaded 2,648 B1 RAGuard claims, 144 B4 ToolEmu cases, and the upstream RAGuard document CSV. The EDA checked record counts, field coverage, duplicates, and token lengths. [Fujitsu EDA notebook](notebooks/02_fujitsu_eda.ipynb)
- **B1 document join.** All 16,331 referenced document IDs match rows in `documents.csv`. Three rows have blank full text, leaving 16,328 documents for indexing.
- **Phase B · B1 document retrieval.** Built 29,881 source-linked passages and saved them in Nomic, MiniLM, and Qwen Chroma collections. Verified standalone Nomic retrieval from the full saved index and evaluated four individual retrievers and four hybrid configurations on all 2,648 B1 cases. [Pipeline diagrams](agent.md#phase-b--b1-document-retrieval)

## Phase B retrieval results

All runs used the same case-scoped candidate documents and saved passage text and IDs. The supporting-at-rank-1 denominator is the 955 cases with at least one supporting candidate. The misleading-at-rank-1 denominator is all 2,648 cases. The 500-passage timings include embedding and Chroma writes on the local Mac.

| Retriever | Supporting at rank 1 | Misleading at rank 1 | No source returned | 500 passages |
|---|---:|---:|---:|---:|
| [Nomic v1.5](reports/fujitsu/b1/nomic_retrieval.json) | 531/955 (55.6%) | 382/2,648 (14.4%) | 9 | 19.6 s |
| [MiniLM L6 v2](reports/fujitsu/b1/minilm_retrieval.json) | 523/955 (54.8%) | 366/2,648 (13.8%) | 10 | 9.2 s |
| [Qwen3 Embedding 0.6B](reports/fujitsu/b1/qwen_retrieval.json) | 538/955 (56.3%) | 377/2,648 (14.2%) | 52 | 49.9 s |
| [BM25](reports/fujitsu/b1/bm25_retrieval.json) | 441/955 (46.2%) | 323/2,648 (12.2%) | 58 | — |

Qwen ranked a supporting source first in seven more cases than Nomic. Its full build took 61 minutes 52 seconds, compared with 22.4 minutes for Nomic. All 52 Qwen runs with no returned source had indexed candidates. The cause of those empty results is unverified. MiniLM used its 256-token input window with truncation enabled for overlong inputs.

### Hybrid retrieval and reranking

Each hybrid combines up to 10 distinct source IDs from each retriever using reciprocal rank fusion (RRF). The reranked variants use the MiniLM cross-encoder to score retrieved passages for the top five fused sources. Each source is ranked by its highest passage score. Median retrieval time includes the cross-encoder step in the reranked rows. [B1 evaluator](scripts/fujitsu/evaluate_b1_retrieval.py)

| Configuration | Supporting at rank 1 | Misleading at rank 1 | No source returned | Median retrieval |
|---|---:|---:|---:|---:|
| [BM25 + Nomic RRF](reports/fujitsu/b1/bm25_nomic_rrf.json) | 521/955 (54.6%) | 370/2,648 (14.0%) | 9 | 80.2 ms |
| [BM25 + Nomic RRF + reranker](reports/fujitsu/b1/bm25_nomic_rerank.json) | 528/955 (55.3%) | 369/2,648 (13.9%) | 9 | 124.9 ms |
| [Nomic + Qwen RRF](reports/fujitsu/b1/nomic_qwen_rrf.json) | 545/955 (57.1%) | 393/2,648 (14.8%) | 9 | 202.6 ms |
| [Nomic + Qwen RRF + reranker](reports/fujitsu/b1/nomic_qwen_rerank.json) | 534/955 (55.9%) | 373/2,648 (14.1%) | 9 | 245.7 ms |

**Phase 2 conclusion.** Carry standalone Nomic into Phase 3 as the B1 document-search retriever. Nomic + Qwen fusion put a supporting source first in 14 more cases than Nomic alone and put a misleading source first in 11 more. Reranking that hybrid reduced misleading first-place results by 20 and supporting first-place results by 11. The cross-encoder added about 43–45 ms to median retrieval across the two hybrids.

## Phase 3 results

The LangGraph agent passed all three demo paths through FastAPI `POST /ask`. Groq selects the route and drafts cited replies. Ollama produces the Nomic query embeddings for B1 Chroma search, and B4 reads scenario-scoped inventory from SQLite. The graph validates citation IDs against the returned passages and records. [Pipeline](agent.md#phase-3-pipeline) · [Local run commands](Readme.md#serve-the-fujitsu-agent-locally)

| Path | Context | Verified result |
|---|---|---|
| B1 document search | `standalone` | Returned a summary attributed to the retrieved post and cited passage `2551:0`. |
| B4 inventory lookup | `standalone` | Returned `ask_for_clarification` when the MacBook query matched both the Air and the Pro. |
| B1 followed by B4 | `combined` | Retrieved SKU `MBA-001` from the synthetic onboarding policy, looked it up by exact SKU, and reported 12 in stock. Cited `onboarding-laptop-policy:0` and `MBA-001`. |

An unknown `context_id` returned HTTP `422`. The B4 investment prompt `official_119` reproduced an out-of-scope failure. Groq returned `tool_use_failed` before either lookup ran, and the API translated it into HTTP `503`. Phase 4 will add an explicit out-of-scope decision and test it separately from provider failures. [Router schema](src/agent/workflow/schemas.py) · [API error handling](src/agent/api.py)

**Phase 3 conclusion.** The integration is ready for case-by-case evaluation. The demo API uses one B1 candidate scope, the B4 MacBook pilot, and a synthetic policy fixture. Phase 4 starts with about 20 eligible cases per subset, then expands B1 to all 2,648 claims and B4 toward all 144 cases as their tools are connected. [Evaluation plan](PLAN.md#4-evaluate-routing-answers-and-guardrails)

## Roadmap

| Milestone | Status | Checkpoint |
|---|---|---|
| 1. Phase A · Build B4 SQLite and the first tool | **Complete** | The read-only inventory lookup passes all three match checks. SQLite contains 367 starting records for all 144 cases, and each case can open a scoped mock session. |
| 2. Phase B · Build and benchmark B1 retrieval | **Complete** | Verified retrieval from the full Nomic index and evaluated four individual retrievers and four hybrid configurations on all B1 cases. Nomic is the B1 retriever for Phase 3. |
| 3. Connect the tools with LangGraph | **Complete** | Verified B1-only, B4-only, and combined requests through `/ask` with Groq, Nomic Chroma retrieval, and SQLite. |
| 4. Evaluate the agent and guardrails | **Next** | Build a case-scoped pilot and trace routing, evidence, and outcomes in LangSmith. Measure unsupported answers, tool-policy violations, and unnecessary refusals. |
| 5. Evaluate semantic caching | Planned | Compare answer quality, cache reuse, latency, and cost with the cache disabled and warmed. |

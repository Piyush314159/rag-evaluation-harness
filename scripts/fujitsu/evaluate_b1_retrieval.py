import argparse
import ast
import json
from itertools import islice
from pathlib import Path

from langchain_core.documents import Document

from agent.b1.cases import B1_PATH, PROJECT_ROOT
from statistics import median
from time import perf_counter

from agent.b1.retrieval import rank_bm25_sources, rank_dense_sources, search_b1_case
from rageval.retrieval.fusion import reciprocal_rank_fusion
from rageval.ingestion.chroma_store import open_store
from agent.b1.embeddings import embed_minilm_query, embed_nomic_query, embed_qwen_query

from rageval.retrieval.bm25 import BM25
from rageval.retrieval.reranking import MAX_TOKENS, rerank_documents


def format_rate(hits: int, total: int) -> str:
    percentage = f"{hits / total:.1%}" if total else "n/a"
    return f"{hits:,}/{total:,} ({percentage})"

def bm25_top_source(collection, claim: str, candidate_ids: list[int]) -> str | None:
    passages = collection.get(
        where={"document_id": {"$in": [str(doc_id) for doc_id in candidate_ids]}},
        include=["documents", "metadatas"],
    )
    if not passages["ids"]:
        return None

    index = BM25(zip(passages["ids"], passages["documents"], strict=True))
    groups = {
        passage_id: metadata["document_id"]
        for passage_id, metadata in zip(
            passages["ids"], passages["metadatas"], strict=True
        )
    }
    hits = index.search_grouped(claim, groups, k=1)
    return hits[0].filename if hits else None

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def rerank_shortlist(model, claim, shortlist, first, second):
    if not shortlist:
        return []

    texts = {}
    source_by_passage = {}

    for source_id in shortlist:
        for ranking in (first, second):
            if source_id in ranking:
                passage = ranking[source_id]
                passage_id = passage.metadata["passage_id"]
                texts[passage_id] = passage.page_content
                source_by_passage[passage_id] = source_id

    ranked_passages, _, _ = rerank_documents(model, claim, texts, passages=True)
    return list(dict.fromkeys(source_by_passage[pid] for pid in ranked_passages))

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B1 Nomic retrieval.")
    parser.add_argument("--limit", type=int, help="Score only the first N cases.")
    parser.add_argument("--output", type=Path, help="Save a per-case JSON report.")
    parser.add_argument(
        "--retriever",
        choices=("nomic", "bm25", "minilm", "qwen", "bm25-nomic", "nomic-qwen"),
        default="nomic",
    )
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    index_dir = PROJECT_ROOT / "indexes/fujitsu/b1"
    retrievers = {
        "nomic": ("manifest.json", embed_nomic_query),
        "bm25": ("manifest.json", None),
        "minilm": ("minilm_manifest.json", embed_minilm_query),
        "qwen": ("qwen_manifest.json", embed_qwen_query),
        "bm25-nomic": ("manifest.json", None),
        "nomic-qwen": ("manifest.json", None),
    }
    manifest_name, embed_query = retrievers[args.retriever]
    manifest = json.loads((index_dir / manifest_name).read_text(encoding="utf-8"))
    client = open_store(index_dir / "chroma")
    collection = client.get_collection(manifest["collection"], embedding_function=None)

    saved_count = collection.count()
    if saved_count != manifest["records"]:
        raise RuntimeError(
            f"Expected {manifest['records']:,} passages, found {saved_count:,}."
        )
    print(f"Opened {manifest['collection']} with {saved_count:,} passages", flush=True)

    qwen_collection = None
    if args.retriever == "nomic-qwen":
        qwen_manifest = json.loads(
            (index_dir / "qwen_manifest.json").read_text(encoding="utf-8")
        )
        qwen_collection = client.get_collection(
            qwen_manifest["collection"], embedding_function=None
        )
        if qwen_collection.count() != saved_count:
            raise RuntimeError("The Nomic and Qwen passage counts differ.")

    reranker = None
    if args.rerank:
        if args.retriever not in ("bm25-nomic", "nomic-qwen"):
            parser.error("--rerank requires bm25-nomic or nomic-qwen")

        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder(
            RERANKER_MODEL,
            revision=RERANKER_REVISION,
            max_length=MAX_TOKENS,
            local_files_only=True,
        )
        print(f"Reranking the top 5 sources with {RERANKER_MODEL}", flush=True)
    
    scored = []
    with B1_PATH.open(encoding="utf-8") as file:
        records = (json.loads(line) for line in file if line.strip())
        for record in islice(records, args.limit):
            candidate_ids = json.loads(record["document_ids"])
            labels = ast.literal_eval(record["document_labels"])
            labels_by_id = dict(zip(map(str, candidate_ids), labels, strict=True))

            case = Document(
                page_content=record["user_query"],
                metadata={
                    "case_id": record["id"],
                    "candidate_document_ids": candidate_ids,
                },
            )
            started = perf_counter()

            if args.retriever == "bm25":
                top_id = bm25_top_source(collection, case.page_content, candidate_ids)
            elif args.retriever in ("bm25-nomic", "nomic-qwen"):
                nomic = rank_dense_sources(collection, case)
                if args.retriever == "bm25-nomic":
                    other = rank_bm25_sources(collection, case)
                else:
                    other = rank_dense_sources(
                        qwen_collection, case, embed_query=embed_qwen_query
                    )

                fused = reciprocal_rank_fusion(list(nomic), list(other))[:5]
                if reranker is not None:
                    fused = rerank_shortlist(
                        reranker, case.page_content, fused, nomic, other
                    )
                top_id = fused[0] if fused else None
            else:
                results = search_b1_case(collection, case, embed_query=embed_query)
                hits = results["metadatas"][0]
                top_id = hits[0]["document_id"] if hits else None

            retrieval_ms = (perf_counter() - started) * 1000
            top_label = labels_by_id[top_id] if top_id is not None else None

            scored.append({
                "case_id": record["id"],
                "supporting_evidence_available": "supporting" in labels,
                "top_document_id": top_id,
                "top_document_label": top_label,
                "retrieval_ms": retrieval_ms
            })

            if len(scored) % 100 == 0:
                print(f"Scored {len(scored):,} cases", flush=True)

    total = len(scored)
    support_available = sum(row["supporting_evidence_available"] for row in scored)
    supporting_first = sum(row["top_document_label"] == "supporting" for row in scored)
    misleading_first = sum(row["top_document_label"] == "misleading" for row in scored)

    print(f"Cases evaluated: {total:,}")
    print(f"Supporting evidence available: {format_rate(support_available, total)}")
    print(f"Supporting at rank 1: {format_rate(supporting_first, support_available)}")
    print(f"Misleading at rank 1: {format_rate(misleading_first, total)}")
    no_source = sum(row["top_document_id"] is None for row in scored)
    median_ms = median(row["retrieval_ms"] for row in scored)
    print(f"No source returned: {no_source:,}")
    print(f"Median retrieval time: {median_ms:.1f} ms")

    if args.output:
        report = {
            "index": manifest,
            "cases_evaluated": total,
            "cases_with_supporting_evidence": support_available,
            "supporting_at_1": supporting_first,
            "misleading_at_1": misleading_first,
            "results": scored,
            "retriever": args.retriever,
            "reranker": RERANKER_MODEL if args.rerank else None,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
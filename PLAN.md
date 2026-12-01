# RAGEval project plan

Build and evaluate a cited technical-support assistant on TechQA, then apply it to SuperKEKB injection tuning and Belle II detector background. The final research question is whether a historically feasible parameter setting, revalidated after an interruption, helps constrained Bayesian optimization (BO) restore injection efficiency in fewer trials while respecting the background limit.

## Data and evaluation protocol

- **NVIDIA TechQA-RAG-Eval** supplies the shared technical-support corpus. The local download contains 28,481 text documents and 910 labeled questions (610 answerable and 300 unanswerable). All 610 reference filenames match corpus files. The dataset card lists 908 records. Use TRAIN questions for development and freeze the 141 audited, answerable DEV question IDs for retrieval comparisons. Index the shared corpus and keep per-question reference contexts on the evaluation side. Record the dataset revision alongside the local file digests. [Dataset card](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval)
- **Accelerator documentation** covers SuperKEKB injection controls and tuning studies, Belle II detector background and constraints, and the project's BO reports and trial ledgers. Use EPICS Base documentation for controls-software questions. Pin two EPICS releases for version-specific cases. For each reference, record the source, version or date, section, passage, and whether it describes machine measurements or a simulation. Start with 25 expert-checked questions and grow toward 100 across exact terms, paraphrases, multi-section evidence, ambiguity, and unanswerable cases. Keep related questions together when splitting the benchmark. [EPICS Base docs](https://docs.epics-controls.org/projects/base/en/latest/) · [EPICS releases](https://epics-controls.org/resources-and-support/base/epics-7/)
- Each eval record should contain a question ID, question, split, expected behavior (`answer`, `abstain`, or `clarify`), reference answer where applicable, evidence references, and case tags. Use stable document or passage references so labels survive rechunking. Score TechQA at document level where labels identify files, and score EPICS at passage level where the benchmark specifies evidence spans.

## Milestones

| Phase | Build | Done when |
|---|---|---|
| 1. Compare retrievers on TechQA | Start with the completed BM25 run. Evaluate one pretrained dense embedding model, then a second, then hybrid retrieval combining BM25 and dense rankings. Keep the corpus, document-level scoring, eligible question IDs, and cutoff fixed. | Report Recall@5 and the question IDs each method gained or lost relative to BM25. Record the model revision and how each encoder handles long documents. |
| 2. Improve retrieval and answers | Inspect misses, test chunking and reranking one change at a time, then add an LLM that answers with citations. Hold the generator and prompt fixed when comparing retrieval changes. | Compare retrieval, answer correctness, citation support, latency, and cost. Replay failures with the reference evidence supplied to distinguish retrieval errors from generation errors. |
| 3. Evaluate on accelerator documentation | Index the SuperKEKB, Belle II, EPICS, and project sources. Evaluate the selected configuration on held-out domain questions and serve a cited demo through FastAPI. | A reviewer can inspect the source passage, distinguish published machine measurements from synthetic results, and reproduce a comparison. Run a deterministic retrieval check in GitHub Actions and full LLM scoring separately. |
| 4. Test post-abort efficiency recovery | After a simulated abort and restart, compare fresh-start constrained BO with constrained BO initialized from a revalidated historical setting. | On matched scenarios, report the fraction of runs that recover, trials and elapsed time to recovery, and background-limit violations. |

## Recovery experiment

Before each simulated interruption, record the stable, feasible parameter settings, injection efficiency, background, and machine-state readouts. Introduce a controlled change in the response at restart. Include scenarios where the old setting still works and scenarios where it performs poorly.

Run both BO strategies with the same post-restart state, noise seeds, parameter bounds, step limits, and trial budget. Count revalidation measurements against the budget. Define recovery before running the comparison: efficiency must return within a chosen tolerance of its pre-abort baseline and background must satisfy the limit for a specified number of consecutive measurements. Record runs that exhaust the budget as unsuccessful.

RAG retrieves documentation and historical records that support a candidate choice. BO selects parameter trials from numerical measurements. Initial results apply to the simulator. Evaluating actual SuperKEKB recovery requires time-aligned pre-abort conditions, post-restart measurements, parameter changes, efficiency, and background from real events.

## Metrics and portfolio deliverables

- **Retrieval** measures evidence Recall@5 on answerable cases. Report evidence coverage separately for questions that need multiple passages.
- **Answer quality** measures correctness, citation support, and correct abstention or clarification on the matching case types. Calibrate any LLM grader against a human-reviewed sample.
- **Operational cost** tracks p95 latency and estimated cost per 100 queries under a recorded model, pricing basis, and workload. Capture component timings and token usage for debugging.
- **Portfolio** includes a reproducible README, a deployed accelerator-documentation demo, a held-out comparison table, and one failure walkthrough showing the evidence, change, measured result, and trade-off. Set regression thresholds after measuring the baseline.

**Current result and next step.** The whole-document TechQA comparison is complete. BM25 and BGE each found 91 of 141 reference files at rank 5 or better. On identical Qwen candidates, Qwen alone and BM25 + Qwen RRF each found 102, and BGE + Qwen RRF found 101. The BM25 + Qwen pool covered 128 questions, compared with 126 for BGE + Qwen. The BM25 + Qwen pool contained the right file for 26 questions whose fused rank was below fifth. Next, evaluate a reranker on the BM25 + Qwen candidate pool. The [retrieval experiment log](docs/TechQA_Retrieval_Experiments.md) documents the results, failure cases, and commands.

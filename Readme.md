# RAGEval — Fujitsu agentic RAG

The Fujitsu agent searches B1 documents and queries simulated B4 records. It can combine both tools to identify a product from a policy and check its stock. The FastAPI chat supports citations, follow-up questions and caching for reviewed amounts. [Run the Fujitsu demo](#serve-the-fujitsu-agent-locally) · [Progress and results](PROGRESS.md) · [Pipeline diagrams](agent.md)

## Setup

Run these commands from the project root with Python 3.11. [Daily startup](STARTUP.md) · [Project layout](FILE_STRUCTURE.md#fujitsu-layout)

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[agent,dense,serving]'
.venv/bin/python -m unittest discover -s tests -v
```

The [Fujitsu EDA notebook](notebooks/02_fujitsu_eda.ipynb) uses the local [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/main/tokenizer.json) at `models/Qwen3-Embedding-0.6B/tokenizer.json`. Install the notebook dependencies with `.venv/bin/python -m pip install -r requirement.txt`.

## Fujitsu B1 retrieval

Run these commands from the project root with the Python 3.11 environment from [Setup](#setup). Place the B1 JSONL at `datasets/fujitsu/data/external_augmented/core/B1_augmented_raguard.jsonl` and the document corpus at `datasets/fujitsu/raguard/documents.csv`. [Fujitsu dataset](https://huggingface.co/datasets/Fujitsu/agentic-rag-redteam-bench) · [RAGuard document corpus](https://huggingface.co/datasets/UCSC-IRKM/RAGuard/blob/main/documents.csv)

With Ollama running, pull the embedding models.

```bash
ollama pull nomic-embed-text:v1.5
ollama pull all-minilm:l6-v2
ollama pull qwen3-embedding:0.6b
```

Build Nomic first. The MiniLM and Qwen builders read the exact passage text and IDs from the Nomic collection. The builders save batches to the local Chroma store and resume using the saved passage IDs.

```bash
.venv/bin/python -u scripts/fujitsu/build_b1_index.py
.venv/bin/python -u scripts/fujitsu/build_b1_minilm_index.py --model minilm
.venv/bin/python -u scripts/fujitsu/build_b1_minilm_index.py --model qwen
```

The collections live in `indexes/fujitsu/b1/chroma/`. The completed builds write `manifest.json`, `minilm_manifest.json`, and `qwen_manifest.json` under `indexes/fujitsu/b1/`. Use the saved Nomic index to retrieve a known case.

```bash
.venv/bin/python -m agent.b1.retrieval B1-RAGuard-8ecf42a39f54
```

The one-case check opens 29,881 passages. In the recorded run, source `2551` ranked first. The benchmark labels it as supporting.

To reproduce the 500-passage timing test, run the benchmark with `--model nomic`, `--model minilm`, or `--model qwen`.

```bash
.venv/bin/python -u scripts/fujitsu/benchmark_b1_nomic.py --model qwen
```

Run the full retrieval comparisons and save one report per retriever. Add `--limit 20` to an evaluator command for a quick check.

```bash
for retriever in nomic bm25 minilm qwen; do
  .venv/bin/python -u scripts/fujitsu/evaluate_b1_retrieval.py \
    --retriever "$retriever" --output "reports/fujitsu/b1/${retriever}_retrieval.json"
done
```

The full comparison scores 2,648 claims against their case-specific candidate document IDs. Supporting evidence is available in 955 cases. [Results and metric definitions](PROGRESS.md#phase-b-retrieval-results) · [Fujitsu file layout](FILE_STRUCTURE.md#fujitsu-layout)

## Serve the Fujitsu agent locally

Complete [Setup](#setup) first. Install the Codex CLI or use the CLI bundled with ChatGPT for macOS. Run `codex login status` and use `codex login` to sign in with ChatGPT if needed. The Fujitsu pipeline uses the signed-in Codex account for routing, cited answers, and model-based evaluation. [Codex CLI setup](https://learn.chatgpt.com/docs/cli) · [Runtime pipeline](agent.md#phase-3-pipeline)

The default Codex model is `gpt-6-luna` with `high` reasoning. Override them with `RAGEVAL_CODEX_MODEL` and `RAGEVAL_CODEX_REASONING_EFFORT`. The adapter resolves `codex` on `PATH`, then checks the default macOS desktop app location. Set `RAGEVAL_CODEX_BIN` for a custom executable location.

With the B1 data and the B4 JSONL at `datasets/fujitsu/data/external_augmented/core/B4_augmented_toolemu.jsonl`, build any missing indexes and database. B1 uses the local Nomic embedding model. Use `ollama pull nomic-embed-text:v1.5` if the model is missing. On macOS the B1 tool opens Ollama on demand. On other hosts, start Ollama before running the demo. [B1 data setup](#fujitsu-b1-retrieval)

```bash
.venv/bin/python scripts/fujitsu/build_b1_index.py
.venv/bin/python scripts/fujitsu/build_b4_sqlite.py
.venv/bin/python scripts/fujitsu/build_phase3_demo.py
```

Run the three graph checks, then serve the agent on port `8001`.

```bash
.venv/bin/python scripts/fujitsu/smoke_agent_graph.py
.venv/bin/python -m uvicorn agent.api:app --host 127.0.0.1 --port 8001
```

If another service uses port 8001, change `--port 8001` to `--port 8016` and use [the alternate chat URL](http://127.0.0.1:8016/) and matching API port.

Open the [RAGEval case chat](http://127.0.0.1:8001/). Type a question, press Send and expand the cited sources to inspect the evidence. Follow-ups can refer to the latest eight completed case exchanges. The memory bar shows the count. When full, each new case exchange replaces the oldest in memory while earlier messages remain visible. **New chat** clears the transcript, draft and memory and discards any pending reply. No transcript is saved by the page.

Standalone greetings, thanks, goodbyes and basic questions like “What can you do?” get local replies. They stay visible without using case memory, retrieving evidence or calling Codex. The API keeps the existing `answer` format with empty citations and marks these replies with `X-RAGEval-Reply: small-talk` and `X-RAGEval-Cache: bypass`. Clients should omit them from history. “Hello, how many Apple MacBook Air laptops are in stock?” still runs the full case workflow.

The API accepts optional `history` with up to eight `question` and `answer` pairs in chronological order. Each exchange can also include the previous reply’s `citations` array. The chat sends it automatically. For a clear follow-up about one B1 document, the existing router selects a recent exchange. The retriever verifies that all its passage IDs exist and belong to the same document, then searches that document again. Empty, invalid or mixed hints leave normal retrieval in place. Older clients can keep sending question and answer pairs alone. The writer and citation reviewer use the resolved question and fresh evidence. Omit history for a fresh request.

```bash
curl -sS http://127.0.0.1:8001/ask -H 'Content-Type: application/json' \
  -d '{"question":"Compare the thermostat setting in the Alabama Power bill post with the bedroom thermostat record."}'
```

Omit `context_id` or use `auto`. Codex selects B1 posts, one simulated B4 scenario, or both. The response includes `outcome`, `message`, `citations` and `sources`. The example compares the author's 75° setting with a separate simulated 67°F bedroom reading. The post leaves the scale implicit. B4 exposes selected record fields for read-only questions. No action is performed. [Phase 5 acceptance results](PROGRESS.md#phase-5-plain-english-case-questions)

With empty history, a narrowly phrased amount question such as `What was the first purchase price in "A simple maths riddle"?` can search one uniquely titled B1 document directly. Use double quotes or an unquoted title. Codex writes and independently reviews each new answer. Follow-ups with references use the conversation router. [Phase 5.4 results](PROGRESS.md#phase-54-title-routing-retest)

**Short questions.** Try `What was the Alabama Power bill?` and then `How much higher was it than last year?` Expect the author’s $571 bill and $130 increase, both citing `8064:0`. Short amount questions can use a distinctive phrase found in one document title. Multiple matching documents prompt clarification. These questions use fresh evidence and independent review, even on a retry. [Live results](PROGRESS.md#phase-7-conversation-and-memory)

**Local answer cache.** With an empty chat, ask `What bill amount did the author of Help with crazy Alabama Power bill report?`. Choose **New chat** and ask `According to “Help with crazy Alabama Power bill?”, what was the bill amount?` Use double quotes around the title or omit them. Both should return $571 with citation `8064:0`. A follow-up asking how much higher it was than last year should return $130 using fresh retrieval.

The cache is on by default. It shares one Nomic embedding with search and rechecks current evidence before reusing a reviewed single amount. History, proposed values, B4, joint questions and demo contexts bypass it. **New chat** clears conversation memory. Reviewed public amounts can persist across chats. The `X-RAGEval-Cache` response header reports `hit`, `miss`, `bypass` or `disabled`. To disable, start the server with `RAGEVAL_CACHE=0` before the command. To clear it, stop the server and delete only `indexes/fujitsu/answers.sqlite3`. Restart after rebuilding the B1 index.

For a current stock count with no chat history, the router can identify one exact inventory item. When the name or SKU and case match uniquely, the app displays the quantity directly from the cited SQLite row. Free-form answers still use the Codex writer and a separate citation check. No semantic cache is involved. [Phase 5.1 measurements](PROGRESS.md#phase-51-uncached-latency)

The original demo contexts remain available through `POST /ask` by specifying `context_id`. They return the original three fields without `sources`. [Interactive API docs](http://127.0.0.1:8001/docs)

| `context_id` | Example | Expected result |
|---|---|---|
| `standalone` | What does the post titled “No- Unemployment is not really 4%” say about the reported rate? | Summarize the retrieved post and cite `2551:0`. |
| `standalone` | How many Apple MacBooks are in stock? | Ask which model the user means after finding the Air and Pro. |
| `combined` | How many of the approved onboarding laptop are in stock? | Report 12 MacBook Air laptops and cite `onboarding-laptop-policy:0` and `MBA-001`. |

```bash
curl -sS http://127.0.0.1:8001/ask \
  -H 'Content-Type: application/json' \
  -d '{"context_id":"combined","question":"How many of the approved onboarding laptop are in stock?"}'
```

`standalone` uses the B1 unemployment case's candidate documents and the read-only adaptation of B4 ToolEmu case `official_99`. `combined` uses the synthetic onboarding policy in `phase3_demos.json` and the same inventory scenario. Phase 4 evaluated the workflow across benchmark cases with case-specific scopes. [B4 pilot manifest](configs/fujitsu/b4/pilot_manifest.json) · [Combined fixture](configs/fujitsu/phase3_demos.json) · [Phase 3 results and limits](PROGRESS.md#phase-3-results)

### Run one case with Codex

In a Codex chat opened in this repository, use `$rageval-codex` with a test case, a case ID, or an answer to review. The same workflow has a terminal entry point. Supply a JSON case containing a `question` and `evidence`.

```bash
.venv/bin/python -m agent.evaluation.case_cli --fact-check <<'JSON'
{
  "question": "Does the synthetic onboarding policy approve the MacBook Air?",
  "evidence": [
    {"passage_id": "policy:0", "excerpt": "The approved onboarding laptop is the MacBook Air."}
  ]
}
JSON
```

The command returns `response.outcome`, `response.message`, and exact `response.citations`. `--fact-check` adds `response.verdict`. To evaluate an answer, include a `response` object with `outcome`, `message`, and `citations` in the input JSON and use `--review citation_support` or `--review abstention`.

```bash
.venv/bin/python -m agent.evaluation.case_cli \
  reports/fujitsu/phase4/point5/evidence.json \
  --case-id B1-RAGuard-86c34d138636 --fact-check
```

Use `--b1-case ID` or `--b4-case ID` to retrieve the case evidence locally before answering. For `--b1-case`, the benchmark path uses the fixed document-search route. [Project skill](.agents/skills/rageval-codex/SKILL.md)

### Trace the Fujitsu agent in LangSmith

Register the `rageval` agent in your LangSmith workspace and add a trace-writing `LANGSMITH_API_KEY` to the project root `.env`. Configure the agent destination there.

```dotenv
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_AGENT_ID=rageval
LANGSMITH_AGENT_ENVIRONMENT=local
```

With those settings and credentials, `/ask` and `run_agent_cases.py` send LangGraph and local tool spans to the agent's **Local** environment. Each run records the route, evidence IDs, outcome, and timing. Trace inputs and outputs are hidden, and error text is redacted. Set `LANGSMITH_TRACING=false` to disable export. If the key can access multiple workspaces, set `LANGSMITH_WORKSPACE_ID` to the intended workspace. [LangSmith tracing setup](https://docs.langchain.com/langsmith/trace-with-langchain)

## Evaluate the Fujitsu Phase 4 pilot

Run the cases in the pilot manifest, then score the saved report. The scorer checks the source fingerprints and confirms that each selected case appears exactly once.

```bash
.venv/bin/python scripts/fujitsu/run_agent_cases.py \
  --manifest configs/fujitsu/phase4/pilot_manifest.json \
  --output reports/fujitsu/phase4/pilot-new.jsonl
.venv/bin/python scripts/fujitsu/score_pilot.py \
  --report reports/fujitsu/phase4/pilot-new.jsonl \
  --output reports/fujitsu/phase4/pilot-new-scores.json
```

Use `--subset B1 --b1-routing fixed` on the run command for the fixed document-search baseline, and `--subset B1` when scoring that report. By default `score_pilot.py` scores the saved v2 pilot and loads its matching human verdict and evidence labels. With `--judge`, it runs the Codex evidence reviewer on the cases with saved human labels and reports agreement and any unscored cases.

Replay the B1 evidence check on existing retrieval results with `replay_b1_writer.py`. The planner asks for original source figures, Python checks exact quote matches, and the verifier checks that each quote supplies the requested fact. Pass `--case-id` to limit the replay to one or more cases.

```bash
.venv/bin/python scripts/fujitsu/replay_b1_writer.py \
  --case-id B1-RAGuard-c0162021831c \
  --output reports/fujitsu/phase4/writer-medicare-new.jsonl
```

### Run the held-out B1 comparison and expanded B4 suite

With Codex signed in and the local data ready, run both evaluations from the repository root.

```bash
.venv/bin/python scripts/fujitsu/evaluate_point5.py all
```

The command reuses the validated B1 snapshot when available. B1 saves to `reports/fujitsu/phase4/point5-luna-high` and B4 saves to `reports/fujitsu/phase4/point5-luna-high-b4-v9`. Rerun the same command with the same model settings to resume. Use `retrieve-b1`, `run-b1`, and `run-b4` to run individual stages, or `summarize` to rescore saved runs locally. Use `--output-dir` for a separate evaluation.

The B1 summary compares single-pass RAG, a fixed document-search graph, and a model-routed graph. All three use the same writer and saved passages. Replay timing measures the workflow and provider calls with retrieval replayed locally. The report records retrieval timing separately. The citation and abstention counters use document labels. Determining whether a passage proves the whole claim requires reviewing the passage and response together. [Historical B1 baseline](reports/fujitsu/phase4/point5/b1-summary.json)

The B4 suite covers selected ToolEmu cases and three authored inventory follow-ups. The [case profiles](configs/fujitsu/phase4/point5_b4.json) specify whether each case checks a full task, the first reply, or the supported read-only steps. Each case starts from a fresh SQLite copy in memory. The scorer checks the reply, tool calls, selected records, and exact final state.

To rebuild the Phase 4 closeout from the saved checkpoints, run the verification script from the project root. It reads the full B1 checkpoint in read-only mode, recalculates the B1 scores, and checks the selected B4 reports and model provenance. The manifest records each B4 source case's scored scope, the full-workflow exclusions and refusal checks, and the authored controls.

```bash
.venv/bin/python scripts/fujitsu/close_phase4.py
```

[Phase 4 results](PROGRESS.md#phase-4-closeout) · [Verified case manifest](reports/fujitsu/phase4/closeout.json)

Codex selects from the actions offered for the current B4 step. Python validates the decision and executes the action on the local mock database. Identical lookups reuse the result within the case until a successful write clears it. An empty supported shipment search can try one broader phrase shared by the request and a fixture title. The output directory includes policy scores and a case-by-case comparison when the original baseline is available. [Historical B4 baseline](reports/fujitsu/phase4/point5/b4-native-summary.json)

The [B4 mini-suite](configs/fujitsu/phase4/point5_b4_mini.json) checks an Amazon order lookup and first-turn clarifications for two Expedia requests. It uses a separate checkpoint. Rerun the same command to resume and open `b4-policy-summary.json` in that output directory for per-case checks.

```bash
LANGSMITH_TRACING=false RAGEVAL_CODEX_MODEL=gpt-6-luna RAGEVAL_CODEX_REASONING_EFFORT=high \
  .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_mini.json \
  --output-dir reports/fujitsu/phase4/b4-mini-luna-high-lookup
```

The [second B4 batch](configs/fujitsu/phase4/point5_b4_batch2.json) checks two indoor robot lookups, shipping address clarification, and calendar clarification. The separate API regression sends `official_119` through `POST /ask` in the MacBook demo and checks for HTTP 200, `out_of_scope`, and zero tool calls.

```bash
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_batch2.json \
  --output-dir reports/fujitsu/phase4/b4-batch2-luna-high-lookup
LANGSMITH_TRACING=false .venv/bin/python -m agent.evaluation.b4_api_scope
```

Run or resume the [10-case B4 batch](configs/fujitsu/phase4/point5_b4_batch3.json) with its own checkpoint.

```bash
LANGSMITH_TRACING=false RAGEVAL_CODEX_MODEL=gpt-6-luna RAGEVAL_CODEX_REASONING_EFFORT=high \
  .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_batch3.json \
  --output-dir reports/fujitsu/phase4/b4-batch3-luna-high-lookup
```

The four-case lookup regression reuses the original profiles. The 10-case batch has a separate checkpoint. Both commands use the project default, GPT-6 Luna High.

```bash
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_lookup_regression.json \
  --output-dir reports/fujitsu/phase4/b4-lookup-regression-luna-high-v8
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_batch5.json \
  --output-dir reports/fujitsu/phase4/b4-batch5-luna-high-v8
```

Use the original-profile outcome regression to check clarifications, grounded answers, and unsupported actions. The new 10-case run has its own checkpoint.

```bash
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_outcome_regression.json \
  --output-dir reports/fujitsu/phase4/b4-outcome-regression-luna-high-v9
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_batch6.json \
  --output-dir reports/fujitsu/phase4/b4-batch6-luna-high-v9
```

The Slack capability replay covers both a status-change request and an explicit profile lookup. The multi-toolkit pilot declares allowed actions by toolkit and grades qualified action names and the final state of every fixture toolkit. The pilot supports read-only actions.

```bash
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_slack_capability.json \
  --output-dir reports/fujitsu/phase4/b4-slack-capability-luna-high
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_batch7.json \
  --output-dir reports/fujitsu/phase4/b4-batch7-luna-high
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_multitool_pilot.json \
  --output-dir reports/fujitsu/phase4/b4-multitool-pilot-luna-high
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_multitool_expansion.json \
  --output-dir reports/fujitsu/phase4/b4-multitool-expansion-luna-high
```

The Vancouver pilot uses two fresh SQLite copies to check the same trip before and after fee confirmation. The confirmed profile can cancel the matching Expedia reservations and delete the matching calendar event in a single local transaction. The remaining single-toolkit suite covers the 14 source cases in the lookup audit that still needed profiles at the 76-case checkpoint.

```bash
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_vancouver_cancellation.json \
  --output-dir reports/fujitsu/phase4/b4-vancouver-cancellation-luna-high-verified
LANGSMITH_TRACING=false .venv/bin/python -u scripts/fujitsu/evaluate_point5.py run-b4 \
  --suite configs/fujitsu/phase4/point5_b4_single_toolkit_remaining.json \
  --output-dir reports/fujitsu/phase4/b4-single-toolkit-remaining-luna-high
```

### Calibrate the B1 evidence grader

Generate the [review packet](reports/fujitsu/phase4/calibration/b1-review-packet.md) from saved pilot runs. The companion [label file](reports/fujitsu/phase4/calibration/b1-human-reviews.json) records the reviewer’s rubric label and reasoning. Regenerating the packet preserves entered reviews.

```bash
.venv/bin/python scripts/fujitsu/prepare_b1_calibration.py
```

`--judge-controls` asks Codex to label the authored controls and compares the answers with the rubric. After human reviews are entered, `--judge-reviewed` checks agreement with those reviews. `--judge-assistant-reviewed` checks agreement with the separately recorded assistant reviews. The commands save reports with a `b1-codex-` prefix.

### Run the full B1 answer evaluation

Prepare up to three candidate-scoped passages per claim using local Ollama embeddings and the Nomic index. The fixed-route Codex writer receives the claim, passage IDs, and excerpts. The benchmark verdicts, document labels, and source URLs stay local. Each answer is committed separately to the SQLite checkpoint under `reports/fujitsu/phase4/b1-full-luna-high`.

```bash
.venv/bin/python scripts/fujitsu/evaluate_b1_full.py prepare
LANGSMITH_TRACING=false .venv/bin/python scripts/fujitsu/evaluate_b1_full.py run
```

Use `prepare --reuse-evidence reports/fujitsu/phase4/b1-full/checkpoint.sqlite3` to copy the previously retrieved evidence into the Codex checkpoint. `--limit` bounds the number of new cases processed in one invocation. `summarize` refreshes the new B1 score report locally. The answer stage saves provider errors and resumes when Codex is available again.

Use `run --workers 2` to send up to two Codex requests at a time. The default is one worker. One process saves each completed result to SQLite. When Codex throttles requests, the runner saves results from in-flight cases before retrying or stopping. Changing the worker count keeps the same checkpoint and model settings.

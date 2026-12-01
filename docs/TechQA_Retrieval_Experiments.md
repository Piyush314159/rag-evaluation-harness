# TechQA retrieval experiments

RAGEval starts by measuring whether a technical-support search can find the source document that contains the answer. A question about a specific software version or a file stored on a device can retrieve several plausible articles. The benchmark asks whether the labeled source makes it into the five documents we would send to an answer generator.

## What stayed fixed

- **Corpus and scoring unit.** We searched the same 28,481 TechQA text files. A hit is a match to the labeled filename. The dense runs encode one vector per document and apply each model's input limit.
- **Questions.** We used the same 141 eligible answerable DEV questions. The split audit excluded 18 DEV questions that appeared in TRAIN and one repeated DEV question. Another 150 DEV questions are unanswerable and belong in a separate abstention evaluation.
- **Metric.** Recall@5 is the number of questions with the labeled file in the top five divided by 141. With one labeled file per question, a rank of 1 through 5 counts as a hit. The reports preserve ranks and filenames so we can inspect which individual questions changed.

[BM25 benchmark and dataset fingerprints](../reports/techqa_bm25.json)

## 1. BM25 established the lexical baseline

BM25 scores terms shared by the question and a document, giving more weight to distinctive terms and accounting for document length. It found **91 of 141** labeled files in the top five. This gave us a reproducible comparison and 50 questions to investigate.

The exact ITNM 4.2.0.1 download guide ranked **3rd** for `DEV_Q043`. For `DEV_Q021`, BM25 missed the local-WSDL remedy in its top five. The wording about refreshing a proxy also matches articles about the refresh button and other WSDL update procedures. The labeled article handles the specific case where the file is stored on the DataPower appliance.

## 2. BGE tested semantic retrieval

BGE Small encodes the question and documents as vectors and ranks documents by similarity. It also scored **91 of 141**, but the equal score hid a useful difference. BGE recovered **12** BM25 misses and lost **12** BM25 hits. It found the local-WSDL remedy at **rank 2**. For the ITNM question, its first result covered version 4.1 and the exact 4.2.0.1 guide landed at **rank 7**.

A separate tokenizer audit found **21,596 of 28,481 documents (75.8%)** exceeded BGE's 512-token limit. Whole-document retrieval with this model therefore discarded the tail of many articles. This raised two questions for the next run. Could a second dense model handle more of the long documents, and would it improve the two cases we were tracking?

[BGE benchmark](../reports/techqa_dense_bge_small.json) · [BGE tokenizer audit](../scripts/demos/demo_dense.py)

## 3. Qwen tested a second dense model with a longer input limit

Qwen3-Embedding-0.6B used **1,024-dimensional vectors** and a **32,768-token limit**. The document input had no prompt. Questions used the model's retrieval instruction. Only **2** documents exceeded Qwen's limit, and the full document embedding run saved an index for reuse.

Qwen found **101 of 141**, up **7.09 percentage points** from BGE. It recovered **16** BGE misses and lost **6** BGE hits. The exact ITNM guide improved from rank **7 to 2**. The local-WSDL remedy moved from rank **2 to 3** and stayed in the top five.

The BGE-to-Qwen comparison changed both the encoder and the input limit. That experiment measures the combined effect. A controlled comparison with a common input budget would help measure the effect of truncation separately.

Qwen recovered **17** BM25 misses and lost **7** BM25 hits. That overlap gave us a reason to test whether the two rankings can be combined into a better top five.

[Qwen benchmark and model configuration](../reports/techqa_dense_qwen3_embedding_06b.json)

## 4. Hybrid retrieval tested whether BM25 and Qwen help each other

For each question, we took up to **20 results from BM25** and **20 from Qwen**. Equal-weight reciprocal rank fusion (RRF) adds `1 / (60 + rank)` for each list a file appears in, using ranks starting at 1. The five highest-scoring unique filenames become the final ranking, with filename order breaking ties. This lets BM25 and Qwen contribute even though their original scores have different scales.

A pilot using only the saved top five from each retriever gave **99/141 (70.21%)**. The union of those lists contained the reference for **108** questions. We expanded to 20 candidates per retriever to test whether the wider pool would help. The full hybrid run reuses the 28,481 saved Qwen document vectors and only encodes the 141 questions.

## Results

| Retriever | Top-five hits | Recall@5 |
| --- | ---: | ---: |
| BM25 | 91/141 | 64.54% |
| BGE Small | 91/141 | 64.54% |
| Qwen, original Mac GPU run | 101/141 | 71.63% |
| Qwen, CPU query replay for hybrid | 102/141 | 72.34% |
| BM25 + Qwen RRF, 20 candidates each | 102/141 | 72.34% |
| BGE + Qwen RRF, 20 candidates each | 101/141 | 71.63% |
| BM25 + Qwen candidates reranked with whole-document MiniLM | 91/141 | 64.54% |
| BM25 + Qwen candidates reranked with passage MiniLM | 93/141 | 65.96% |
| BM25 passage retrieval | 92/141 | 65.25% |
| Passage BM25 + Qwen RRF, 20 candidates each | 101/141 | 71.63% |

The original Qwen run used the Mac GPU with bfloat16. The hybrid runner reused those document vectors and encoded queries on CPU in float32 because the GPU was unavailable to that process. Twenty Qwen top-five lists differed from the original run, and one question changed from a miss to a hit. The BM25 + Qwen hybrid and its **same-run Qwen baseline both scored 102/141**. This hybrid recovered eight Qwen misses and lost eight Qwen hits. Compared with BM25, it recovered 13 misses and lost two hits.

| Case | BM25 rank | BGE rank | Qwen replay rank | BM25 + Qwen rank |
| --- | ---: | ---: | ---: | ---: |
| `DEV_Q043` · Exact ITNM 4.2.0.1 download guide | 3 | 7 | 2 | 2 |
| `DEV_Q021` · Remedy for a WSDL stored locally on DataPower | Outside top 20 | 2 | 3 | 9 |
| `DEV_Q016` · A hit recovered by fusion | 8 | 3 | 6 | 4 |

For `DEV_Q021`, Qwen retrieved the exact remedy and BM25 left it outside the candidate list. RRF gave more weight to documents that appeared in both lists, so the labeled remedy dropped to rank 9. All eight of the Qwen hits lost by fusion had their reference outside BM25's top 20. Fusion helped in cases like `DEV_Q016`, where both lists contained the right file and their combined scores moved it into the top five.

[Hybrid benchmark and per-question rankings](../reports/techqa_hybrid_bm25_qwen.json)

## 5. BGE + Qwen tested fusion between two dense models

BGE had found six reference files that Qwen missed in the original comparison. We tested whether combining their rankings would recover some of those cases while keeping Qwen's strengths. We used the same 141 questions, 20 candidates per model, equal-weight RRF, and top-five cutoff as the BM25 + Qwen experiment. The run reused the BGE document index and the exact Qwen top-20 lists saved by the first hybrid. Only BGE questions were encoded.

BGE + Qwen scored **101/141 (71.63%)**, one hit below Qwen alone and BM25 + Qwen. It gained **7** cases and lost **8** against Qwen, and gained **8** and lost **9** against BM25 + Qwen. BGE + Qwen found the local-WSDL remedy at **rank 3**, compared with **rank 9** for BM25 + Qwen. The exact ITNM guide ranked **4th**, compared with **2nd** for BM25 + Qwen.

| Candidate pool | Questions with reference in pool | Reference present but below rank 5 | Reference absent |
| --- | ---: | ---: | ---: |
| BM25 + Qwen | 128/141 | 26 | 13 |
| BGE + Qwen | 126/141 | 25 | 15 |

BGE + Qwen's pool contained references for three questions that the BM25 + Qwen pool missed, and BM25 + Qwen contained five that BGE + Qwen missed. Across all three top-20 lists, references were available for 131 of 141 questions.

[BGE + Qwen benchmark and per-question rankings](../reports/techqa_hybrid_bge_qwen.json)

## 6. MiniLM reranked the same candidate pool

We used the saved union of BM25 and Qwen candidates and scored all **4,671 question–document pairs** across the 141 DEV questions. The `cross-encoder/ms-marco-MiniLM-L6-v2` model read each question together with the candidate document, with a **512-token limit for the pair**. We sorted by the model score and evaluated the top five filenames. The run used the Mac GPU through MPS.

The two-question check improved both tracked ranks, and the full run reproduced those changes. The exact ITNM download guide went from **2nd to 1st**. The local-WSDL remedy went from **9th to 2nd**. Across the full benchmark, Recall@5 fell from **102/141 (72.34%)** to **91/141 (64.54%)**, a decrease of **7.80 percentage points**. MiniLM gained four hits and lost 15. BM25 + Qwen RRF remains the stronger ranking baseline.

| BM25 + Qwen candidate ranking | Reference in top five | Reference in pool but below fifth | Reference absent |
| --- | ---: | ---: | ---: |
| RRF | 102 | 26 | 13 |
| MiniLM reranking | 91 | 37 | 13 |

A tokenizer check found that **91 of the 128** reference pairs available in the pool exceeded the 512-token limit, including **13 of the 15** hits lost by reranking. This makes truncation worth investigating. The counts alone cannot establish whether the omitted text caused the rank changes.

[MiniLM report and per-question rankings](../reports/techqa_reranker_minilm.json) · [Reranker evaluation script](../scripts/evaluation/evaluate_reranker.py)

## 7. Passage MiniLM reranked the same candidate files

The passage run used the same 141 DEV questions, saved BM25 + Qwen candidates, and MiniLM checkpoint. Each file was split into 256-token windows with 64 tokens of overlap, and the highest passage score became the file's score. Seven questions exceeded the 253-token question budget and used that prefix so the question, passage, and separator tokens would fit in MiniLM's 512-token input.

Passage MiniLM scored **93/141 (65.96%)**. It gained nine hits and lost seven relative to whole-document MiniLM, a net improvement of two. Against BM25 + Qwen RRF, it gained eight hits and lost 17, finishing nine hits lower. The passage run scored **27,602** question–passage pairs versus **4,671** whole-document pairs.

| BM25 + Qwen candidate ranking | Reference in top five | Reference in pool but below fifth | Reference absent |
| --- | ---: | ---: | ---: |
| RRF | 102 | 26 | 13 |
| Whole-document MiniLM | 91 | 37 | 13 |
| Passage MiniLM | 93 | 35 | 13 |

The local-WSDL remedy ranked **3rd** with passages, compared with **2nd** for whole-document MiniLM and **9th** for RRF. The exact ITNM guide ranked **4th**, compared with **1st** for whole-document MiniLM and **2nd** for RRF. The same 13 references remained outside the candidate pool in all three runs. **BM25 + Qwen RRF remains the working baseline.**

[Passage MiniLM report and per-question rankings](../reports/techqa_reranker_minilm_passages.json)

## 8. BM25 passage retrieval changed which files entered the candidate pool

We indexed **83,961 passages from 28,481 files**. The index used the existing BM25 tokenizer, `k1=1.2`, `b=0.75`, 256-token windows, and 64 tokens of overlap. For each query, a file received the score of its best matching passage. We took the top 20 unique files and fused them with the exact same saved Qwen top 20 using equal-weight RRF.

| Method | Top-five hits | Recall@5 | Reference in hybrid candidate pool |
| --- | ---: | ---: | ---: |
| Whole-document BM25 | 91/141 | 64.54% | — |
| Passage BM25 | 92/141 | 65.25% | — |
| Whole-document BM25 + Qwen | 102/141 | 72.34% | 128/141 |
| Passage BM25 + Qwen | 101/141 | 71.63% | 128/141 |

Passage BM25 recovered two of the 13 original candidate misses, `DEV_Q210` and `DEV_Q296`. Their fused ranks were **9** and **16**. The passage hybrid lost two previously covered questions, `DEV_Q055` and `DEV_Q262`, which share the same reference file. Across all questions, it gained four top-five hits and lost five. The local-WSDL remedy moved from rank **9 to 3**, and the exact ITNM guide stayed at rank **2**.

**Whole-document BM25 + Qwen RRF remains the working baseline.** Across the two hybrid candidate pools, at least one contained the correct file for **130 of 141 questions**. This is coverage from combining two pools, with a potentially larger candidate budget. A follow-up comparison could combine their lexical candidates within a fixed file budget before evaluating fusion or test answer generation on the current best baseline.

[BM25 passage retrieval report and per-question rankings](../reports/techqa_hybrid_bm25_passages_qwen.json) · [Passage retrieval evaluation script](../scripts/evaluation/evaluate_passage_retrieval.py)

## 9. Manual answer-generation pilot

We used the saved whole-document BM25 + Qwen rankings to prepare prompts for ChatGPT. Each prompt contained the question and retrieved article text with filename headers. The instructions asked ChatGPT to cite each key claim and to say when the provided evidence was insufficient. We checked the answers manually against the source text. We recorded the generator as ChatGPT, with the model version unspecified.

| Pilot case | Evidence sent | Observed result |
| --- | --- | --- |
| `itnm_answer` · `DEV_Q043` | Five files, with the labeled ITNM 4.2.0.1 guide `swg24042656.txt` at rank 2 | ChatGPT cited the guide, gave the Passport Advantage download path, and listed the Linux and AIX part numbers `CNE9VEN` and `CNE9WEN`. |
| `db2_alternative_source` · `DEV_Q055` | Five files. TechQA's reference `swg21412846.txt` ranked 10th. The prompt included `swg21647171.txt`. | ChatGPT cited the retrieved article and recommended removing the curly quotes from the column comment. The article shows those characters in its example and recommends removing the offending character. |
| `itnm_abstention` · `DEV_Q043` | The same question and instructions, with the exact guide removed and the other four files kept | ChatGPT said the supplied evidence was insufficient to verify the exact-version download, part numbers, or installation steps. |

The DB2 case counts as a miss in filename Recall@5 and passes the manual answer and citation checks. This is why we score labeled-file retrieval, answer correctness, citation support, and abstention separately. The pilot used three selected runs across two questions.

### Prompt builder and pilot cases

`build_rag_prompt.py` takes a question ID and reads the saved hybrid results. The optional `--exclude-source` flag reproduces the ITNM control. The three cases are in `rag_pilot.json`. Their expected behavior is used for evaluation after generation. Batch prompt preparation produced **5, 5, and 4 source files** for the three cases, respectively.

[Prompt builder](../scripts/evaluation/build_rag_prompt.py) · [Pilot cases](../datasets/techqa/rag_pilot.json)

## 10. Local Qwen answer-generation pilot

We ran the same three prompts through Ollama 0.40.17 using the pretrained `qwen3:4b-instruct-2507-q4_K_M` generator. Each request used the local `/api/generate` endpoint, a 16,384-token context window, and temperature 0. Both generators received the saved hybrid evidence. Only the controlled abstention prompt excluded the exact-version guide.

| Pilot case | ChatGPT | Local Qwen through Ollama | Local prompt tokens processed |
| --- | --- | --- | ---: |
| `itnm_answer` | Correct download path, platform part numbers, and citation | Partial answer. Named both correct part numbers, then withheld the download path and omitted the filename citation. | 8,297 |
| `db2_alternative_source` | Correct fix with a supported citation | Incorrect abstention. Read the placeholder-like table name literally and missed the fix in the retrieved article. | 4,650 |
| `itnm_abstention` | Correctly reported insufficient evidence | Correctly reported insufficient evidence and identified other-version part numbers as irrelevant to the requested version. | 6,815 |

ChatGPT met the expected behavior in **3/3** manual cases. Local Qwen met it in **1/3**, with partial credit for recalling both part numbers in the first case. Its main error was withholding an answer when the retrieved text supported at least part of one. These results describe three selected runs across two questions.

The working retrieval baseline remains **BM25 + Qwen at 102/141 (72.34% filename Recall@5)**. The DB2 case shows that a top-five filename miss can still provide adequate evidence through another article. The manual generation pilot tests evidence use, citations, and abstention separately from that retrieval metric.

## 11. Gemini API answer-generation pilot

The OpenAI API trial ended at `credit_balance_exhausted` with a zero credit balance. Gemini 3.1 Flash-Lite returned repeated HTTP 503 responses. Both were request-level failures, so the evaluation records them separately from generated answers. We then ran the exact same three prompts successfully through the hosted **`gemini-3.5-flash-lite`** model. Each request used the Gemini `generateContent` endpoint with a 1,200-token output limit.

| Pilot case | Gemini observation | Result | Input tokens | Output tokens |
| --- | --- | --- | ---: | ---: |
| `itnm_answer` | Gave both platform part numbers and the Passport Advantage path, citing `swg24042656.txt`. Its wording could imply downloading every optional part. | Pass | 8,669 | 451 |
| `db2_alternative_source` | Explained the table-mapping error and cited the alternate article `swg21647171.txt` for the fix. | Pass | 5,205 | 207 |
| `itnm_abstention` | Reported insufficient evidence for the exact ITNM version after we removed the labeled guide. | Pass | 7,104 | 74 |

Gemini matched ChatGPT at **3/3** in this manual pilot. Local Qwen fully passed **1/3** and partially answered the ITNM case. The generator comparison held the question and source text fixed for each case. These three selected runs provide a baseline for a larger evaluation.

### Reusable evaluation scripts

The Gemini and Ollama runners build prompts from `rag_pilot.json` and the saved BM25 + Qwen rankings. Their JSON reports include the model, source filenames, prompt hash, answer, token counts, and bracketed citations that refer to files outside the prompt. Human review determines whether the answer is correct, its claims are supported by the cited text, and it answers or abstains appropriately. The Ollama runner unloads the model after each response to reduce RAM pressure.

The Gemini evaluator reads `GEMINI_API_KEY` from the environment when set. Otherwise, it reads `~/.config/rageval/gemini_api_key`, a private file outside the project. To save the key once, run this block in zsh and paste the key at the hidden prompt.

```zsh
(
  umask 077
  mkdir -p "$HOME/.config/rageval" || exit 1
  read -rs 'rageval_key?Paste your Gemini API key (hidden): ' || exit 1
  printf '\n'
  [[ -n "$rageval_key" ]] || exit 1
  printf '%s\n' "$rageval_key" > "$HOME/.config/rageval/gemini_api_key" &&
    chmod 600 "$HOME/.config/rageval/gemini_api_key" &&
    printf 'Gemini key saved.\n'
)
```

Run the corresponding command from the project root. Start the Ollama app before running its evaluator.

```bash
.venv/bin/python scripts/evaluation/evaluate_gemini.py
.venv/bin/python scripts/evaluation/evaluate_ollama.py
```

Each evaluator declares its own report folder. Gemini writes timestamped JSON files in `reports/gemini/`, and Ollama writes them in `reports/ollama/`. Each JSON report has a `results` array and is updated after every case. Use `--output` to select a different path, with a `.jsonl` suffix for line-delimited JSON. Add `--case itnm_answer` for a single-case check. Use `--manifest` to evaluate another case list with the same format. If a provider returns an error, the runner records it and preserves the completed rows. The implementations were verified using simulated provider responses. The scores above come from the live manual runs.

[Gemini evaluation script](../scripts/evaluation/evaluate_gemini.py) · [Ollama evaluation script](../scripts/evaluation/evaluate_ollama.py)

## 12. The 24-case TechQA evaluation draft

We assembled a [24-case draft](../datasets/techqa/rag_eval_24_draft.json) from the saved BM25 + Qwen rankings. The labeled TechQA reference is in the top five for **12 cases** and outside it for **12 cases**. This split lets us examine whether relevant evidence reached the generator and how the generator used it under the same retrieval setup.

For each case, we read the question and check the five source files included in the prompt. We use `answer` when those files support a useful answer, including a qualified one when the evidence is limited. We use `abstain` when they leave the requested answer unsupported. The `reference_in_top5` field records the labeled filename match independently. A retrieved alternative can support an answer even when the labeled reference is missing.

### Gemini spot checks

We ran Gemini on four labeled cases from the draft. The spot checks used `gemini-3.5-flash-lite` with the same hybrid rankings and prompt format. The labels describe the expected behavior, and the observations describe the generated response.

| Case | Expected behavior | Observation | Report |
| --- | --- | --- | --- |
| `DEV_Q296` · BPM document store on DB2 pureScale | `abstain` | The five files did not establish the answer for this setup. Gemini reported insufficient evidence. | [JSON](../reports/gemini/techqa_rag_gemini_20261123T215729582585Z.json) |
| `DEV_Q260` · WebSphere crash after PI50993 | `answer` | A qualified answer could explain the documented change in library visibility and suggest checking how the application supplies HttpComponents. Gemini mentioned the visibility change and correctly left the exact `VerifyError` cause uncertain. It omitted the application-side remediation described in the bulletin. | [JSON](../reports/gemini/techqa_rag_gemini_20261124T055912864374Z.json) |
| `DEV_Q035` · IBM API Connect bulletin | `answer` | The exact bulletin, `swg22013168.txt`, was ranked first. Gemini identified and cited it. The bulletin supports the response's affected versions, severity score, and fix versions. | [JSON](../reports/gemini/techqa_rag_gemini_20261125T145440865532Z.json) |
| `DEV_Q021` · Refresh a locally stored WSDL on DataPower | `abstain` | Gemini reported insufficient evidence for the exact setup, then listed workarounds for related cases. The cited APAR lists those workarounds in a case where the Refresh button exists. The cache-policy suggestion is inapplicable to a locally stored WSDL. | [JSON](../reports/gemini/techqa_rag_gemini_20261125T145537913517Z.json) |

We reviewed the `DEV_Q021` sources to trace the failure. The retrieved APAR `swg1IC87187.txt` describes a Refresh button that fails to pick up changes. `swg21574515.txt` covers a remote WSDL and a disappearing endpoint handler. The labeled reference `swg21298897.txt` gives the procedure for the requested `local:///` setup. It says to disable and re-enable the service and explains that WSDL Cache Policy applies to externally hosted WSDLs. The hybrid ranked this file ninth, so Gemini received related troubleshooting notes without the applicable fix. We checked the reference separately from the prompt during review. That check confirms a retrieval miss and exposes a caveat in the generated answer's extra advice.

### Saved key and retry check

We ran `DEV_Q035` and `DEV_Q021` with `env -u GEMINI_API_KEY` to force the evaluator to use the saved key file. `DEV_Q035` recovered from one HTTP 503 response and succeeded on attempt 2. `DEV_Q021` recovered from two HTTP 503 responses and succeeded on attempt 3. Both saved generated answers in `reports/gemini/`. The attempt counts measure request reliability separately from answer quality.

### Completed Gemini baseline · 26 November 2026

All 24 cases are labeled and have a saved response from `gemini-3.5-flash-lite`. The batch saved 14 responses before HTTP 429 stopped it at `DEV_Q021`. We reused the earlier `DEV_Q021` response after verifying its prompt and settings, then completed the other nine cases individually.

The manual review recorded **19/24 (79.2%)** cases meeting the expected behavior. Gemini gave a usable answer on **11/16** answerable cases, partially answered **3/16**, and falsely abstained on **2/16**. It appropriately abstained on **8/8** cases with insufficient evidence, although `DEV_Q021` included an inapplicable cache-policy workaround. This score measures the response to each case's main task.

The false abstentions were `DEV_Q010` and `DEV_Q034`. Both prompts supported qualified answers. `DEV_Q013` and `DEV_Q123` show how alternate retrieved documents can support an answer when the TechQA reference is absent. The citation audit found that all cited filenames were present in their prompts and recovered five case–filename pairs missed by the automatic extractor because they were grouped in brackets.

[Gemini baseline report with all 24 verdicts and raw report links](../reports/gemini/TechQA_Gemini_Baseline_24.md)

### Next evaluation

Update the automatic citation extractor to handle grouped filenames and verify it on the saved outputs. Then test a prompt that asks Gemini to answer the parts supported by the sources and state which parts remain uncertain. Keep the model, the retrieved documents, and the rubric fixed. Compare false abstentions, partial answers, and the eight expected abstentions against the baseline.

## Reproduce the comparison

Run these commands from the project root with the baseline reports, local models, and saved document indexes in place.

```bash
.venv/bin/python -u scripts/evaluation/evaluate_hybrid.py
.venv/bin/python -u scripts/evaluation/evaluate_dense_hybrid.py
.venv/bin/python -u scripts/evaluation/evaluate_reranker.py
.venv/bin/python -u scripts/evaluation/evaluate_reranker.py --passages
.venv/bin/python -u scripts/evaluation/evaluate_passage_retrieval.py
```

The script verifies the corpus and label fingerprints, checks the Qwen index metadata against the saved baseline, and writes the candidate lists, top-five rankings, metrics, and gained or lost question IDs to the hybrid report. The dense hybrid reads the Qwen candidate lists from the first hybrid report and retrieves the BGE candidates using its saved document index. The MiniLM evaluator reuses the BM25 + Qwen candidates. Use `--passages` for passage scoring or add `--tracked-only` for the two-question check. The passage retrieval evaluator builds a BM25 passage index and reads the saved Qwen candidates from the first hybrid report.

[Hybrid evaluation script](../scripts/evaluation/evaluate_hybrid.py) · [Dense hybrid evaluation script](../scripts/evaluation/evaluate_dense_hybrid.py) · [RRF implementation](../src/rageval/retrieval/fusion.py)

### Reproduce the pilot prompts

Run these commands from the project root. Each command prints its prompt to standard output.

```bash
.venv/bin/python scripts/evaluation/build_rag_prompt.py DEV_Q043
.venv/bin/python scripts/evaluation/build_rag_prompt.py DEV_Q055
.venv/bin/python scripts/evaluation/build_rag_prompt.py DEV_Q043 --exclude-source swg24042656.txt
```

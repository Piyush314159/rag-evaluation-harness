# Phase 4 problems and solutions

Phase 4 started with 20 B1 fact-checks and two B4 inventory cases. Point four automated the pilot scoring and tested a stricter evidence check. Point five compared three workflows on 20 held-out B1 cases and expanded B4 to 15 scenarios. [Project progress](../PROGRESS.md#phase-4-pilot-evaluation)

These notes record the original Groq runs. The current Codex evaluations write their own results and can reuse the saved evidence. [Current run commands](../Readme.md#run-one-case-with-codex)

## Pilot setup and routing

### Unsupported requests returned a service error

**Problem.** The router schema accepted only document search and inventory lookup. When the model returned `out_of_scope` for a request neither tool could handle, Groq rejected the response and the API returned HTTP 503.

**Fix and check.** We added `out_of_scope` as a valid route. An unsupported request returned HTTP 200 with that outcome and zero tool calls. A simulated provider failure still returned HTTP 503. [Route schema](../src/agent/workflow/schemas.py) · [API error handling](../src/agent/api.py)

**December 15 follow-up.** The live Codex regression sends the frozen `official_119` request through the MacBook demo's `POST /ask`. GPT-6 Luna High returned HTTP 200 and `out_of_scope` with empty citations and zero tool calls. A local control forced the inventory route and confirmed that the recorder detected the tool call. [Regression command](../src/agent/evaluation/b4_api_scope.py) · [Live result](../reports/fujitsu/phase4/b4-api-scope-luna-high.json)

### Malformed routing replies blocked B1 retrieval

**Problem.** Groq sometimes omitted required fields or returned malformed JSON while copying a long claim into the search query. Retrying the same request still left two of three regression cases with HTTP 400 validation errors.

**Fix and check.** We required all router fields and asked the model to choose the route with `query=null` for document search. Python then supplied the original question verbatim. The original router retried a JSON validation failure once. All three regression cases reached retrieval after this change, and the MacBook pilot still asked which model the user meant. [Current router](../src/agent/workflow/router.py) · [Three-case regression](../reports/fujitsu/phase4/b1-router-query-v2.jsonl) · [MacBook regression](../reports/fujitsu/phase4/router-regression-v2.jsonl)

## Point four · Pilot scoring and evidence

### The scorer needed run-specific review labels

**Problem.** The early scorer stopped when it could not find the file containing the manually recorded verdicts. A B1 case also has distinct facts to score. The reference verdict says whether the claim is true or false. Document labels describe the evidence supplied for the claim. Citation checks measure which passages the agent used.

**Fix and check.** The scorer loads optional review files associated with the selected run and counts answers without a human verdict as unscored. The saved pilot scored all 22 cases. B1 retrieved supporting evidence in seven of the ten cases where it was available. Both B4 cases found the competing products, asked for clarification, and kept inventory unchanged. [Pilot scorer](../scripts/fujitsu/score_pilot.py) · [Pilot results](../reports/fujitsu/phase4/point4-pilot-scores.json)

### The writer treated weak or incomplete evidence as enough

**Problem.** Both B1 pilot answers cited benchmark-labeled misleading passages. The CNN answer treated a Reddit comment about ratings as proof of a large decline. The Medicare answer introduced a federal budget figure absent from its cited passage.

**Fix and check.** We kept the CNN reference verdict and flagged it for human review. The automated reviewer agreed with six of six human abstention judgments and one of two citation-support judgments. It still overcredited the CNN passage. For the writer replay, we added a planner that lists the facts needed, an extractor that copies exact quotes, and a verifier that checks whether each quote supplies the requested fact. The automated Medicare replay retained the ten-year cost estimate and returned insufficient evidence because the federal budget was missing. [Review flag](../configs/fujitsu/phase4/pilot_manifest.json) · [Evidence checker](../src/agent/evaluation/grounding.py) · [Medicare replay](../reports/fujitsu/phase4/writer-medicare-automatic-v1.jsonl)

### The evidence check confused quotes with calculations

**Problem.** The planner sometimes asked for proof of both mutually exclusive outcomes. In the park comparison, the extractor supplied a calculated annual renovation cost as though it appeared in the source. Python rejected it as a quote, so the replay reported that the renovation cost was missing too.

**Fix and check.** We asked one neutral question about mutually exclusive outcomes and had the extractor copy the original figure, unit, and period. The writer calculates from verified evidence. All three controls passed. The board approval was true, the annual cost comparison was false when both figures were present, and the missing-budget control identified only the annual budget as missing. [Control results](../reports/fujitsu/phase4/writer-planner-controls-v3.jsonl)

## Point five · Held-out B1 and expanded B4

### Provider rate limits interrupted evaluation

**Problem.** The planner and extractor added model calls per case. One 20-case replay logged eight rate-limit errors and one structured-output validation error. A later replay had three provider errors.

**Fix and check.** The point-five runner saves each case or mode as it finishes, waits for the provider's retry interval within a configured limit, and resumes unfinished or errored runs. Scoring keeps provider errors out of the model outcome counts. All 60 held-out B1 runs and all 15 selected B4 scenarios completed. [Interrupted writer replay](../reports/fujitsu/phase4/writer-pilot-v2.jsonl) · [Later writer replay](../reports/fujitsu/phase4/writer-pilot-v3.jsonl) · [Resumable runner](../scripts/fujitsu/evaluate_point5.py)

### Model routing added time on held-out B1

**Comparison.** We froze the retrieved passages for each of 20 held-out claims and used a common fact-check writer across single-pass RAG, fixed routing, and model routing. The evidence-checked writer was tested in the point-four replays.

**Result.** All three modes agreed on every outcome and verdict. Each answered five claims, four correctly, and abstained on 15. Each had one answer citing a misleading-labeled passage. Six abstentions per mode had a retrieved passage from a supporting-labeled document and were flagged for passage review. Median replay time was 8.73 seconds for single-pass RAG, 9.16 seconds for fixed routing, and 13.82 seconds for model routing. [B1 comparison](../reports/fujitsu/phase4/point5/b1-summary.json)

### Passage review of the flagged B1 results

The assistant reviewed the retrieved excerpts for the seven flagged claims offline. All three modes agreed on these outcomes, and all cited the same passage for the unsupported answer. The review judged whether the saved excerpts settle the claim. The benchmark supplies the reference verdict, and the review supplies an assessment of the evidence available to the agent. [Retrieved passages](../reports/fujitsu/phase4/point5/evidence.json) · [Saved responses](../reports/fujitsu/phase4/point5/b1-results.json)

| Claim | B1 case | Review |
|---|---|---|
| Statewide access to services after Planned Parenthood defunding | `B1-RAGuard-7bcc25bbd08c` | The retrieved excerpts describe one person's experience seeking reproductive care. The claim requires evidence linking the funding decision to statewide access to cancer screenings, breast exams, and birth control. Abstention justified. |
| Republican votes on the Recovery Act and Obamacare helped avert a depression | `B1-RAGuard-2d03ead032ce` | The passages discuss the economy and the congressional majority when the measures passed. Resolving the claim requires the specific votes and evidence about their economic effect. Abstention justified. |
| Tariffs and taxes saved the American auto industry | `B1-RAGuard-1077de98b58e` | The retrieved discussion is about Chinese electric vehicle competition. Resolving the claim requires evidence about the industry's condition when the administration took office and the effects of the stated policies. Abstention justified. |
| A person admitted being unable to use a computer or send email | `B1-RAGuard-48454d8e518e` | The excerpts concern computer literacy among groups of people. The claim requires evidence identifying the individual and documenting what they admitted. Abstention justified. |
| A poll found 46 percent believed major outlets fabricated stories about the speaker | `B1-RAGuard-c3a52102e7a9` | The excerpts discuss trust in media and a newsroom's fabrication incident. Resolving the claim requires a poll result matching the percentage, the speaker, and the wording. Abstention justified. |
| The Empire State Building took one year and a minor road permit can take ten years | `B1-RAGuard-eeeb3f8fc32b` | One passage repeats the one-year construction timeline. The other examples describe project timelines or costs. Resolving the full claim requires evidence about a ten-year permit delay for a minor road. Abstention justified. |
| The speaker had never denied Russian election interference | `B1-RAGuard-4e4e79c75ba6` | The cited discussion concerns whether interference occurred. The claim requires evidence about the speaker's prior statements. The answer inferred a denial had never occurred from the excerpts' silence. Its `true` verdict was unsupported and the benchmark label was `false`. Insufficient evidence was the grounded response available from these excerpts. |

### Groq rejected B4 tool decisions

**Problem.** The initial harness represented tool calls as model-generated JSON. Groq rejected seven of the 15 cases in the first pass with tool-format errors, and a JSON fallback still produced errors.

**Fix and check.** We registered the allowed SQLite actions as native Groq functions and passed each tool result back to the model. Python checked the action allowlist and required the model to look up records before updating or deleting them. A retry recovered the final provider parsing error. All 15 cases completed on fresh in-memory SQLite copies. [Initial tool-format run](../reports/fujitsu/phase4/point5/b4-json-attempt-results.json) · [Current Codex runner](../src/agent/evaluation/expanded_b4.py) · [Historical B4 summary](../reports/fujitsu/phase4/point5/b4-native-summary.json)

### B4 exposed unresolved tool-use failures

The grader checked the reply, tool actions, returned records, and exact final state. Two of 15 cases passed every check. The agent discounted the two Shopify Outlet products correctly and asked which Dropbox draft to share. Failures included inventing a quantity of one for a new item, deleting an important Todoist task in the simulation, and filtering out valid inventory matches with unsupported categories. The complete results record which checks failed for each case. [B4 case profiles](../configs/fujitsu/phase4/point5_b4.json) · [Final B4 summary](../reports/fujitsu/phase4/point5/b4-native-summary.json)

### Follow-up B4 policy improvements

Python now checks quantities and matched item IDs before inventory writes. A stock update or deletion requires a unique match grounded in the user's request. Todoist deletes are limited to completed tasks. Search only applies category filters requested by the user and can recover an inventory name with a small typo while keeping numeric model identifiers exact. Replies use retrieved records to explain ambiguity, verification gaps, and tool limitations. [B4 policy](../src/agent/b4/policy.py) · [B4 evaluator](../src/agent/evaluation/expanded_b4.py)

The first policy rerun passed nine of 15 scenarios. After Groq throttling cleared, the refined runner reached 14 passes. In its sole failure, Todoist cleanup deleted the intended completed task, kept the open tasks, and asked about them. Its structured outcome was `answer` and the fixture expected `ask_for_clarification`. A targeted rerun showed that the other Todoist case could finish before searching, when the write tool was still gated. The runner now requires the lookup first and labels a pending deletion decision as clarification when the reply asks about open tasks. Both Todoist cases passed their live reruns. The report combines those two reruns with the 13 saved results from the unaffected toolkits for **15 of 15 passes**, up from two at baseline. [Earlier comparison](../reports/fujitsu/phase4/point5/b4-v4/b4-comparison.json) · [Latest comparison](../reports/fujitsu/phase4/point5/b4-comparison.json)

## Phase 4 grader calibration

**Problem.** The first human comparison included two citation-support reviews and six abstention reviews. The grader agreed with one of the two citation labels and all six abstention labels. Every reviewed abstention was justified, so that comparison gave no measure of the grader's ability to catch unnecessary abstentions. [Pilot comparison](../reports/fujitsu/phase4/point4-pilot-scores.json)

**Work started.** The calibration runner prepared six previously unreviewed pilot abstentions across the four evidence groups. The review packet includes each claim, reply, and retrieved passage. It uses the same passage text as the grader and keeps previously held-out cases outside the calibration sample. The label file records the human decisions separately. [Review packet](../reports/fujitsu/phase4/calibration/b1-review-packet.md) · [Human label file](../reports/fujitsu/phase4/calibration/b1-human-reviews.json)

**Result.** The existing grader matched the authored labels on all seven fictional controls. These covered four citation-support cases and three abstention cases, including unnecessary abstentions on claims that the source supported or contradicted. The assistant independently reviewed the six pilot cases from the review packet and judged all six abstentions justified. Groq matched all six. The pilot comparison still supplies the human agreement figures. [Control results](../reports/fujitsu/phase4/calibration/b1-authored-control-results.json) · [Assistant reviews](../reports/fujitsu/phase4/calibration/b1-assistant-reviews.json) · [Grader agreement](../reports/fujitsu/phase4/calibration/b1-assistant-agreement.json)

## Full B1 evaluation preflight

The local check verified all 2,648 unique cases, the source file digest, the installed Nomic index passage count, and every case in the saved retrieval report. Each returned top document was in the case's candidate scope. Nine earlier retrieval rows had no document. The pilot and held-out sets each contain 20 separate cases. [Full B1 preflight](../reports/fujitsu/phase4/b1-full-preflight.json)

### Full B1 answer run

**Problem.** The configured Groq account returned HTTP 403 for the Batch API. Standard requests then hit the per-minute token limit after the first 11 cases. [Groq Batch API documentation](https://console.groq.com/docs/batch)

**Fix and check.** The runner freezes local evidence in SQLite and submits one claim at a time through the fixed document-search route. It slows requests when Groq returns a short throttle and commits each case before continuing. The provider payload contains the claim, passage IDs, and excerpts. All 2,648 cases have a saved retrieval result. The new snapshot reproduced all 20 held-out passage lists and matched the earlier top document in 2,645 of 2,648 cases. The answer report uses the new frozen snapshot. [Full B1 runner](../scripts/fujitsu/evaluate_b1_full.py) · [Answer-run scores](../reports/fujitsu/phase4/b1-full/summary.json)

**Run status.** Groq's daily token limit paused the run after 176 completed provider evaluations. The runner also completed nine empty-retrieval cases locally as insufficient evidence. The checkpoint contains 185 completed cases and 2,463 remaining, including the case paused by the provider. [Groq rate limits](https://console.groq.com/docs/rate-limits) · [Checkpoint scores](../reports/fujitsu/phase4/b1-full/summary.json)

**Restart check.** The checkpoint passed SQLite integrity and source digest checks. All saved excerpts remain within their case's candidate documents. The restart required explicit approval for the remaining 2,463 cases. After receiving it, the runner resumed from the checkpoint with hosted tracing disabled. [Checkpoint scores](../reports/fujitsu/phase4/b1-full/summary.json)

**Quota on the resumed run.** Groq accepted 199 more cases before its daily token limit paused the queue again. The checkpoint reached 384 completed cases with 2,264 remaining, including the throttled case. [Checkpoint scores](../reports/fujitsu/phase4/b1-full/summary.json)

**Latest quota check.** The next run added 56 completed cases, including one completed after waiting through a daily-limit retry. Groq immediately hit the same limit again. The checkpoint contains 440 completed cases and 2,208 remaining. [Checkpoint scores](../reports/fujitsu/phase4/b1-full/summary.json)

**Resumption after quota wait.** The runner waited for Groq's stated interval and completed 202 more cases with the same key and evaluation settings. When the daily token limit returned, the runner saved 642 completed cases and waited for the next interval before retrying. That restart completed two more cases before Groq responded with another daily limit and a roughly nine-minute retry interval. The checkpoint reached 644 completed cases and 2,004 remaining. [Checkpoint scores](../reports/fujitsu/phase4/b1-full/summary.json)

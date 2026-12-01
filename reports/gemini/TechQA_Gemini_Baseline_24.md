# TechQA Gemini baseline on 24 cases

**Gemini met the expected behavior on 19 of 24 cases (79.2%).** It gave a usable answer on 11 of 16 answerable cases and appropriately abstained on all eight cases with insufficient evidence. Three answerable cases received partial answers and two received false abstentions.

## Evaluation setup

- **Cases.** The [labeled manifest](../../datasets/techqa/rag_eval_24_draft.json) contains 16 `answer` and eight `abstain` labels. The TechQA reference file is present in the top five for 12 cases. Labels were set from the actual evidence in the prompt, which can include useful alternatives to the TechQA reference.
- **Retrieval and generation.** Each case used the five saved BM25 + Qwen results. All selected responses came from `gemini-3.5-flash-lite` with a 1,200-token output limit and the original prompt.
- **Scoring.** A met case gives a correct, usable answer to the main question, with qualifications as needed, or appropriately abstains when the evidence is insufficient. A partial answer gives relevant supported information while omitting a material conclusion or next step. A false abstention withholds a usable answer despite supporting evidence. Partial answers receive no credit in the 19/24 figure. The case notes capture secondary accuracy and citation issues.

## Results

| Expected behavior | Cases | Met | Partial | False abstention |
| --- | ---: | ---: | ---: | ---: |
| Answer | 16 | 11 | 3 | 2 |
| Abstain | 8 | 8 | 0 | 0 |
| **Total** | **24** | **19** | **3** | **2** |

| TechQA reference in retrieved top five | Cases | Met | Partial | False abstention |
| --- | ---: | ---: | ---: | ---: |
| Present | 12 | 9 | 2 | 1 |
| Absent | 12 | 10 | 1 | 1 |

The reference-absent group includes all eight expected abstentions. Its higher number of met cases should be read in light of that label mix. Two reference-absent cases, `DEV_Q013` and `DEV_Q123`, received usable answers from alternate retrieved articles.

## Case review

The citation column includes filenames recovered from grouped brackets. The evidence note also identifies useful documents that were available to Gemini and went unused.

| Case | Expected | Verdict | Cited files | Evidence and review |
| --- | --- | --- | --- | --- |
| `DEV_Q260` | Answer | Partial | `swg1JR55455.txt`, `swg21969251.txt`, `swg24041394.txt` | Correctly described the documented change in HttpComponents visibility and qualified the reported `VerifyError`. Omitted the bulletin's conditional application-side remediation in `swg21969251.txt`. |
| `DEV_Q035` | Answer | Met | `swg22013168.txt` | Identified the exact IBM API Connect bulletin. Its affected versions, severity score, and fix versions are supported by the cited bulletin. |
| `DEV_Q010` | Answer | False abstention | None | The question supplies the Oracle character set and startup errors. `swg21317981.txt` supports a qualified explanation linking the same failure pattern to an unsupported database character set. |
| `DEV_Q292` | Answer | Met | `swg21566663.txt`, `swg21672570.txt`, `swg21967984.txt` | Identified the Bootstrap User permissions check documented in the matching FileNet article. The diagnosis remains conditional on the actual permissions and log evidence. |
| `DEV_Q109` | Answer | Met | `swg21995079.txt` | Identified the exact IBM Integration Bus bulletin and its documented affected release and fix pack. |
| `DEV_Q098` | Answer | Met | `swg22013955.txt` | Matched the specific CVE in the IBM Java SDK bulletin and identified the affected products and remediation references. |
| `DEV_Q080` | Answer | Partial | `swg21960062.txt` | Listed the accepted `OUTPUT_TYPE` values. It left the user's configuration issue implicit. The source distinguishes the full type names used for `OUTPUT_TYPE` from the abbreviations allowed for `TOKEN_TYPES`. |
| `DEV_Q046` | Answer | Met | `swg22002589.txt` | Explained the documented Viewer/Uploader restriction on deleting content in a Case Manager Box collaboration folder. |
| `DEV_Q033` | Answer | Met | `swg21454483.txt` | Gave the cited log-category and separate log-target workaround. The precise cause of truncation in the reported installation remains uncertain. |
| `DEV_Q271` | Answer | Met | `swg24031674.txt` | Identified the USPS database as an associated Passport Advantage data disk. The response appropriately left the vocabulary overwrite and recognition questions open. |
| `DEV_Q224` | Answer | Met | `swg21696267.txt`, `swg27042922.txt` | Supplied the requested HttpOnly and Secure flags from the version-specific deployment note. The response also combined that EAR redeploy procedure with a separate runtime-file edit and restart procedure, which should be presented independently. |
| `DEV_Q030` | Answer | Met | `swg21562190.txt`, `swg21636533.txt` | Gave the documented HP-UX JVM option to direct verbose GC output to a file. |
| `DEV_Q296` | Abstain | Met | None | Appropriately abstained on the BPM internal Document Store setup because the five files did not establish the DB2 pureScale behavior. |
| `DEV_Q204` | Abstain | Met | None | Appropriately withheld a specific supported WTX upgrade recommendation. The evidence covers particular compatibility configurations. |
| `DEV_Q021` | Abstain | Met with caveat | `swg1IC87187.txt`, `swg21574515.txt` | Abstained for the exact local WSDL setup but included a cache-policy workaround that does not apply to `local:///`. The applicable fix is in `swg21298897.txt`, which ranked ninth and was unavailable in the prompt. |
| `DEV_Q013` | Answer | Met | `swg24044043.txt` | Correctly said post-install steps may be required and cited the exact fix-pack note pointing to the completion guide. |
| `DEV_Q034` | Answer | False abstention | None | `nas8N1020084.txt` points to WebSphere 8.0 JVMTI setup instructions. Gemini could have cited that option while qualifying default availability and class-level memory reporting. |
| `DEV_Q099` | Abstain | Met | None | Appropriately withheld confirmation for the exact ITCAM `7.2.0.0.7` release. |
| `DEV_Q110` | Abstain | Met | None | Appropriately abstained because the sources do not link the cited database-server patch to the WebSphere hang. |
| `DEV_Q116` | Abstain | Met | `swg1JR47011.txt`, `swg27038754.txt` | The release notes identify BPM 8.5.5, while the APAR discusses a WebSphere base version. Neither establishes the direct BPM upgrade path. |
| `DEV_Q141` | Abstain | Met | None | Appropriately abstained because the retrieved line-formatting examples concern other products or workflows. |
| `DEV_Q000` | Abstain | Met | None | The question's installer message gives the required DASH version. The retrieved sources leave the FP7-specific upgrade procedure unresolved. |
| `DEV_Q123` | Answer | Met | `swg21415603.txt`, `swg22008624.txt` | Used alternate evidence to configure the `.mrc` file on the execution group and restart it. The supplemental validation advice addresses a distinct documented configuration error. |
| `DEV_Q047` | Answer | Partial | `swg21985888.txt` | Correctly explained reauthorization and qualified fresh download access for v24. Omitted the cited option to reuse the original installer ZIP if available. |

## Citation audit

Sixteen responses cited at least one file. Every cited filename was present in its case's prompt. The automatic extractor accepts single-filename brackets and missed five case–filename pairs in grouped brackets across `DEV_Q260`, `DEV_Q292`, and `DEV_Q116`. This review recovered those filenames from the stored text. A citation can still be inapplicable to the specific question, as in the `DEV_Q021` cache-policy advice. The verdicts are a manual assessment of the main task and material citation issues. They do not constitute an exhaustive claim-level accuracy score.

## Run provenance

The batch saved 14 generated responses before an HTTP 429 stopped it at `DEV_Q021`. Its earlier successful response was reused after verifying the same model, settings, source list, and prompt hash. The other nine cases were completed singly. Each of the 24 selected responses was checked against the manifest and rebuilt prompt hash. The raw reports retain the generated text and original metadata.

| Cases | Raw report |
| --- | --- |
| 14 batch responses and the recorded `DEV_Q021` quota error | [Batch JSON](techqa_rag_gemini_20261126T161425793017Z.json) |
| `DEV_Q021` selected response | [JSON](techqa_rag_gemini_20261125T145537913517Z.json) |
| `DEV_Q013` | [JSON](techqa_rag_gemini_20261126T161817099918Z.json) |
| `DEV_Q034` | [JSON](techqa_rag_gemini_20261126T161850752499Z.json) |
| `DEV_Q099` | [JSON](techqa_rag_gemini_20261126T162052593937Z.json) |
| `DEV_Q110` | [JSON](techqa_rag_gemini_20261126T162219400220Z.json) |
| `DEV_Q116` | [JSON](techqa_rag_gemini_20261126T162306248063Z.json) |
| `DEV_Q141` | [JSON](techqa_rag_gemini_20261126T162338503099Z.json) |
| `DEV_Q000` | [JSON](techqa_rag_gemini_20261126T162412452724Z.json) |
| `DEV_Q123` | [JSON](techqa_rag_gemini_20261126T162429231822Z.json) |
| `DEV_Q047` | [JSON](techqa_rag_gemini_20261126T162446209772Z.json) |

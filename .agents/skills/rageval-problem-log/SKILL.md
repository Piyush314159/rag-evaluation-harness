---
name: rageval-problem-log
description: Document problems encountered in RAGEval, how they were investigated, what fixed them, and how the outcome was verified. Use for new failures, regressions, evaluation blockers, workarounds, and follow-ups to existing entries.
---

# RAGEval problem log

Update [Problems and solutions](../../../docs/Problems_and_Solutions.md) from the repository root as part of the task. Check for an entry about the same issue before adding one. Update a matching entry and retain dated follow-ups when the diagnosis or outcome changes. Use a short date and symptom in a new entry's heading.

Record the details a future contributor would need to recognize and resolve the problem.

- **Problem** — the symptom, affected workflow, expected behavior, and smallest useful reproduction or error excerpt.
- **Investigation** — the confirmed cause or the strongest current evidence. Include unsuccessful steps when they ruled out a cause or would save someone from repeating work.
- **Resolution** — the actual fix or workaround. If the issue is open, record the blocker and the next check.
- **Verification** — the test, checkpoint, or observed result and its scope. State what is pending when verification is incomplete.

Use one entry for a recurring problem with the same cause. Link to the relevant code, test, report, or existing historical note. Keep credentials, private payloads, and unnecessary raw logs out of the record. Report unknown causes as unknown and distinguish a workaround from a verified fix.

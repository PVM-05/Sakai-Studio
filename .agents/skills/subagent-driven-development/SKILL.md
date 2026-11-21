---
name: subagent-driven-development
description: Use when executing implementation plans with independent tasks in the current session
---

# Subagent-Driven Development

Execute plan by dispatching fresh implementer subagent per task, task review (spec compliance + code quality) after each, and broad whole-branch review at end.

**Core principle:** Fresh subagent per task + task review (spec + quality) + broad final review = high quality, fast iteration.
**Narration:** Between tool calls, narrate at most one short line — ledger and tool results carry record.
**Continuous execution:** Do not pause between tasks. Execute all tasks without stopping unless BLOCKED, genuine ambiguity prevents progress, or all tasks complete.

## When to Use

- Have implementation plan + tasks mostly independent + stay in current session → `subagent-driven-development`
- Parallel session → `executing-plans`
- Tightly coupled or no plan → manual execution or brainstorm first

## Setup

1. Ensure isolated workspace via `superpowers:using-git-worktrees`. Never start implementation on `main`/`master` without explicit consent.
2. Run `scripts/sdd-workspace PLAN_FILE` → prints git-ignored `<repo-root>/.superpowers/sdd/<plan-basename>/`. Keep all artifacts (ledger, briefs, reports, review packages) there.
3. Check `<workspace>/progress.md`. First line must be `# SDD ledger — plan: <plan file path>`. Tasks marked `Task <N>: complete` are DONE — skip and resume at first incomplete task. Trust ledger + `git log` after compaction.
4. Read plan once, note Global Constraints, create todo per task.
5. Scan plan once for conflicts (contradictory tasks or review-rubric collisions). Batch questions to human partner before Task 1 if found; otherwise proceed immediately.

## Model Selection

Always specify model explicitly when dispatching subagents:
- **Mechanical implementation** (1-2 files, complete code/spec in plan): cheapest/fast tier.
- **Integration & judgment** (multi-file coordination, prose descriptions, task reviews): standard/mid tier.
- **Architecture, design & final whole-branch review**: most capable tier.
- **Fix-loop escalation (rounds 4-5)**: at least one tier above stuck implementer.

## The Task Loop

Pass artifacts as file paths — never paste full plan or accumulated history into subagent prompts.

### 1. Dispatch the implementer

Record `BASE` (`git rev-parse HEAD`) before dispatching.
- Run `scripts/task-brief PLAN_FILE N` → writes `…/task-N-brief.md`.
- Report file path: `…/task-N-report.md`. Implementer writes full report there and returns only status, commits, one-line test summary, and concerns.
- Dispatch prompt contains only: (1) one line on task context; (2) brief path ("read this first — your requirements"); (3) interfaces/decisions from prior tasks; (4) ambiguity resolutions; (5) report path + contract; (6) pointer to parked ledger entries touching this area.
- Never dispatch multiple implementation subagents in parallel.
- Template: [implementer-prompt.md](implementer-prompt.md)

### 2. Handle the report

- **DONE:** Generate review package (`scripts/review-package PLAN_FILE BASE HEAD`) and dispatch task reviewer with printed path. Always use recorded `BASE`, never `HEAD~1`.
- **DONE_WITH_CONCERNS:** Address correctness/scope concerns before review; note observations and proceed.
- **NEEDS_CONTEXT:** Provide missing context and re-dispatch.
- **BLOCKED:** Provide context, escalate model tier, split task, or escalate plan defect to human partner. Never force retry without changes.

### 3. Review the task

Both verdicts required: spec compliance AND task quality.
- Run `scripts/review-package PLAN_FILE BASE HEAD` (or write `git log --oneline`, `git diff --stat`, `git diff -U10` to `<workspace>/review-<base7>..<head7>.diff`).
- Pass reviewer: brief path, report path, review package path, and verbatim Global Constraints from plan/spec.
- Do not ask reviewer to re-run tests implementer already ran. Do not pre-judge or tell reviewer to ignore issues.
- Resolve any "Cannot verify from diff" items yourself using cross-task context; confirmed gaps enter fix loop.
- Template: [task-reviewer-prompt.md](task-reviewer-prompt.md)

### 4. The fix loop

Triggered by spec failure, Critical/Important findings, or confirmed diff-verification gaps.
- **Minor findings:** Log `Task <N>: minor (deferred): <one-liner>` in ledger for final review triage; do not enter fix loop.
- **Plan-mandated conflicts:** Ask human partner which governs.
- **Rounds 1-3:** Resume original implementer (or fresh implementer with brief + report path + open findings).
- **Rounds 4-5:** Fresh implementer on more capable model with brief, report file, open findings, and prior attempt count.
- **Every round:** Implementer fixes, runs covering tests, appends fix report. Verify covering tests, command, and output exist in report before dispatching scoped re-review (`scripts/review-package PLAN_FILE FIX_BASE HEAD`, [re-review-prompt.md](re-review-prompt.md)).
- Append ledger after each round: `Task <N>: fix round <R>/5 (<X> addressed, <Y> open — <finding one-liners>; commits <a7>..<b7>)`.
- Never fix findings inline in controller session.
- **Breaker at round 5:** Stop dispatching and adjudicate each open finding in ledger:
  - Contestable or non-load-bearing: `Task <N>: parked — <finding> — ruling: <reason>`.
  - Load-bearing / plan defect: `Task <N>: BLOCKED — <reason>` and STOP to report to human partner.

### 5. Complete the task

Append to ledger:
- `Task <N>: complete (commits <base7>..<head7>, review clean)`
- `Task <N>: complete (commits <base7>..<head7>, <K> parked)`
Mark todo complete and continue to next task.

## Final Review

Run `scripts/review-package PLAN_FILE MERGE_BASE HEAD` (`MERGE_BASE = git merge-base main HEAD`). Dispatch on most capable model using [code-reviewer.md](../requesting-code-review/code-reviewer.md), pointing at ledger's deferred-minor and parked lines.

If findings return: dispatch ONE fix subagent with complete findings list, then ONE scoped re-review (`scripts/review-package PLAN_FILE FIX_BASE HEAD`, [re-review-prompt.md](re-review-prompt.md)), and adjudicate residuals.

## Finish

When final review is clean and fixes are merged, delete plan's workspace (`rm -rf <workspace>`) and invoke `superpowers:finishing-a-development-branch`.

## Common Rationalizations

| Excuse | Reality |
|--------|---------|
| "Close enough on spec compliance" | Spec gap = not done. Fix or hit cap and adjudicate. |
| "I'll fix it myself, dispatching is overhead" | Controller fixes pollute context and skip review. Resume implementer. |
| "One more round will converge" | Past cap, failure is structural. Adjudicate and route. |
| "The fix was small, skip the re-review" | Unreviewed fixes land regressions. Every round ends with scoped re-review. |
| "Ledger bookkeeping is overhead" | Ledger survives compaction and prevents re-dispatching completed tasks. |

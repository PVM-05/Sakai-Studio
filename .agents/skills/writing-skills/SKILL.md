---
name: writing-skills
description: Use when creating new skills, editing existing skills, or verifying skills work before deployment
---

# Writing Skills

## Overview

**Writing skills IS Test-Driven Development applied to process documentation.**

Write pressure scenarios with subagents (RED: watch baseline fail without skill), write minimal `SKILL.md` addressing observed rationalizations (GREEN: verify compliance), and close loopholes (REFACTOR).

**REQUIRED BACKGROUND:** `superpowers:test-driven-development`.

## The Iron Law

```
NO SKILL WITHOUT A FAILING TEST FIRST
```

Applies to NEW skills AND EDITS to existing skills. No exceptions.

## Directory & SKILL.md Structure

```
skills/
  skill-name/
    SKILL.md              # Main reference (required)
    supporting-file.*     # Only for heavy reference (100+ lines) or reusable scripts
```

**Frontmatter (YAML):**
- Only `name` (letters, numbers, hyphens) and `description` (max 1024 chars total).
- `description`: Third-person, starts with `"Use when..."`, lists concrete triggering conditions/symptoms ONLY. **NEVER summarize the skill's workflow in `description`** (causes agents to follow the short description instead of reading `SKILL.md`).

```markdown
---
name: skill-name-with-hyphens
description: Use when [specific triggering conditions and symptoms]
---
```

## Token Efficiency

- Frequently-loaded skills: <200 words. Other skills: <500 words.
- Move flag lists to `--help`.
- Cross-reference by skill name (`**REQUIRED SUB-SKILL:** Use superpowers:test-driven-development`), never `@` links (which force-load files).
- One runnable code example in the most relevant language — never multi-language duplicates.
- Use flowcharts ONLY for non-obvious decision points or process loops.

## Match the Form to the Failure

| Baseline failure | Right form | Wrong form |
|---|---|---|
| Violates rule under pressure | Prohibition + rationalization table + red flags | Soft guidance ("prefer...", "consider...") |
| Wrong output shape | Positive recipe / contract: state exact output parts in order | Prohibition list ("don't restate") |
| Omits required element | Structural: REQUIRED field/slot in template | Prose reminders |
| Conditional behavior | Conditional on observable predicate | Unconditional rule + exemption clauses |

## Bulletproofing Discipline Skills

1. **Close loopholes explicitly:** Forbid specific workarounds ("Don't keep untested changes as reference").
2. **Spirit vs Letter:** State `"Violating the letter of the rules is violating the spirit of the rules."`
3. **Rationalization Table:** Capture verbatim excuses from baseline runs and counter each.
4. **Red Flags List:** Bullet list of self-check triggers requiring immediate stop.

## Skill Creation Checklist

**RED Phase:**
- [ ] Create pressure scenarios (3+ combined pressures for discipline skills)
- [ ] Run WITHOUT skill and record baseline behavior + rationalizations verbatim

**GREEN Phase:**
- [ ] `name` uses letters, numbers, hyphens only
- [ ] `description` starts with `"Use when..."`, third-person, no workflow summary
- [ ] Core sections address specific baseline failures from RED
- [ ] Form matches failure type; micro-tested against no-guidance control (5+ reps) if shaping behavior
- [ ] Run scenarios WITH skill and verify agent compliance

**REFACTOR & Deployment:**
- [ ] Counter new rationalizations in table + red flags list and re-test
- [ ] Commit skill to git

---
name: plan-feature
description: "Use ONLY when the user asks to plan a new feature, refactor, or architectural change in this repository. Guides research, a reviewed draft, and a committed plan under docs/plans/. Do NOT use for bug fixes, small edits, or single-file changes."
---

# Plan a Feature

Produce a reviewed, risk-adjusted plan before writing any code.

> Do not run `mdformat` on this file. It destroys the frontmatter.

## Phase 1: Discover

1. Read `AGENTS.md`, `docs/design.md` and the `.rules/` files that match the change.
1. Map the affected code: every call site of any signature you plan to change, with a count.
1. Read one existing engine, stage or estimator from end to end, with its tests.
1. Verify library behavior from its source or documentation, not from memory.

## Phase 2: Draft

Write `docs/plans/<slug>-plan.md` with a `**Status:**` line under the title and these sections:

1. **Goal**, in one or two sentences.
1. **Scope**: what is in, and what is out.
1. **Architecture**: a file tree with `NEW` and `MOD` markers.
1. **Public interfaces**: complete signatures and array shapes.
1. **Implementation order**: commit-sized milestones, each ending in `make check`.
1. **Testing strategy**: what each result is checked against, and why that check is independent.
1. **Risks and Gaps**: a table of risk and resolution.
1. **Assumptions**: every empirical claim the plan rests on.

## Phase 3: Risk review

Follow `.rules/plan-review.md`, and check the risks that recur here:

- **Identifiability.** Could two different worlds give the same records? Then no estimator can recover the answer.
- **Engine agreement.** Do expected counts still match `World.expected()`?
- **Random streams.** Does the change alter existing draws? If so, say that saved results will change.
- **Pickling.** Can everything in a `Cell` and `Analysis` cross a process boundary?
- **Private data.** Would any committed file reveal real counts or unpublished results?

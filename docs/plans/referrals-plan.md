# Medical referrals: a second application

**Status:** ✅ Completed (2026-12-30). All four steps are built. The first study's estimates are bit-identical before and after.

_Original status: 📋 Not started (2026-12-30)._

## Goal

Test whether the library fits a question unrelated to its first one: do doctors refer some patient groups less often, or do the records only make it look that way?

## Scope

In: a study in `research/referrals/` with made-up data, and the smallest library changes that it needs.

Out: real patient data, clinical claims, doctors as repeat agents (`research/repeat_people` covers dependence), and renaming "actor" and "target".

## What does not fit

1. **Both sides share one list of groups.** Here one side is an outcome (`referred`, `not referred`) and the other a patient group. Padding one list with unused groups would work, but would also accept nonsense, such as an outcome mislabeled as a patient group.
1. **An estimand cannot say within what.** Comparing patients of the same doctor and of the same practice are different questions with different true answers. An estimator that merges strata by itself would be scored against the wrong truth.

## Public interfaces

| Change            | Before            | After                                                                                       |
| ----------------- | ----------------- | ------------------------------------------------------------------------------------------- |
| `World.groups`    | `tuple[str, ...]` | `Groups(actors, targets)`, a named tuple                                                    |
| `World.create`    | `groups`          | `groups` for both sides, or for actors when `target_groups` is given                        |
| `Pipeline.kernel` | `kernel(size)`    | `kernel(n_actors, n_targets)`                                                               |
| `OddsRatio`       |                   | `within: Array \| None`, one label per stratum; strata with the same label are merged first |

Calls such as `estimand.value(counts, world.groups)` stay as they are. The manifest schema becomes 2, because `World` is described differently.

## Implementation order

1. Separate groups for each side.
1. `OddsRatio.within`.
1. The study, with tests.
1. Documentation and the v1 plan.

Each ends with `make check`.

## Testing strategy

- Refactor: the first study must give bit-identical estimates before and after.
- Unequal sides: engine means against theory with two actor groups and three target groups.
- `within`: against tables merged by hand, and the case where merging strata creates a gap that no stratum has.
- Study: each world's truth is checked in closed form, not only by simulation.

## Risks and Gaps

| Risk                                                                 | Resolution                                                                                                                  |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| The refactor changes random draws and so saved results               | Bit-identical check                                                                                                         |
| Worlds tuned to look alike seem like evidence                        | Say that they are built to match, and that all inputs are made up                                                           |
| `recording_ratio_to_explain` is misread here                         | It covers events that vanish. An unrecorded referral stays in the data as "not referred", so the study solves for that case |
| Merged odds ratios differ from within-stratum ones even without bias | Each estimand has its own truth; explain it in the study                                                                    |

## Assumptions

- Every visit in the data needed a decision about referral. Real data would have to establish that.

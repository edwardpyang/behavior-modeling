# Death certificates: a question whose answer is known

**Status:** ✅ Completed (2026-12-30). All four steps are built. The first study's estimates are bit-identical before and after.

_Original status: 📋 Not started (2026-12-30)._

## Goal

Test the library on real published figures. Death certificates often mislabel American Indian or Alaska Native people, and CDC has measured how often. The error is large enough to reverse a comparison.

## Scope

In: a study in `research/death_certificates/` from published tables, error rates that vary by stratum, and the 1973 Berkeley admissions data as a test of `OddsRatio.within`.

Out: individual records, new estimates of mortality, and any claim about why death rates differ.

## What does not fit

The measured error differs by age, but `Pipeline` applies one kernel to every stratum. The true gap differs by age too, but `World` allows one association for all strata. (The second was found while writing the study.)

## Public interfaces

| Change                  | Before                          | After                                                         |
| ----------------------- | ------------------------------- | ------------------------------------------------------------- |
| `World.affinity`        | `[I, J]`                        | also `[S, I, J]`                                              |
| `World.with_odds_ratio` | one `value`                     | also one per stratum                                          |
| Stage probabilities     | scalar, or by true pair         | also `[S, ...]`, one entry per stratum                        |
| `Pipeline.kernel`       | `[I, J, I+1, J+1]`              | `[K, I, J, I+1, J+1]`, where `K` is 1 or the number of strata |
| `Stage.apply`           | takes and returns the old shape | takes and returns the new one                                 |

## Implementation order

1. Error rates and associations by stratum.
1. The Berkeley test.
1. The study, with tests.
1. Documentation, and the rule about real figures in `AGENTS.md`.

Each ends with `make check`.

## Testing strategy

- Refactor: the first study must give bit-identical estimates before and after.
- Error by stratum: both engines against theory, and against separate worlds for each stratum.
- Source tables: published rates must equal the standard-weighted average of the age rates, and corrected rates must equal recorded rates times the correction. This catches copying mistakes.

## Risks and Gaps

| Risk                                                                       | Resolution                                                                                                                                |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Circular: CDC's corrected rates were made with the same error rates        | Say that reproducing the recorded rates checks the machinery, not CDC. Use the separate Indian Health Service linkage as outside evidence |
| Only the net correction is published by age, not both kinds of mislabeling | Use the net correction by age. It fixes how many deaths are recorded for the group, which is all that the comparison uses                 |
| Figures copied wrongly from the source                                     | The arithmetic checks above                                                                                                               |

## Assumptions

- Living people are labeled correctly in the census, as CDC's correction also assumes.

# Shares and rates

**Status:** ✅ Completed (2026-12-30). All three steps are built.

_Original status: 📋 Not started (2026-12-30)._

## Goal

Let `Experiment` score shares ("61% of injured cyclists had no collision") and rates ("deaths per 100,000, age-adjusted"), as it already does odds ratios. Two studies needed one and had to compute it by hand.

## Scope

In: one share or rate, the ratio of two, direct standardization, and use of both in the two studies that wanted them.

Out: differences between shares or rates, recoding groups first (`Scheme`), merging strata before standardizing (`within`), exact or gamma intervals, and error in the population counts that a rate divides by.

## Architecture

```text
src/socialsim/
├── fraction.py      NEW: Share, Rate, Fractions, Measurement, standardized
├── estimand.py      MOD: Estimand protocol; the group lookup becomes shared
├── experiment.py    MOD: any estimand; bias on its own scale
├── identify.py      MOD: ratio_by_stage takes any estimand
└── __init__.py      MOD
tests/test_fraction.py                 NEW
research/crash_records, death_certificates   MOD: use them
README.md, docs/design.md, docs/plans/socialsim-v1-plan.md   MOD
```

## Public interfaces

| Name                                                                      | Meaning                                                                                                        |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `Share(actor, target, versus=None, actors_counted=None, standard=None)`   | Share of `target`'s events whose actor is `actor`. With `versus`, its ratio to the share among those targets   |
| `Rate(target, population, actor=None, versus=None, standard=None, per=1)` | Events for `target` divided by a known population, `[J]` or `[S, J]`. With `versus`, a ratio of rates          |
| `standard`                                                                | One weight per stratum. Without it, strata are pooled                                                          |
| `standardized(fractions) -> Measurement`                                  | The estimator for both, and their default                                                                      |
| `Measurement(point, se, p, scale)`                                        | Like `Estimate`, on a log scale, or logit for a single share. `p` is NaN when there is nothing to compare with |
| `Analysis.estimator`                                                      | Defaults to the estimand's own. For `OddsRatio` that is still `mantel_haenszel`                                |
| `Summary.measure`                                                         | New: "odds ratio", "share", "share ratio", "rate" or "rate ratio"                                              |

`Estimate` stays for odds ratios only. `recording_ratio_to_explain` and `bounds_given_recording` hold for odds ratios and not for these, and a separate type keeps them apart.

The summary table's headers change from `true OR` and `recorded OR` to `truth` and `recorded`, beside the new `measure` column.

## Method

For stratum `s`, `x` events out of `n`, and weights `w` that sum to 1, the value is `sum(w * x / n)`. Its variance is

- `sum(w² p (1 - p) / n)` for a share, where `n` is counted from the same records;
- `sum(w² x / n²)` for a rate, where `n` is known and `x` is Poisson.

Without `standard`, strata are summed first. The standard error is carried to the log or logit scale by the delta method. A ratio adds the two variances on the log scale.

## Implementation order

1. The estimands, the estimator and the runner, with tests.
1. The two studies.
1. Documentation, and the v1 plan.

Each ends with `make check`.

## Testing strategy

| Claim                       | Checked against                                                                           |
| --------------------------- | ----------------------------------------------------------------------------------------- |
| Old results do not move     | Estimates and truths of all four studies, bit for bit                                     |
| Share ratio and rate ratio  | `statsmodels` intervals and p-values                                                      |
| One share                   | `statsmodels` binomial model with a logit link                                            |
| Standardized rate           | CDC's published age-adjusted rates                                                        |
| Standard errors with strata | The spread of simulated estimates, and interval coverage                                  |
| Which errors cancel         | Closed forms: loss by target group leaves a share alone, and loss by actor group does not |

## Risks and Gaps

| Risk                                                                           | Resolution                                                                                                                       |
| ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| Readers apply odds-ratio rules to shares                                       | An error that depends on the actor only cancels from an odds ratio and not from a share. Test it, and say so in the design notes |
| A single share has no null, so its p-value is NaN and would count as a failure | Failure depends on the estimate and its standard error only. The table shows `-` for rejections                                  |
| Pooling strata hides a change of mix                                           | Pooled and standardized are different questions with different truths, as with `within`                                          |
| A stratum with weight but no events to divide by                               | Not estimable, and counted as failed. Never dropped, because that changes the weights                                            |
| A rate's standard error is too small when most strata have no events           | Known weakness of this formula. Say so; the runner's coverage column shows it                                                    |
| The estimator does not match the estimand                                      | A clear `TypeError` or `ValueError`, tested both ways                                                                            |
| `actor` and `target` differ in argument order between `Share` and `Rate`       | `Rate` needs no actor, so it comes last. Use keywords in the examples                                                            |
| Saved results                                                                  | Manifests of odds-ratio experiments keep the same checksum, so schema 2 stands                                                   |

Corrected later: an error that depends on the actor only cancels from an odds ratio if the actor groups that it pools lose the same share, or have the same mix of targets. See [review fixes](review-fixes-plan.md).

## Assumptions

- The population that a rate divides by is right. When it comes from the same faulty records, use `Share`.
- Events are independent, as for the Mantel-Haenszel standard error. `AgentEngine` shows what happens when they are not.

## Review and results

Changed while building:

- **A `[J]` population is the total over all strata.** The first version added it once per stratum, which shrank rates without warning. Standardizing needs `[S, J]`, and `[J]` is refused there.
- **No spread is not certainty.** If every stratum's share is 0 or 1, the formula gives a standard error of 0. That now counts as a failure.
- **`fraction.py` holds both estimands and their estimator**, because neither is of use alone.

Found:

- `Rate` gives CDC's published age-adjusted rates, 858.9 corrected and 621.6 recorded.
- Every earlier estimate in the four studies is bit-identical, and so are the manifest checksums of the two studies that gained nothing new.
- In the crash study, recording that depended only on the kind of crash would leave the odds ratio right and turn a share of 61% into 36%.

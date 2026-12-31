# Fixes from an outside review

**Status:** ⏳ Partially implemented (2026-12-30). Item 1 is done. Items 2 to 5 are not started.

_Original status: 📋 Not started (2026-12-30)._

## Goal

Fix five findings from an outside review of the library and its studies. Each was reproduced before it was fixed, and has a test that failed before.

## Scope

In: the five items below.

Out: models of perception, persistent people on both sides, encounters, networks, Bayesian calibration and Rust.

## Items

|     | Finding                                                                       | Done when                                                                                          |
| --- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| ✅  | 1. The order of groups changes results when people have habits                | Marginals match for every habit, and agreement between events matches a closed form in every order |
| 📋  | 2. "Loss on one side cancels from an odds ratio" is stated too broadly        | The condition is stated wherever the claim is made, and the counterexample is a test               |
| 📋  | 3. The referrals study says that more data could never separate two causes    | It shows a pair that differs slightly and a pair that is exactly the same                          |
| 📋  | 4. An undefined truth is scored as 0% coverage                                | Bias and coverage are undefined too, and missing errors and p-values are counted apart             |
| 📋  | 5. The COVID-19 study calls exposures contacts, and trusts a p-value too much | The wording matches the source, and the text says how little clustering would undo the result      |

Each ends with `make check`.

## Review

Risks found while planning, and what was done:

| Risk                                                                            | Resolution                                                                   |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Some worlds hide the order effect, because reversing three groups is a symmetry | Test a world where the old engine fails, in all six orders and on both sides |
| A test that repeats the implementation proves nothing                           | Derive the chance of agreement separately, from exponential draws            |
| Zero rates give log 0                                                           | They become minus infinity without a warning, and are never chosen           |
| New random draws change saved results                                           | Version 0.2.0. Studies without `AgentEngine` must stay bit-identical         |
| Correcting a claim too far                                                      | Work out which cases cancel, and test those too                              |

## Results

### 1. Order of groups

**Found.** A person's habit was one uniform draw, read off the cumulative distribution over groups. In a null world with three groups, two strata that share people and a habit of 1, the false-positive rate for the middle group was 59% or 78% depending on the order (3,000 repetitions, ±2 points).

**Changed.** A habit is now one Gumbel draw per person and group, and picks the group with the largest log rate plus draw. All six orders now give 73% to 75% (±2 points). The chance that two events of one person agree matches its closed form in every order.

**Studies.** `referrals`, `death_certificates`, `crash_records` and `superspreading` are bit-identical, and so are the four cells of `covid_contacts` without habits. `repeat_people` and the other two cells of `covid_contacts` have the same model as before, because exposure does not vary within their zones. Their random draws changed:

| Figure                                                       | Before       | After        |
| ------------------------------------------------------------ | ------------ | ------------ |
| `repeat_people`, no habit                                    | 4.5% to 5.5% | 4.5% to 5.9% |
| `repeat_people`, highest rate, repeat actors                 | 79.5%        | 78.8%        |
| `repeat_people`, highest rate, repeat targets                | 74.8%        | 74.2%        |
| `repeat_people`, largest change (100 even actors, habit 0.5) | 23.0%        | 25.5%        |
| `covid_contacts`, coverage at 25% and at 10%                 | 87.9%, 94.4% | 89.5%, 94.6% |

Of the 32 rates in `repeat_people`, none moved by more than 1.8 standard errors. A separate run of the two COVID-19 cells with 20,000 repetitions gave 88.9% before and 88.3% after, and 94.4% and 94.2% (each ±0.4 points).

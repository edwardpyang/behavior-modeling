# Fixes from an outside review

**Status:** ✅ Completed (2026-12-30). All five items are done.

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
| ✅  | 2. "Loss on one side cancels from an odds ratio" is stated too broadly        | The condition is stated wherever the claim is made, and the counterexample is a test               |
| ✅  | 3. The referrals study says that more data could never separate two causes    | It shows a pair that differs slightly and a pair that is exactly the same                          |
| ✅  | 4. An undefined truth is scored as 0% coverage                                | Bias and coverage are undefined too, and missing errors and p-values are counted apart             |
| ✅  | 5. The COVID-19 study calls exposures contacts, and trusts a p-value too much | The wording matches the source, and the text says how little clustering would undo the result      |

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

### 2. When one-sided loss cancels

**Found.** With true events A 40 and 40, B 50 and 10, C 10 and 50, and B recorded 20% of the time, A against B is 0.20 true and recorded. A against B and C is 1.00 true and 2.60 recorded.

**The condition.** For one stratum and loss `r[i]` by actor, the row for A is multiplied by `r[A]` in both columns, which cancels. The row for the pooled others is multiplied by their average rate among events with the target in one column, and among events with the comparison groups in the other. So loss cancels exactly when those two averages are equal. They are if the pooled groups share one rate, or have the same mix in both columns. The same holds with the sides swapped, and for strata that `within` merges.

**Not overcorrected.** Loss by target cancels however many actors are pooled, as long as the comparison is with one target group or with several that lose the same share. When only the named pair is associated, as in the README example and the shared test world, one-sided loss cancels whatever is pooled.

**Changed.** The design notes, the docstrings of `Share`, `recording_ratio_to_explain` and `bounds_given_recording`, the README example and the crash study. No figure moved.

**Studies.** `crash_records` compares single road users and two kinds of crash, so its claim was right. It now says why, and that pooling the other two road users would move the ratio from 6.6 to 6.9. No other study used the claim. `superspreading` and `covid_contacts` say that missing cases evenly does little harm, which is about other quantities and was checked separately.

### 3. Referrals

**Found.** Within doctors, unequal care gives a recorded odds ratio of 0.7259 and missing entries 0.7288. The expected records differ by up to 2 visits in a cell. The README said that more data would not help.

**More data would help more than expected.** Fit both explanations, each the same for every doctor, and take the better one. It is right in 88.8% of 2,000 simulated datasets of 20,000 visits, for both worlds, and in 94.2% and 93.0% at 30,640 visits (at most ±1.4 points). A large-sample formula chose 30,640 as the number for 95%, so it is one or two points too hopeful with 320 doctors' own rates to estimate.

**An exact pair.** Equal care, with an entry rate for group Y of `ratio / (1 - p + p * ratio)` for a doctor who refers a share `p`, has the same expected records as unequal care with that odds ratio. Entry rates run from 74% to 94%, and the tables agree to 1e-14. It works for any ratio up to 1. Above 1 it would need entry rates above 1.

**Changed.** `referrals.py` builds the exact pair, computes the visits and simulates the comparison. The README says which conclusion needs which assumption. The experiment itself did not change, and its ten sets of estimates are bit-identical. No earlier figure moved.

### 4. Undefined truths

**Found.** When the named pair never has an event, the true odds ratio is undefined. If wrong labels record some, the summary showed a bias of `nan`, coverage of 0.0% and 0 failures. An infinite true dispersion and a true share of 0 gave an infinite bias and 0% coverage.

**Changed.** Bias and coverage are undefined when the truth is not finite on the measure's scale. The table shows `undefined` for such a truth and a dash for the rest. `Summary` has two more fields at the end:

| Case                               | Where it shows                                                    |
| ---------------------------------- | ----------------------------------------------------------------- |
| Truth undefined, infinite or 0     | `truth` itself. `bias` and `coverage` are NaN                     |
| No estimate                        | `failed`, as before                                               |
| Estimate without a standard error  | `no_error`. It was counted as failed. It now counts toward bias   |
| Some estimates without a p-value   | `no_p`. One missing p-value used to hide the whole rejection rate |
| A measure that never has a p-value | `rejection` is NaN and `no_p` is 0                                |

The table adds the two counts after the failures only when there are any, as in `3 (+2 no error)`. The library's own estimators give a point and an error together or neither, so no study's figures moved.

### 5. COVID-19 contacts

**Found.** The source counts 8,999 contact events among 8,852 contacts, because some contacts were exposed to several patients. The study called the 8,999 contacts. It also called Hunan's ratio significantly lower (p = 0.024) without saying that this treats contacts as independent.

**Changed.** The study now says exposures, in the code and the text. The difference from Hunan is significant if contacts are independent. It reaches p = 0.05 when the error of the difference is 1.154 times as large, and p = 0.051 at 1.16 times. If 25% of outcomes followed the patient, Zhejiang's estimates would vary 1.31 times as much, and at 10% 1.05 times (about ±0.04, from 4,000 repetitions). The main result, 3.99, stays significant until its error is 2.3 times as large.

No published figure changed in this item, except that the new ones were added.

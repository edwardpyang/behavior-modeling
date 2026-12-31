# Timing: what imperfect dates say about when infection happened

**Status:** ✅ Completed (2026-12-30). All four milestones are built.

_Original status: 📋 Not started (2026-12-30). Reviewed twice. The feasibility checks below were run in scratch scripts._

## Goal

Let the library ask how far imperfect dates can support a claim such as "73% of spread happened before symptoms". The first study uses 93 pairs from Guangdong's 2021 Delta outbreak.

## Scope

In: pairs of an infector and the person infected; the day of infection relative to the infector's symptoms; the incubation period; exposure windows; five ways that dates go wrong; the usual ways to analyze them; one study.

Out: infection dates for named people, infectors who never had symptoms, timing inside `ChainCell`, generation times (they need the infector's own infection date, which the data lack), viral load, and changes in transmission over time.

## Architecture

```text
src/socialsim/
├── timing.py        NEW: Pairs, Dates, PairCell
├── onset.py         NEW: ShareBefore, MeanIncubation, their estimators, share_bounds, free_profile
├── experiment.py    MOD: "recorded" can come from the analysis's own estimator
└── __init__.py      MOD
tests/test_timing.py, tests/test_onset.py   NEW
research/presymptomatic/                    NEW
README.md, docs/design.md, AGENTS.md        MOD
```

## Model

The clock starts when the infector's symptoms do. Infection happens at time `t`, normally distributed, so it can come first. The infected person's symptoms follow after an incubation period, which has a gamma distribution. Records hold whole days: the first and last day of exposure, and the day of symptoms.

`Dates` then makes these errors, in this order:

| Error         | What it does                                                                                                                                              |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `followed`    | The outbreak is growing at a given rate and is analyzed before it ends, so pairs that take longer are less often seen                                     |
| `window`      | The day of infection is known only to lie in a window. Window lengths come from a given distribution, and the day is equally likely to be anywhere in one |
| `traced_from` | Contacts are traced only from some day before symptoms, so earlier infections are missed                                                                  |
| `recall`      | Days of symptoms are remembered wrongly                                                                                                                   |
| `heaped`      | Some infections close to the day of symptoms are written down as that day                                                                                 |
| `reversed`    | Pairs in which the infected person fell ill first are kept, dropped or turned around                                                                      |

Every step is a linear change to the table of first day, last day and symptom day. Expected records are therefore exact, as in the rest of the library.

## Public interfaces

| Name                                                        | Meaning                                                                               |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `Pairs(mean, sd, incubation_mean, incubation_shape, pairs)` | The world                                                                             |
| `Dates(...)`                                                | The errors above. All are off by default except `window`, which is one day            |
| `PairCell(pairs, dates)`                                    | One condition for `Experiment`                                                        |
| `ShareBefore()`, `MeanIncubation()`                         | Estimands. True values come from the true times                                       |
| `window_start`, `window_middle`, `window_end`               | Estimators that place every infection at one point of its window                      |
| `joint_fit`                                                 | Maximum likelihood for both distributions, over every day in each window. The default |
| `share_bounds(table)`                                       | The lowest and highest share that the days allow, with nothing assumed                |
| `free_profile(table)`                                       | The most likely share on each day, with no curve assumed. A diagnostic, for spikes    |

**Runner change.** `recorded` is now the estimand's value in expected records. Here the methods disagree even with unlimited data, so it must be what *each analysis* would find. An estimand can say so, and the others keep their behavior.

## Implementation order

|      | Milestone                       | Done when                                                      |
| ---- | ------------------------------- | -------------------------------------------------------------- |
| 1 ✅ | `recorded` by analysis          | Every existing estimate and manifest checksum is bit-identical |
| 2 ✅ | Pairs, dates and the estimators | The checks below pass                                          |
| 3 ✅ | The study                       | It says what Guangdong's dates do and do not establish         |
| 4 ✅ | Documentation                   |                                                                |

### What changed while building

- **Order of the errors.** They now happen in this order: `followed`, `recall`, `traced_from`, `heaped`, `window`, `reversed`. Tracers look back from the *reported* day of symptoms, so misremembering comes before tracing.
- **`recall` moves the infector's day only.** That day is the zero of the clock. Errors in the infected person's day are left out, because they can contradict the window.
- **Growth ignores the wait for pairs in which the infected person fell ill first.** Such a pair is seen once the infector is ill too. The closed form in the testing table holds when that never happens, and a simulated calendar checks the rest.
- **`Pairs(together=...)` was added**, so that pairs from one event can be simulated. That gives the test of dependent pairs that the risk table asks for.
- **`fit_times` takes the curve**, so that the study can compare several.

### What the study found that this plan did not expect

- **The spike on the day of symptoms is probably one event.** This plan asked whether it was real or heaped. Of the 15 pairs known to be infected on that day, 12 share the infector's day of symptoms and the same one-day window.
- **There are signs that the share rose during the outbreak**, but they depend on the cut: p = 0.008 at the median day, 0.74 a day later, and 0.08 allowing for the choice. A change would account for the prediction that failed on real dates. This plan had left changes over time out of scope, and `Pairs` still does.
- **Clustering can be approximated after all**, by grouping pairs with equal dates. The interval widens from 69–85% to 65–95%, and that is probably still too narrow with 17 groups.

### Review after building

An independent review found no error in the model, the likelihood or the fits. It did find that the first version of the study called the change significant from one cut, that a strict tolerance hid how much late tracing could conceal, and that tests did not protect the statistics of the study. All three were corrected.

## Testing strategy

| Claim                          | Checked against                                                                                                                       |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| Draws match expected records   | Simulation, for each error alone and all together                                                                                     |
| Growth                         | Closed form: a gamma incubation period with rate `b` appears to have rate `b + r`, and the mean time of infection moves by `-r * sd²` |
| Mean gap between symptoms      | Mean time of infection plus mean incubation period                                                                                    |
| `joint_fit`                    | It recovers the truth when its assumptions hold, and its intervals cover it 95% of the time                                           |
| `share_bounds`, `free_profile` | Small examples by hand                                                                                                                |
| Guangdong                      | The published 73.1% and 5.8 days                                                                                                      |

### Feasibility checks already run

**Guangdong's 93 pairs:**

- The days alone put 35 infections before the infector's symptoms, 15 on the same day and 8 after. The other 35 could be either. So the share before is between 38% and 91%, and the published interval is 33% to 91%.
- Placing every infection at the start, middle or end of its window gives 73%, 65% and 38%. The published figure is 73.1%.
- `joint_fit` gives 78% (73% to 84%) and an incubation period of 5.8 days. With no curve assumed, 55% fall on earlier days and 33% on the day of symptoms.
- 16% of pairs have an exact exposure on the day of symptoms. The model expects 7%. Real spread or heaping could cause this, and the dates cannot say which.

**Simulated pairs with a true share of 70% to 71%:**

| Error                                 | `joint_fit` | Start of window | Middle |  End |
| ------------------------------------- | ----------: | --------------: | -----: | ---: |
| None                                  |        0.72 |            0.75 |   0.65 | 0.46 |
| Symptoms misremembered by 2 days (sd) |        0.66 |            0.71 |   0.62 | 0.46 |
| Reversed pairs dropped                |        0.67 |            0.72 |   0.62 | 0.42 |
| Reversed pairs turned around          |        0.70 |            0.75 |   0.65 | 0.43 |
| Traced from 4 days before             |        0.68 |            0.73 |   0.63 | 0.43 |
| **Traced from 2 days before**         |    **0.53** |            0.64 |   0.45 | 0.31 |
| **Outbreak growing 20% a day**        |    **0.84** |            0.86 |   0.80 | 0.60 |
| 30% heaped on the day of symptoms     |        0.68 |            0.59 |   0.52 | 0.38 |

So reversed pairs, which prompted this plan, matter little. Late tracing and growth matter most, in opposite directions.

**A test on real dates.** Guangdong's outbreak ended, so every pair was followed up. Using only what was known on day 12, the mean incubation period is 4.1 days, and at the end it is 5.8. That supports the growth error. The share before symptoms was 76% on day 12 and 78% at the end, which does **not** show the rise that the simulation predicts.

## The study

`research/presymptomatic/` asks:

1. What do the days establish without a model, and how much do assumptions add?
1. Which errors would change the answer, and how large would they have to be?
1. How do estimates change as an outbreak is followed? This is the test on real dates.

**The data.** The [repository](https://github.com/XinHKU/Delta-variant) of [Kang and others (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8915401) has no license. Do not commit its rows. The study reads them from a path outside this repository, and commits only totals, with the source. Without the file it still runs, on simulated pairs like these. Tests use made-up pairs.

## Risks and Gaps

| Risk                                                                               | Resolution                                                                                                                                                         |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Not identifiable:** a spike on the day of symptoms can be real or heaped         | Show both readings. Do not choose                                                                                                                                  |
| **Not identifiable:** early infections missed by late tracing leave no trace       | 27 of 93 windows start more than 4 days before symptoms, so there was no firm cut there. Fewer may still have been found. Report how much would have to be missing |
| "Before symptoms" within one day                                                   | Times are continuous in the model and whole days in the records. State how the day of symptoms is split                                                            |
| A normal curve is an assumption                                                    | Compare several curves. In scratch fits they gave 67% to 71% on earlier days, against 55% with no curve                                                            |
| Pairs that share an infector are not independent, and the data do not say which do | Intervals are too narrow by an unknown amount. Say so. Test it in simulation                                                                                       |
| Three rows are identical to others                                                 | They may be real. Keep them, and report the result without them                                                                                                    |
| The infected person's symptoms may have shaped the reported window                 | Assumed not. State it                                                                                                                                              |
| Delta in 2021, partly vaccinated                                                   | Do not compare its times with 2020 figures as if one were wrong                                                                                                    |
| `joint_fit` is slow in many repetitions                                            | Work on the table of distinct records, not on pairs. Time it in milestone 2                                                                                        |
| The model is given the errors that it then finds                                   | Say so. The as-followed test is the only part that real dates can contradict, and they partly did                                                                  |

## Assumptions

- Within a window, infection is equally likely on any day, before the model weighs it.
- Time of infection and the infected person's incubation period are independent.
- Direction is right except where `reversed` says otherwise. The source set it by contact tracing and dates of symptoms. It does not say that genomes settled any pair.

## Review

First review: generation times were cut, because the data do not hold the infector's own infection date. Heaping was added after a third of the free profile fell on one day. Misremembered dates and reversed pairs stayed, but are no longer the main question.

Second review: `recorded` had to depend on the analysis, or the table would have hidden that the methods disagree. The test on real dates was added, with the part that failed. A column first read as "groups of patients" turned out to be the infector's day of symptoms, so clustering cannot be corrected.

# socialsim v1 plan

**Status:** ⏳ Partially implemented (2026-12-31). Milestones 1–6 are done. Milestone 7 is partly done, in [its own plan](contact-networks-plan.md): networks work, without Rust, and have been tried on made-up data only.

## Goal

Give researchers a tested way to learn how observation errors and dependence between events affect their conclusions.

## Scope

In: categorical groups, stratified events, pair-dependent observation errors, independent and persistent-person engines, odds-ratio estimands, identifiability tools, reproducible experiments.

Out of v1: language-model agents, GPUs, distributed execution, pedestrian physics, built-in Bayesian inference, and domain-specific assumptions in the library.

## Milestones

|     | Milestone                                    | Done when                                                                                                           |
| --- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| ✅  | 1. World, pipeline, aggregate engine         | Expected and simulated records agree                                                                                |
| ✅  | 2. Estimands and estimators                  | Mantel-Haenszel and conditional logit match statsmodels                                                             |
| ✅  | 3. Agent engine                              | Means match the aggregate engine for every setting, and variances when there is no habit                            |
| ✅  | 4. Experiments, identifiability, first study | Results do not depend on worker count; `research/repeat_people` runs                                                |
| ✅  | 5. Real-count check                          | A published power table is reproduced from real stratum counts held outside this repository                         |
| ✅  | 6. Second application                        | An unrelated question fits. It needed two interface changes, below                                                  |
| ⏳  | 7. Networks or adaptive behavior             | [Contact networks](contact-networks-plan.md) are built and do not need Rust. A study of real records waits for data |

Contagion is the first such need. It was planned and built separately in [transmission](transmission-plan.md), and did not need a network.

### What milestone 5 found (2026-12-30)

The library reproduced an outside report's odds ratios, intervals and association tests from its real counts. It also reproduced every entry of the report's directly simulated power table to within 3 points, once two differences were found:

- **Target totals.** `with_odds_ratio` let the target group's total grow with the odds ratio. `hold_target_totals` now prevents that.
- **Added counts.** The report's simulation added half a count per group to every stratum, which overstated power for rare groups. Do not smooth sparse strata toward equal shares. Blend them toward a wider area's shares, which keeps the real totals.

The counts and the report's figures are not in this repository, so this check cannot run in CI.

### What milestone 6 found (2026-12-30)

The original test was that an unrelated question fits *without* changing the core interfaces. It did not pass. [Medical referrals](referrals-plan.md) needed two changes:

- **Separate groups for each side.** The library assumed that both sides shared one list.
- **`OddsRatio.within`.** An estimand could not say at which level it compares.

The world, pipeline, engines, estimators and experiment runner otherwise worked as they were, and the first study's estimates are bit-identical. Two things still fit poorly:

- "Actor" and "target" read oddly when one side is an outcome.
- `recording_ratio_to_explain` covers lost records only. The study had to solve for wrong ones itself. Add this to the library if a second study needs it.

### After milestone 6: a known answer (2026-12-30)

[Death certificates](death-certificates-plan.md) was the first study with published real figures. It reproduced the recorded ratio in every age band to within 0.01, and needed two more changes: error rates and associations that vary by stratum. The 1973 Berkeley admissions data are now a test of `OddsRatio.within`.

The last two studies each needed interface changes, so the next one was set as a test: it had to fit the library as it stood at commit `253ce28`.

### The frozen-interface test (2026-12-30)

It passed. [Crash records](../../research/crash_records/README.md) needed no change to `src/`. It is the first study of records that were never made, using published real figures.

That supports calling the interface stable for one kind of question: comparing groups by an odds ratio, with errors in reporting or labeling. It did not cover:

- **Shares and rates.** The study's plainest result is a share, 61% against 9%, and the death certificate study's is an age-adjusted rate. Both had to be computed outside `Experiment`. [Added since](shares-and-rates-plan.md).
- **Missing labels and repeat people**, which no study here has tried on real data.

### A second study that fit without changes (2026-12-30)

[COVID-19 contacts](../../research/covid_contacts/README.md) needed no change to `src/`. It is the first study to use the ratio of two shares.

## Testing strategy

- Estimators: compared with statsmodels, an independent implementation.
- Engines: compared with closed-form expected counts, and with Poisson variance.
- Observation: closed-form cases, such as recording that multiplies an odds ratio by a known factor.
- Experiments: identical arrays for one, two and three workers.

## Risks and Gaps

| Risk                                                            | Resolution                                                   |
| --------------------------------------------------------------- | ------------------------------------------------------------ |
| Made-up strata hide problems in real data                       | Milestone 5                                                  |
| The interfaces fit only one kind of study                       | Milestone 6 comes before new engine features                 |
| Readers take a simulated mechanism as evidence that it happened | `.rules/statistical-honesty.md`; limits stated in each study |
| Real counts reach a public repository                           | `.gitignore`, and the rule in `AGENTS.md`                    |

## Assumptions

- Vectorized NumPy is fast enough for v1. The first study draws 64,000 datasets of 25,000 events, each analyzed two ways, in about four minutes on two cores.

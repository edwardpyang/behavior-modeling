# Design

## Model

For stratum `s`, actor group `i` and target group `j`:

```text
expected[s, i, j] = intensity[s] * actors[s, i] * targets[s, j] * affinity[i, j]
```

Exposure (`actors`, `targets`) can differ in every stratum. `affinity` is any tie between groups beyond exposure. It is the same in every stratum unless given for each one. All ones is the null hypothesis.

A pipeline composes stages into `kernel[k, i, j, a, b]`, the chance that a true `(i, j)` event in stratum `k` is recorded as `(a, b)`. One entry covers every stratum when the errors are the same everywhere. Expected records are the expected events multiplied by the kernel.

## Decisions

**Errors depend on both groups.** Loss that depends on the pair biases an odds ratio even between single groups, so every stage accepts pair-specific probabilities.

**Loss that depends on one side cancels from an odds ratio only if pooling allows it.** It cancels when, on that side, the question pools no groups that lose different shares of their events. It also cancels when the pooled groups differ in loss and have the same mix across the other side within each stratum, which holds when only the named pair is associated. Otherwise it does not. Take true events against X and Y of 40 and 40 for A, 50 and 10 for B, and 10 and 50 for C, and lose 80% of B's events. The odds ratio for A against B is 0.20, true and recorded. For A against B and C together it is 1.00 true and 2.60 recorded.

`OddsRatio` pools all other actors and all other targets unless told otherwise. A `Scheme` also pools groups, and `within` pools strata, which matters if loss differs between them. Pooling on one side does no harm when loss depends only on the other. All of this is about the odds ratio in one stratum. When strata have different ones, loss can also change their weights in the summary, as noted below.

**The two sides have their own groups.** They can be the same, as when people of the same groups are on both sides, or different, as with an outcome and a patient group. "Actor" and "target" are only names for the rows and columns.

**The level of comparison is part of the question.** `OddsRatio(within=...)` merges strata before comparing. "Within the same doctor" and "within the same practice" have different true values, so the level belongs to the estimand. An estimator that merged strata itself would be scored against the wrong truth.

**A lost record and a wrong record are different.** `Reporting` removes an event. `ActorLabelError` can leave it in the data with the wrong outcome, as when a referral is never entered and the visit counts as "not referred". `recording_ratio_to_explain` covers lost records only.

**Errors and associations can vary by stratum.** The death certificate study needed both. One average error rate gave nearly the right total and the wrong answer for most ages.

**One kernel for every engine.** An observation model is written once. Engines cannot disagree about it.

**An estimand is required.** "Bias" means nothing without saying bias in what. `OddsRatio` also carries which actor groups are counted and how groups are recoded, because both change the question.

**Shares and rates follow different rules from odds ratios.** Loss that depends on the actor can cancel from an odds ratio, as above. It does not cancel from a share. Loss that depends on the target does, unless `versus` pools targets that lose different shares, or strata that do are pooled because there is no `standard`. A rate falls with every unreported event, and a ratio of rates is right only if the same share of events is lost on both sides of the ratio. So `recording_ratio_to_explain` and `bounds_given_recording` accept odds ratios only, and shares and rates have their own result type, `Measurement`.

**A share divides by the records and a rate by something outside them.** The death certificate study needed the difference. Labels were wrong for people who died and right for the census, so its rates divide by a population that the errors never touch. If both came from the same records, the question would be a `Share`.

**Pooled and standardized figures are different questions.** Without `standard`, a different mix of strata changes a share or rate. The weights therefore belong to the estimand.

**Each estimand has a scale.** Bias, standard errors and intervals are on the log scale, or the logit scale for a single share, which cannot pass 0 or 1. A single share or rate has no natural null, so it has no p-value.

**An undefined truth has no bias or coverage.** An odds ratio has no finite value on the log scale when a pair never has events, and neither has an infinite dispersion or a share of 0. The summary then leaves bias and coverage undefined, and does not report 0% coverage. It counts repetitions without an estimate, estimates without a standard error and estimates without a p-value apart, and each figure uses all repetitions that have what it needs.

**Non-identification is a result.** `equivalent_null` constructs a rival explanation. `recording_ratio_to_explain` and `bounds_given_recording` say how strong it would have to be. No milestone requires recovering something the records do not determine.

**Habits keep the marginals exact, and the order of groups does not matter.** In `AgentEngine`, a habit is a fixed liking for each group on the other side: one Gumbel draw per person and group. An event that follows the habit goes to the group with the largest log rate plus liking. Each event then keeps the world's probabilities exactly, and only the *dependence* between a person's events changes. Differences between the engines are therefore caused by dependence alone.

Version 0.1.0 gave each person one fixed uniform draw and read it off the cumulative distribution over groups. The probabilities of single events were right. But when exposure differed between strata that share people, how much a person's events agreed depended on the order in which the groups were listed. In one null world with three groups, two orders gave false-positive rates of 59% and 78%. Results with a habit from that version are affected if exposure varies within a zone. They are not if it is constant there, because a person's habit then picks one group for good in either version.

**Changing an odds ratio changes the data unless told not to.** `World.with_odds_ratio` adds events of one pair, as a real change in behavior would. That also gives the study more data, which raises power. `hold_target_totals=True` keeps each stratum's expected events per target group and changes only who the actors are. Use it to compare power at a fixed sample size. The totals are held in expectation; each draw still varies around them.

**Named random streams.** The key is seed, repetition, component and cell name. Adding a cell or a worker changes nothing else. `common_random_numbers` drops the cell name on purpose.

**Contagion has its own world.** `World` draws events that do not affect each other, so `Outbreak` stands beside it. An experiment runs any condition that can state its truth, its expected records and a random draw. Questions check which kind of records they get.

**Expected records stay exact for outbreaks.** Tracing is a linear change to the distribution of infections per case. Every recorded cluster is itself a chain in which each case has only its recorded infections, so cluster sizes are exact too, even when links and cases are both missed.

**Unevenness needs a source.** The same mean and dispersion can come from settings that differ or from people who differ (`Outbreak.person`). Complete records of totals look alike, and incomplete tracing changes them in different ways. Do not assume one without saying so.

**Expected dates are exact too.** Infection has a continuous time, and records hold whole days. The chance of each pair of days comes from one integral over the time of day. Every error in `Dates` is then a linear change to a table of days, so no simulation is needed to say what unlimited records show.

**Sometimes records have no answer until a method interprets them.** A table of windows does not contain a share of infections before symptoms. Methods disagree about it even with unlimited data. `ShareBefore` and `MeanIncubation` therefore set `needs_method`, and `recorded` is then what each analysis would find. For every other question it is the estimand's own value in the records.

**Tracers see reported days.** `Dates` moves the infector's day of symptoms before it applies the limit on tracing, because contacts are traced back from the day that was reported.

## Assumptions and omissions

- Total events per stratum and group are Poisson in both engines. Repeat people do not make the *totals* more variable, only the choice of person and the other party.
- `AgentEngine` has persistent people on one side at a time.
- People stay in one zone and keep one habit. Likings for different groups are independent, so a habit for one group says nothing about which other group comes second.
- `agents_per_group` gives every group the same number of people, so people in a group with more events repeat more. That is an assumption about the group. `events_per_person` avoids it by sizing each group to its events.
- When the true odds ratio differs between strata, the Mantel-Haenszel estimand is a weighted summary. Observation can change the weights, so `recorded` can differ from `truth` even without bias inside any stratum.
- `Rate` treats its population as known and right.
- `Outbreak` has no time, no immunity, and no limit on contacts except `most` for each setting. Tracing one link does not depend on others.
- `Pairs` takes the time of infection and the incubation period as independent, and the same throughout an outbreak. Infectors who never have symptoms have no place in it. Generation times are left out, because they need the infector's own time of infection.
- `Dates` errs in the infector's day of symptoms only. Any day in a window is equally likely before a method weighs it.
- `fit_times` assumes that pairs are independent and that none are missing because of their dates. `Pairs(together=...)` shows what shared events do to its intervals.
- `Dispersion` is the negative binomial closest to the counts. When settings differ a lot the counts are not negative binomial, and the usual intervals are too narrow.
- `ClusterReproduction` assumes that each cluster is a whole chain that has ended.
- The error of a standardized share or rate is too small when most strata have no events. The coverage column shows when this matters.
- Interval coverage is for the *true* value. It falls when recording is biased, even if the standard error is right.

## Reproducibility

`Experiment.manifest()` holds the configuration, a checksum, and package and platform versions. Large arrays appear as checksums, so keep the inputs too.

NumPy may change its distribution methods between versions. Exact reproduction needs the versions in `uv.lock`; the statistics should agree within simulation error in any version.

## When Rust would be worth it

The engine is NumPy. Move `AgentEngine` behind the same `Engine` protocol to Rust when both hold:

1. A study needs behavior that cannot be vectorized, such as people reacting to earlier events or to neighbors.
1. Profiling shows that the engine, and not the estimators, limits that study.

Existing tests would then compare the Rust engine with the current ones.

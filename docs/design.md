# Design

## Model

For stratum `s`, actor group `i` and target group `j`:

```text
expected[s, i, j] = intensity[s] * actors[s, i] * targets[s, j] * affinity[i, j]
```

Exposure (`actors`, `targets`) can differ in every stratum. `affinity` is any tie between groups beyond exposure. It is the same in every stratum unless given for each one. All ones is the null hypothesis.

A pipeline composes stages into `kernel[k, i, j, a, b]`, the chance that a true `(i, j)` event in stratum `k` is recorded as `(a, b)`. One entry covers every stratum when the errors are the same everywhere. Expected records are the expected events multiplied by the kernel.

A network says who meets whom. For two people `u` and `v` who are both present on a day:

```text
fresh[u, v] = expit(logit(probability[group u, group v]) + log(activity[u]) + log(activity[v]))
chance today = persistence * (met yesterday) + (1 - persistence) * fresh[u, v]
recorded = met, both people seen, and the contact kept by the pipeline
```

The first line is the whole chance on a pair's first day, and on the first day after either person was absent.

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

**A network is a condition of its own, and not an engine.** An engine promises the expected counts of any `World`. A network cannot: nobody meets themselves, and a pair meets at most once a day.

**A persistent pair copies its last day, contact or not.** Copying only contacts would add to them. This way persistence changes how often the same pairs return, and never how many contacts are expected.

**One random number for each pair and day.** It is compared with the chance above. A second one, to decide whether to copy, would tie results to the number of pairs worked on at once. Every contact is drawn before anything about recording, so recording cannot change who meets.

**A contact is split half and half between its two directions.** The table then has the form that other questions expect. The halves are one observation, so totals count contacts.

**Expected contacts are added up over people who are alike.** People of one group and activity have the same chances, so `Network.expected` needs only the total weight of each such kind on each day, where a weight is presence times visibility. Within a kind it adds up products of two different people. It does not subtract squares from a squared total, which can lose every digit. It also avoids matrix products, whose last digits can depend on the number of threads.

**A person is seen or not for a whole day.** Contacts of one person are then lost together. `Pipeline` loses contacts one by one. It must treat both directions alike and leave labels alone, because a contact has no direction and it is not clear what a wrong label for one end would mean.

**Not recorded and not there are different.** `summarize_edges` compares a pair on two days only if both people were present and seen on both. It gives no answer where nobody could have been seen, and 0 where people were seen and met nobody.

**`SameGroupShare` gives no error by default.** Contacts in a network can depend on each other, and one table of counts does not show how much. `standardized` still gives the usual error, for comparison.

**Only pairs with an infected person are drawn.** Pairs in a `Network` do not affect each other. When someone is infected, the day on which they would first infect each other person therefore has an exact distribution, and one draw from it replaces every contact between the two. Everyone is infected on the earliest of these days. The tests compare this with a loop over every contact. It would be wrong for a network with limits on contacts, or with shared events.

**Cases of one day infect others by attempts, and not pair by pair.** The hazard of a pair up to a day is minus the logarithm of the chance that no infection has come by then. Let attempts come to each pair independently, at random, with the hazard as their expected number. The chance that none has come by a day is then right for every day, so the first attempt falls on the right day. The attempts on a million pairs together are one Poisson number, and each falls on one of the pairs at random. Time therefore grows with infections and not with pairs. Three details keep this exact:

- **Several attempts by one case on a day count once.** Of all cases that infect a person on the same day, each is equally likely to be named. Counting attempts would favor a case that meets the person often.
- **People who differ share the hazard of the most active of them.** An attempt is then kept with the ratio of the pair's own hazard on that day to the shared one. The ratio never exceeds 1, because a higher chance of a contact raises the hazard on every day.
- **If an infection is likely or certain, every pair is listed**, because the hazard is then large or infinite. The day comes from the same hazard.

**A typical case cannot infect the person who infected it.** Early growth comes from the largest eigenvalue of infections between kinds of people, counted over pairs of infector and case and not over people. A version that counted people gave 1.78 infections per case in one network where people meet the same others every day, four on average. The right number is 1.35 there, and 1.02 if everyone meets exactly four. In a large crowd the two versions agree, which hid the mistake until lasting pairs were tried.

**`recorded` leaves out people running out.** For an `EpidemicCell` it is what an outbreak with endless people would show. So the gap from the truth is due to reporting, and the rest of the bias comes from the population and from chance.

**Days until a share is infected are not an estimand.** They differ between outbreaks of one world, and an average curve reaches a share on another day than outbreaks do on average. `days_to_reach` therefore describes one draw.

**A `SparseNetwork` draws contacts and not pairs.** Proposals come to pairs in proportion to both activities, and some are dropped so that each pair has exactly its chance. A contact that starts also draws how many days it lasts. New contacts are drawn among everyone, before looking at who is there, so one person's absence changes only their own contacts. It is a class of its own because its draws differ from those of a `Network` with the same seed, and because it gains nothing when most pairs meet. [The plan](plans/sparse-networks-plan.md) has the proof and the measurements.

**Pairs who are likely to meet are listed.** A pair whose odds of meeting are above 1 is listed, and every other pair gets proposals. So the work is at most twice the expected contacts of a day if everyone were there, however uneven activity is. Until version 0.5.0 whole groups were listed or not. One person with nearly all of the activity among 10,000 then caused 48 million proposals for 15,000 contacts. What is kept to choose partners grows with people times groups: about 1.5 MiB for 10,000 people in 8 groups, and 39 MiB in 256.

**A `Campaign` goes through every exposure.** An `Epidemic` draws the first contact that infects, which needs every contact to work on its own. Here the chance depends on how many came before, so contacts are drawn first and then counted. That costs as much as drawing the contacts. It also means that `Campaign.spread` can run on real contacts.

**The trend has one number.** The hazard of exposure `k` is that of the first times `k ** trend`. That covers "one is enough", "several are needed" and "interest fades", and fits with a complementary log-log model. A chance that first rises and then falls does not fit it: look at the table of `exposure_table` too.

**Settings cannot change.** Networks, cells and epidemics keep what they have worked out from their arrays. If someone changed an array in place, results would mix old and new values, and a worker could get others than the main process. So every class of settings that holds arrays keeps read-only copies, through `Settings` in `arrays.py`. Use `dataclasses.replace` to get changed settings.

**Pickled settings are for other processes, and not for storage.** Another version refuses them, with an error that says so. It could hold other things or draw in another way: a `SparseNetwork` of version 0.5.0 would give other contacts for the same seed. Store the inputs and the manifest, and make the settings again.

**Workers get their work once.** `repeat` hands the whole experiment or set of outbreaks to each worker when it starts, and then only numbers. Attendance that only repeats is sent as it is held, and its checksum is taken without writing it out. For 8 million people on 200 days that is 200 bytes and not 1.5 GiB.

## Assumptions and omissions

- Total events per stratum and group are Poisson in both engines. Repeat people do not make the *totals* more variable, only the choice of person and the other party.
- `AgentEngine` has persistent people on one side at a time.
- People stay in one zone and keep one habit. Likings for different groups are independent, so a habit for one group says nothing about which other group comes second.
- `agents_per_group` gives every group the same number of people, so people in a group with more events repeat more. That is an assumption about the group. `events_per_person` avoids it by sizing each group to its events.
- When the true odds ratio differs between strata, the Mantel-Haenszel estimand is a weighted summary. Observation can change the weights, so `recorded` can differ from `truth` even without bias inside any stratum.
- `Rate` treats its population as known and right.
- `Epidemic` lets everyone develop symptoms, and has no overlap between circles of contacts. `early` is exact only without such overlap.
- `Epidemic.contacts` changes contacts for everyone alike. Pairs who met yesterday repeat that as often as ever, so with `persistence` contacts follow a change with a delay. `early` and expected reports describe contacts that stay as they are.
- `Epidemic.protection` lowers the risk of each contact, for good. It can make a protected pair meet *more* often later than an unprotected pair that has not infected each other, so attempts to infect are drawn at a hazard that holds for every level of protection (`highest_hazard`), and not at that of the least protected.
- `Campaign` keeps its response the same over time, takes ads to reach people independently of each other, and lets nobody give it up or meet others because of it.
- `fit_trend` takes people of one kind as alike. If willingness varies among them, the trend comes out too low. If willing people also meet more people who show it, it comes out too high. [A study](../research/sharing/README.md) has the sizes.
- `GrowthFit` takes days as independent. Its intervals are too narrow in an outbreak, and the coverage column shows by how much.
- `Outbreak` has no time, no immunity, and no limit on contacts except `most` for each setting. Tracing one link does not depend on others.
- `Pairs` takes the time of infection and the incubation period as independent, and the same throughout an outbreak. Infectors who never have symptoms have no place in it. Generation times are left out, because they need the infector's own time of infection.
- `Dates` errs in the infector's day of symptoms only. Any day in a window is equally likely before a method weighs it.
- `fit_times` assumes that pairs are independent and that none are missing because of their dates. `Pairs(together=...)` shows what shared events do to its intervals.
- `Dispersion` is the negative binomial closest to the counts. When settings differ a lot the counts are not negative binomial, and the usual intervals are too narrow.
- `ClusterReproduction` assumes that each cluster is a whole chain that has ended.
- The error of a standardized share or rate is too small when most strata have no events. The coverage column shows when this matters.
- `Network` takes presence as known and activity as fixed. Pairs are independent of each other, there is no limit on contacts, and people have no taste for a group beyond the group's own chances. An experiment on one `Network` is about those people only. Draw new ones to ask about people in general.
- `NetworkCell` takes people to be seen or missed independently of each other, apart from outages that the caller sets.
- Interval coverage is for the *true* value. It falls when recording is biased, even if the standard error is right.

## Reproducibility

`Experiment.manifest()` holds the configuration, a checksum, and package and platform versions. Large arrays appear as checksums, so keep the inputs too.

Expected counts are the same for any number of workers or threads on one machine with the same packages. Their last digits can differ between machines or versions.

NumPy may change its distribution methods between versions. Exact reproduction needs the versions in `uv.lock`; the statistics should agree within simulation error in any version.

Version 0.3.0 draws the cases of a day together, so an `Epidemic` with the same seed gives other outbreaks than version 0.2.0, from the same distribution. Results without an `Epidemic` are the same. The manifest holds the version. Version 0.4.0 adds fields to `Epidemic`, which changes the manifest of cells that hold one. Their draws stay the same. Version 0.5.0 changes no draws. Version 0.6.0 changes those of a `SparseNetwork`, from the same distribution, and its manifest then says `proposals 2`. Version 0.7.0 adds `Campaign` and changes no draws.

## When Rust would be worth it

The engine is NumPy. Move `AgentEngine` behind the same `Engine` protocol to Rust when both hold:

1. A study needs behavior that cannot be vectorized, such as people reacting to earlier events or to neighbors.
1. Profiling shows that the engine, and not the estimators, limits that study.

Existing tests would then compare the Rust engine with the current ones.

**Networks do not need it** (2026-12-31, and less since `SparseNetwork`). A study with 400 people, 28 days and 1,000 repetitions took 0.3 minutes of the 10 it was allowed. [The study](../research/contact_networks/README.md#speed-and-memory) has the measurements.

**Epidemics do not need it either** (2027-01-01). One outbreak among 8 million people took 4 seconds if they are alike, 7 with 40 kinds of people, and 27 if everyone has their own activity. [The plan](plans/fast-outbreaks-plan.md#measurements) has the measurements.

Memory limits groups sooner than time limits people. A kernel holds `8 * K * G**2 * (G + 1)**2` bytes for `G` groups, where `K` is 1, or the number of strata if errors differ between them. At 100 groups that is 778 MiB, or 21 GiB for 28 days, and making it takes twice as much. Keep to a few dozen groups, or fewer if loss differs by day.

# Fast outbreaks: epidemics among millions of people

**Status:** ✅ Completed (2027-01-01). Built, tested and measured, and the spread study was run again.

_Original status: 📋 Not started (2027-01-01)._ Follows the [spread plan](spread-plan.md). It changes how `Epidemic.draw` works, and not what it draws.

## Goal

Draw an outbreak among millions of people in seconds, also if they differ in group and activity, from exactly the same distribution as before.

## Scope

In: `Epidemic.draw`, and the attendance table that `Network` keeps.

Out: households, workplaces and other overlapping circles of contacts; `early`, case reports and fits of growth; `Network.draw` and `Network.expected`; Rust. No public signature changes.

## Why it was slow

Cases were handled one at a time. If people were of many kinds, each case also recomputed its chances and drew one random number for every person.

## Design

Everyone infected on one day is handled together.

1. **Hazard.** Let `F(a)` be the chance that a case first infects a given person within `a` days, from `first_infection`, and `H(a) = -log(1 - F(a))`. Persistence, activity and isolation are all in `F`.
1. **Attempts.** Let attempts come to a pair as a Poisson process with `H(a)` expected by day `a`. The chance of none by day `a` is `exp(-H(a)) = 1 - F(a)`, so the day of the first attempt has exactly the right distribution. Pairs are independent, before and now.
1. **Many pairs at once.** For `m` cases and `n` other people, each of one kind, the total is one Poisson number, and each attempt falls on a uniformly random pair. Only attempts cost time.
1. **The earliest counts.** Everyone keeps the earliest day found so far, which can still become earlier. People become cases when that day comes, and cannot be infected again.

What needs care:

- **Two attempts by one case on the same day.** If each attempt had its own time of day, a case that often meets someone would have an earlier best time, and would be named as infector too often. In the old version, each case that infects someone on a day had one random time. So attempts are merged into one for each case, person and day, and only then get a time. Cases are split into batches, and one case is never in two, so no repeat is missed.
- **Chances near 1.** The hazard grows without limit. Where it can exceed 1, every pair is listed and its first day drawn once: the day on which `H` passes an exponential random number. A certain infection has an infinite hazard, which this handles.
- **Courses differ.** Attempts come at the highest hazard of any course. Each has a random height below that, and counts only if the hazard of its own case reaches it. This leaves exactly the attempts of that course.
- **Many kinds of people.** Above 400 kinds, people of one group are sorted into classes of similar activity, and a class uses the hazard of its most active person. If chances take too many values for a table of 16 MB, they are rounded up. Attempts are then too many, and each is kept with the ratio of the pair's own hazard on that day to the one used. This thinning is exact if the ratio never exceeds 1.
- **Why it never exceeds 1.** Let `q` be the chance that the two meet today, given no infection so far. The hazard of the day is `-log(1 - q * risk)`, which rises with `q`. Surviving the day turns `q` into `q * (1 - risk) / (1 - q * risk)`, which also rises with `q`. The next day's `q` is `persistence` times this, plus `1 - persistence` times the chance of a fresh contact. So a higher chance gives a higher hazard on every day.

**Attendance.** `Network` copies `present` so that nobody can change it later. That took 1.5 GiB for 8 million people on 200 days. An array that only repeats values, as from `np.broadcast_to`, is now copied once for each value. The copy is still the network's own. `Network.expected` still writes the table out in full.

## Random numbers

**An outbreak with a given seed is no longer the same as before.** The version becomes 0.3.0, as it became 0.2.0 when the draws of `AgentEngine` changed, and the manifest holds it. Studies without an `Epidemic` give identical estimates and configuration checksums. Dependencies are unchanged.

## Tests

`tests/test_epidemic.py` forces each way of drawing through the constants that choose between them: every pair listed, attempts only, classes with thinning, and very small blocks and batches.

| What                                       | Checked against                                                                                                |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| Whole outbreaks, 4 settings in 6 ways      | A loop over every contact, 800 outbreaks each: sizes by day, generation and serial intervals, who infects whom |
| First day by pair, course and day          | `first_infection`, which is itself checked against every history                                               |
| Who is named if two infect someone at once | The chances by hand, when one of them meets the person far more often                                          |
| Infections that are certain                | Distance around a ring, one person a day, up to the last day                                                   |
| Hazards rise with the chance of a contact  | A grid of chances, for three values of persistence                                                             |
| 6,000 people who all differ                | A limit on memory                                                                                              |
| The same generator                         | Identical outbreaks, also from a copy                                                                          |

The settings include pairs who always meet, pairs who never do, a risk of 1, persistence, activity, isolation before and after symptoms, groups, and one or several first cases.

## Measurements

One outbreak with 10 first cases on two ARM cores, using one. "40 kinds" are 8 groups with 5 levels of activity, and "all different" is a continuous activity. Contacts are about 10 a day, on 200 days. Preparation is included, and times after the first draw are in brackets where they differ much.

| People                                |      Before |                   Now | Memory before | Memory now |
| ------------------------------------- | ----------: | --------------------: | ------------: | ---------: |
| 2,000, alike                          |     0.034 s |               0.011 s |       101 MiB |    101 MiB |
| 2,000, 40 kinds                       |      0.76 s |               0.009 s |       101 MiB |    103 MiB |
| 100,000, alike                        |       1.6 s |                0.05 s |       140 MiB |    140 MiB |
| 100,000, 40 kinds                     |       130 s |                0.07 s |       142 MiB |    142 MiB |
| 100,000, all different                |     not run |                 0.4 s |             - |    173 MiB |
| 1 million, alike                      |        17 s |                 0.4 s |       492 MiB |    491 MiB |
| 1 million, 40 kinds                   | over 230 s¹ |                 0.6 s |             - |    514 MiB |
| 1 million, all different              |     not run |                 2.6 s |             - |    514 MiB |
| 8 million, alike²                     |       134 s |                 3.5 s |     3,229 MiB |    812 MiB |
| 8 million, 40 kinds²                  |     not run |         7.3 s (5.9 s) |             - |    969 MiB |
| 8 million, all different²             |     not run |                  27 s |             - |  1,169 MiB |
| 400 in the study, 4 lasting friends   |     0.015 s |               0.005 s |       106 MiB |    107 MiB |
| 400 in the study, 10 lasting friends  |      0.11 s |                0.01 s |       106 MiB |    107 MiB |
| 2,000, a chance for each pair         |       1.9 s |         0.3 s (0.1 s) |       197 MiB |    255 MiB |
| 50, a chance for each pair            |     0.022 s | **0.033 s** (0.005 s) |       100 MiB |    132 MiB |
| 2,000, everyone meets everyone daily  |      0.18 s |                0.16 s |       102 MiB |    148 MiB |
| 20,000, everyone meets everyone daily |        12 s |              **15 s** |       104 MiB |    191 MiB |

¹ Stopped, before this work. ² Attendance was a full table before, and is a repeated value now.

The bold rows are slower than before. The table of hazards costs about 20 ms and 30 MB once if people have many different chances. When everyone is exposed to everyone, and a pair infects with a chance of about a third, there are almost as many attempts as pairs.

The spread study took 6 minutes and not about 30. Of 214 comparisons with its last run, made with the old code, 12 differ by more than 2 simulation errors and none by more than 3. About 11 over 2 are expected. Infections per case, doubling times and what unlimited records show are identical.

## What changed while building

- **Attempts were first kept in lists by day.** When everyone meets everyone, these lists could grow with the number of pairs. People now keep only their earliest day, its time and the infector, and cases are compared in batches.
- **People with many different activities share classes.** The plan was to compute chances for each case in blocks, as before. Thinning needs less code than that and is much faster.
- **One comparison with the loop over every contact missed its limit of 4 simulation errors.** It was 1 of 408. In 400,000 more outbreaks over the first days, and 200,000 rounds of all pairs against exact chances, there was no bias. The limit is now 4.5, because 4 would fail for about 1% of seeds.
- **The test of growth among 200,000 people would have failed for about one seed in ten**, with the old code too. It now uses 60 outbreaks and not 12.
- **33 deliberate mistakes were made one at a time.** 28 were caught at first. Five were not: naming an infector for people infected after the last day, repeating pairs between blocks, counting days or groups in too few bits, and not splitting batches. Tests were added for four of these. The code for the fifth, groups, is gone, because `Network` now sorts people itself. Each of the others now fails a test.

## Risks

| Risk                                             | Resolution                                                                                                                 |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| A later network has limits on contacts           | Pairs are then not independent, and neither the old way nor this one is right. `AGENTS.md` says so.                        |
| Everyone meets everyone, and infection is likely | Most pairs must be looked at, as before. Batches limit memory. It can be slower than before, see the measurements.         |
| More than 400 groups, each with uneven activity  | There is one class for each group, so many attempts are dropped. Exact, but slower.                                        |
| Attendance crosses to another process            | Pickling writes repeated values out in full: 1.5 GiB for 8 million people on 200 days. Draw such outbreaks in one process. |
| `early` with more than 2,000 kinds of people     | Still refused. Only the draw has no limit.                                                                                 |

# Sparse generation of daily social contacts

**Status:** 📋 Not started (2026-12-31). Revised after a review that replaced the sampling method. Milestone 1 is worth building now. The others wait for a study that needs them, see "When to build".

_Original status: 📋 Not started (2026-12-31). Follows [PR #3](https://github.com/edwardpyang/behavior-modeling/pull/3), reviewed at [26b6498](https://github.com/edwardpyang/behavior-modeling/tree/26b649871eac5b6cf92eb9a41e7ee79d3f654982)._

## Goal

Draw the contacts of a `Network` in time that grows with the number of contacts and not with the number of pairs, from exactly the same distribution. A later Rust or CuPy version should be able to replace the drawing without changing `NetworkCell`, recording or scoring.

## Scope

**In:** faster expected counts for every `Network`, an opt-in `SparseNetwork` written with NumPy, and a measurement that decides whether it is released.

**Out:** automatic selection between the two, a registry of backends, native or GPU code, graph-tool as a dependency, and any change to recording. `Network` stays the default, and its draws do not change.

`Epidemic` will not get faster from this. It never calls `Network.draw`, because it draws only pairs with an infected person. It uses `Network.chance`, whose results must stay the same.

### When to build

No study needs this yet. The studies of made-up networks are small, and the largest network in the [speed study](../../research/contact_networks/README.md) has 2,000 people. Build milestones 2 to 4 when a study needs about 10,000 people, or many repetitions of a few thousand. Milestone 1 speeds up the code there is, and stands alone.

### What a prototype measured

A scratch prototype of the design below ran on two ARM cores with NumPy 2.6.0 and Python 3.12.3. People are made up, in eight groups on 28 days, with persistence 0.64. Two people meet four times as often within a group. Times are for one draw, the median of three, or a single one with 100,000 people. Memory is the peak of the process.

|  People | Contacts per person and day | Attendance and activity | `Network` | Prototype |              Memory |
| ------: | --------------------------: | ----------------------- | --------: | --------: | ------------------: |
|     400 |                          11 | Full, equal             |    0.03 s |    0.02 s |             108 MiB |
|   2,000 |                          11 | Full, equal             |    1.16 s |    0.11 s |             134 MiB |
|   2,000 |                          11 | 70%, Gamma              |    2.02 s |    0.11 s |             119 MiB |
|   2,000 |                          55 | Full, equal             |    1.21 s |    0.60 s |             262 MiB |
|  10,000 |                          10 | Full, equal             |   not run |     0.6 s |             258 MiB |
|  10,000 |                          10 | 70%, Gamma              |   not run |     0.6 s |             182 MiB |
| 100,000 |                          10 | Full, equal             |   not run |      11 s | 1,271 MiB, too much |
| 100,000 |                          10 | 70%, Gamma              |   not run |      11 s |             713 MiB |

Contacts per person are for two people who are both there and have equal activity. Gamma activity has shape 0.5 and scale 2.

An `Experiment` with 2,000 people, 11 contacts, 10 repetitions, two workers and `SameGroupShare` took 0.7 s and not 7.1 s with equal activity, and 0.9 s and not 11.4 s with uneven activity and 70% attendance. This includes the new expected counts. The prototype is not reviewed code, and these figures are no promise.

## Architecture

```text
src/socialsim/network.py                       MOD  expected counts by class (milestone 1)
src/socialsim/sparse_network.py                NEW  SparseNetwork and its sampler
src/socialsim/__init__.py                      MOD  export, if released
tests/test_network.py                          MOD  expected counts against listed pairs
tests/test_sparse_network.py                   NEW  distribution, replay and limits
tests/test_network_observation.py              MOD  add sparse cases
research/contact_networks/speed.py             MOD  time SparseNetwork beside the other models
research/contact_networks/README.md            MOD  measurements
docs/design.md, README.md, AGENTS.md           MOD  when to use it, replay and limits
```

`Network.chance` gives the chance of a contact between two people and is public already. Do not write a second formula.

## Public interfaces

```python
SparseNetwork(Network)  # the same constructor
SparseNetwork.draw(self, generator: Generator, block: int = BLOCK_PAIRS) -> DailyEdges
```

- `NetworkCell` takes it as it is, because it calls only `draw` and `expected`. There is no new engine, runner or cell.
- `expected` is inherited.
- No existing signature changes.
- The manifest of a sparse cell names the sampler and its version, in a frozen field that is not an argument. Manifests of `Network` stay as they are.
- `block` limits how many pairs are listed at once where pairs must be listed. It never changes a result.
- Refuse sizes for which days × people² does not fit in a signed 64-bit integer.

### The boundary for Rust or CuPy

One private function draws a whole history, so that nothing crosses the boundary for each day or group.

```python
_draw(group, present, probability, persistence, activity, key, block) -> tuple[Array, Array, Array]
```

It takes `group` [N], `present` [D, N], `probability` [G, G], `activity` [N] or None, and a key of 128 bits. It returns day, left and right, each [E], sorted and without repeats. `DailyEdges` checks them once. Another backend must follow the same distribution and pass the same tests. It need not give the same draws. Consider Rust if sorting or merging dominates a profile, and CuPy if large independent draws do. Count conversion, transfer and packaging. Either needs a plan of its own.

## Design

### 1. Expected counts

People of the same group and activity form a class. For day d, let S be the sum of presence × visibility over a class, and Q the sum of its squares. The expected contacts between classes k and l are p × S_k × S_l, and p × (S_k² − Q_k) / 2 within class k. Add them up by group, and split them between the two orientations as now.

Always do this, for any number of classes. With K classes it takes D × K² steps. If everyone differs, K is N and the work is that of listing pairs, but as matrix products over all days at once. Work through the classes in blocks, so that no K × K table is held.

The first version of this plan listed pairs whenever K² was above N + G². That chose the slow path too early:

|  People | Activity         |        K² | Listing pairs | Classes |
| ------: | ---------------- | --------: | ------------: | ------: |
|   2,000 | Equal            |        64 |        0.32 s | 0.001 s |
|   2,000 | 10 levels        |     6,400 |        0.34 s | 0.003 s |
|  10,000 | 20 levels        |    25,600 |         8.6 s |  0.01 s |
|  10,000 | Everyone differs | 100 × 10⁶ |         8.8 s |   2.7 s |
| 100,000 | Equal            |        64 |       not run |  0.07 s |

The results agreed to 13 digits. They will not be identical in the last digits, so milestone 1 must show which saved results change, and by how much. If everyone differs, 100,000 people remain too many.

### 2. New contacts on a day

Let o = q / (1 − q) be the odds of a contact between two groups, and a the activity. Two people then meet with chance p = x / (1 + x), where x = o × a_i × a_j. If proposals for a pair arrive as a Poisson number with mean log(1 + x), the chance of at least one is 1 − 1 / (1 + x) = p. And log(1 + x) is at most x, which is a product of the two activities. So, for each pair of groups:

1. Draw the number of proposals, Poisson with mean o × A_1 × A_2, where A is the total activity of a group. Use half of it within a group.
1. Choose both people independently, each in proportion to activity. Drop proposals of a person with themselves.
1. Keep each proposal with chance log(1 + x) / x.
1. Merge repeats of the same pair.

This is exact, and pairs are independent of each other. It needs no classes of similar activity, no upper bounds and no selection without replacement. All pairs of groups are drawn together, without a loop over them.

**High chances.** The number of proposals grows with x, and is infinite if q is 1. Where a pair of groups would have more expected proposals than it has pairs, go through its pairs in blocks and draw each with its chance p. So the expected number of proposals or listed pairs is never above the number of pairs. A network that is dense everywhere gains nothing, and `Network` is then the better choice.

**Memory.** Draw one day at a time, so that proposals for only one day are held.

### 3. Pairs with a memory

Let p be the chance of a fresh contact and h the persistence. The chances for a pair are those of `Network.draw`:

| Before today                                 | Chance of a contact today |
| -------------------------------------------- | ------------------------: |
| Either person is absent today                |                         0 |
| First day, or either was absent yesterday    |                         p |
| Both there on both days, no contact before   |                  (1 − h)p |
| Both there on both days, a contact yesterday |              h + (1 − h)p |

Draw new contacts among **everyone**, whether present or not. Give each one a mark, which is true with chance 1 − h, and a length: geometric, ending each day with chance (1 − h)(1 − p), and including the first day. Then go through the days in order:

1. If either person is absent, end the run and ignore the new contact.
1. If the pair is new or was absent yesterday, accept the new contact.
1. If both were there yesterday without a contact, accept it only if its mark is true. This keeps pairs apart who did not meet, also when h is 1.
1. If the pair met yesterday, ignore the new contact and follow the run. On the first day after a run the pair does not meet, even if a new contact was drawn. A second chance on that day would make contacts repeat too often.

Because the draws come before anyone looks at attendance, changing one person's schedule changes only pairs with that person.

### 4. Random numbers

Take exactly 16 bytes from the generator, always, even if no contact is possible. Use them as the seed of `rng.stream`, with the day as the repetition and separate names for contacts and for runs. `NetworkCell` uses the same generator afterwards for visibility and retention, so the number of bytes taken must not depend on the network.

**Shared random numbers help less than with `Network`.** With `common_random_numbers`, cells that differ only in recording still share every contact. Cells that differ in chances, persistence or activity share less. With a 10% higher chance of a contact among 200 people, totals of the prototype correlate at 0.73 and not 0.95, so comparing such cells takes more repetitions. Say so in the docstring and in the design notes.

## Implementation order

Each milestone ends with `make check` and an update of the status above.

|     | Milestone            | Done when                                                                                                                                                                      |
| --- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Expected counts      | They match listed pairs for equal, repeated and distinct activity, absences and visibility. Draws do not change. Every saved result that changes is listed with its difference |
| 2   | Drawing one day      | Chances and independence are right for equal and uneven activity, for q of 0, near 1 and 1, and for groups with nobody or one person                                           |
| 3   | Days, runs and cells | Every history has the right chance. Replay and worker checks pass. Recording never changes who meets                                                                           |
| 4   | Measure and decide   | The criteria below are met, or the reason for stopping is written down                                                                                                         |

### Whether to release it

Time whole experiments in both of these cases, alternating with `Network`, with one warm-up and seven pairs of runs. Each has 2,000 people, 11 contacts a day, persistence 0.64, 10 repetitions, two workers and 80% of contacts recorded.

- Equal activity and full attendance.
- **Gamma activity and 70% attendance.** Uneven activity is the hard part of the method, so the first case alone would prove little.

Release it if the median ratio is at least 2 in **both**, no process uses more than 1 GiB, and every check passes. Compare against `Network` with the expected counts of milestone 1, so that their gain is not counted again. If it fails, remove the code and keep the results here. Do not leave an unused sampler in the package.

Also time 400 people, 10,000 people, and 55 contacts a day, where less is gained. With 100,000 people time only the draw and report its memory. A whole experiment does not fit in 1 GiB: with 10 contacts a day, the contacts before and after recording alone take 576 MiB, and an earlier prototype reached 2 GiB. CI runs small cases and checks no times.

## Testing strategy

| What                         | Checked against                                                                                                        | Why it is independent            |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| Expected counts              | A plain loop over every pair and day, in the tests only                                                                | Uses no classes                  |
| Every history                | The chance of each possible history of a pair, from the table of transitions, for h of 0, 0.64 and 1 and with absences | Uses neither proposals nor runs  |
| Pairs that share a person    | Zero correlation if activity is fixed                                                                                  | Known property of the model      |
| Listing instead of proposing | The same networks with the choice forced each way                                                                      | Two methods for one distribution |
| Recorded contacts            | `recorded()`, for every setting that `Network` is tested with                                                          | Draws against expectations       |
| Schedules                    | Changing one person's days changes only pairs with that person                                                         | Exact                            |
| Recording                    | The same contacts when only recording changes, and exactly 16 bytes taken                                              | Exact                            |
| `block`, workers, cell order | The same draws for blocks of 1, 7 and the default, and one or two workers                                              | Exact                            |
| `Network`                    | Its fixed draws and its manifests                                                                                      | They must not change             |

Fix seeds and sizes in advance. Allow five simulation standard errors for each comparison, use an exact binomial test for rare events, and investigate a failure before changing a limit.

The prototype passed the check of histories. The largest of 950 gaps was 2.7 standard errors, with chances up to 1 and one person 100 times as active as another. It also passed the checks of schedules, blocks and pairs that share a person.

Then make deliberate mistakes: leave out the chance to keep a proposal, do not halve within a group, do not merge repeats, allow a contact on the day after a run, ignore the mark, and take the length from the wrong chance. Each must fail a test.

## Risks and Gaps

| Risk                                                                    | Resolution                                                                                                                      |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| A few very active people cause many proposals that are thrown away      | Listing the pairs of those groups limits it. Report the share of proposals kept: it was above 90% in the prototype's Gamma case |
| Activity so large that a product overflows, or so small that x is 0     | An infinite mean leads to listing. Treat x of 0 as no contact. Test both                                                        |
| A person with a tiny weight disappears in a running total               | The error is about 1e-16 of the group's activity. State it                                                                      |
| Expected counts change in the last digits                               | Compare every saved study in milestone 1. Compute them once in the main process, as now, so that workers cannot differ          |
| Everyone has a different activity, and people are many                  | Expected counts are still quadratic: about 3 s for 10,000 people. Report it, and never replace them with an approximation       |
| Someone compares cells with different chances and trusts shared numbers | Say in the docstring that this needs `Network` or more repetitions                                                              |
| It is built and nobody needs it                                         | See "When to build"                                                                                                             |

## Assumptions

- Groups, activity and chances stay fixed during a draw, attendance is known, and pairs do not affect each other, as in [`Network`](../../src/socialsim/network.py).
- The contacts themselves grow with people and days. No method for drawing them removes that.

## Review

**First design.** It sorted people into groups of similar activity, bounded the chances in each, and selected pairs by rank without replacement. An earlier scratch run with graph-tool 4.8 had taken 0.19 s for 2,000 people and 9.3 s for 100,000 with Gamma activity and 70% attendance, on another machine. It left open how fast NumPy could be with uneven activity.

**Review of 2026-12-31.** The rules for pairs with a memory, drawing among everyone and the fixed number of bytes held up, and are kept. Four things changed.

- **Proposals in proportion to activity replace the groups, bounds and ranks.** With Gamma activity and 2,000 people the first design needed 9,591 pairs of groups a day. The new one is exact too, and a prototype answers the open question.
- **The cutoff for expected counts is gone**, because it chose the slow path in cases where the fast one takes a hundredth of a second.
- **The release test includes uneven activity and absences.** Before, only the easy case counted.
- **The run with 100,000 people covers drawing only.** A whole experiment cannot meet the memory limit.

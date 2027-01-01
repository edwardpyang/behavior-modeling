# Sparse generation of daily social contacts

**Status:** ✅ Completed (2027-01-01). `SparseNetwork` passed the release test below and is exported.

_Earlier status: ⏳ Partially implemented (2026-12-31). Milestone 1, expected counts, was built. Milestones 2 to 4 waited for a study that needs them, see "When to build"._

_Earlier status: 📋 Not started (2026-12-31). Revised after a review that replaced the sampling method. Milestone 1 is worth building now. The others wait for a study that needs them, see "When to build"._

_Original status: 📋 Not started (2026-12-31). Follows [PR #3](https://github.com/edwardpyang/behavior-modeling/pull/3), reviewed at [26b6498](https://github.com/edwardpyang/behavior-modeling/tree/26b649871eac5b6cf92eb9a41e7ee79d3f654982)._

## Goal

Draw the contacts of a `Network` in time that grows with the number of contacts and not with the number of pairs, from exactly the same distribution. A later Rust or CuPy version should be able to replace the drawing without changing `NetworkCell`, recording or scoring.

## Scope

**In:** faster expected counts for every `Network`, an opt-in `SparseNetwork` written with NumPy, and a measurement that decides whether it is released.

**Out:** automatic selection between the two, a registry of backends, native or GPU code, graph-tool as a dependency, and any change to recording. `Network` stays the default, and its draws do not change.

`Epidemic` will not get faster from this. It never calls `Network.draw`, because it draws only pairs with an infected person. It uses `Network.chance`, whose results must stay the same.

### When to build

No study needs this yet. The studies of made-up networks are small, and the largest network in the [speed study](../../research/contact_networks/README.md) has 2,000 people. Build milestones 2 to 4 when a study needs about 10,000 people, or many repetitions of a few thousand. Milestone 1 sped up the code there is, and stands alone.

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
src/socialsim/network.py                       MOD  expected counts by class (milestone 1, done)
src/socialsim/sparse_network.py                NEW  SparseNetwork and its sampler
src/socialsim/__init__.py                      MOD  export, if released
tests/test_network.py                          MOD  expected counts against listed pairs (done)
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

The first version of this plan listed pairs whenever K² was above N + G². That chose the slow path too early. Times of the prototype:

|  People | Activity         |        K² | Listing pairs | Classes |
| ------: | ---------------- | --------: | ------------: | ------: |
|   2,000 | Equal            |        64 |        0.32 s | 0.001 s |
|   2,000 | 10 levels        |     6,400 |        0.34 s | 0.003 s |
|  10,000 | 20 levels        |    25,600 |         8.6 s |  0.01 s |
|  10,000 | Everyone differs | 100 × 10⁶ |         8.8 s |   2.7 s |
| 100,000 | Equal            |        64 |       not run |  0.07 s |

The results agreed to 13 digits. If everyone differs, 100,000 people remain too many.

#### ✅ Milestone 1, built on 2026-12-31

`Network.expected` works as above, for every network. Three details differ from the formula or the prototype:

- **Nothing is subtracted.** S² − Q keeps only 7 digits for two people with visibilities of 1 and 10⁻⁹, and none for 1 and 10⁻¹⁷. Products within a class are added up with a running total instead. Results cannot be negative, and are exactly 0 where nobody can meet.
- **No matrix products.** Their last digits can depend on the number of threads. `np.einsum` is about three times as slow for that step and does not use threads.
- **Each pair of classes is computed once**, in blocks of 2¹⁸ pairs. `Network.chance` also takes logs by pair of groups if there are fewer of those than pairs of people. Its results are the same to the last bit.

Measured as the prototype was, with 28 days. Each time is a median, or a single run for listed pairs with 10,000 people. Memory is the peak of the process, of which about 100 MiB is Python and its packages.

|  People | Activity         | Listing pairs |  Classes | Memory before |   After |
| ------: | ---------------- | ------------: | -------: | ------------: | ------: |
|      12 | Everyone differs |       0.09 ms |  0.14 ms |       100 MiB | 101 MiB |
|      80 | Everyone differs |       0.34 ms |  0.24 ms |       101 MiB | 101 MiB |
|     400 | Equal            |         12 ms |   0.2 ms |       105 MiB | 101 MiB |
|     400 | Everyone differs |         13 ms |     3 ms |       104 MiB | 104 MiB |
|   2,000 | Equal            |        0.31 s | 0.0005 s |       121 MiB | 102 MiB |
|   2,000 | 10 levels        |        0.34 s |  0.001 s |       119 MiB | 101 MiB |
|   2,000 | Everyone differs |        0.34 s |   0.04 s |       119 MiB | 110 MiB |
|  10,000 | Equal            |         7.9 s |  0.002 s |       119 MiB | 106 MiB |
|  10,000 | 20 levels        |         8.9 s |  0.004 s |       120 MiB | 105 MiB |
|  10,000 | Everyone differs |         8.9 s |    0.9 s |       120 MiB | 118 MiB |
| 100,000 | Equal            |       not run |   0.02 s |       not run | 155 MiB |

The rows with 12 and 80 people are for 28 and 14 days, and the 12 people are seen with chances between 0 and 1. **Very small cases got slower, by less than 0.1 ms a call:** a dozen people, or 80 who all differ on a single day, which take 0.17 ms and not 0.12 ms. `match_totals` in the contact study does this 62 times for each set of new people, so that one condition takes 11.7 ms a repetition and not 10.1. `comparisons.py` as a whole took about 4% more processor time.

**What changed in saved results.** Everything was run before and after with the same seeds.

- The six studies of death certificates, crash records, referrals, repeat people, COVID contacts and superspreading: nothing, in 25 repetitions of every cell.
- The contact study: every printed table is identical at full size. In 400 repetitions every estimate is identical to the last bit, and so are all networks that were drawn. Expected counts moved by at most 2 × 10⁻¹⁴ of their value, and true shares by 5 × 10⁻¹⁵.
- Comparisons in `match_totals` can flip only in the last steps of its search. Matched chances moved by at most 4 × 10⁻¹⁵, and no contact drawn from them changed. In the forecasts only the score of the true chances moved, by at most 5 × 10⁻¹⁵.
- **Checksums in manifests change for cells whose settings are computed from expected counts:** networks with matched totals, and the independent and habitual events that are given a network's expected contacts. Manifests of all other networks are the same.

Expected counts are the same for 1, 2 and 4 threads and for one or two workers on the machine above. Between machines or versions of NumPy the last digits can differ, as they could before.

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

|      | Milestone            | Done when                                                                                                                                                                      |
| ---- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1 ✅ | Expected counts      | They match listed pairs for equal, repeated and distinct activity, absences and visibility. Draws do not change. Every saved result that changes is listed with its difference |
| 2 ✅ | Drawing one day      | Chances and independence are right for equal and uneven activity, for q of 0, near 1 and 1, and for groups with nobody or one person                                           |
| 3 ✅ | Days, runs and cells | Every history has the right chance. Replay and worker checks pass. Recording never changes who meets                                                                           |
| 4 ✅ | Measure and decide   | The criteria below are met, or the reason for stopping is written down                                                                                                         |

### Whether to release it

Time whole experiments in both of these cases, alternating with `Network`, with one warm-up and seven pairs of runs. Each has 2,000 people, 11 contacts a day, persistence 0.64, 10 repetitions, two workers and 80% of contacts recorded.

- Equal activity and full attendance.
- **Gamma activity and 70% attendance.** Uneven activity is the hard part of the method, so the first case alone would prove little.

Release it if the median ratio is at least 2 in **both**, no process uses more than 1 GiB, and every check passes. Compare against `Network` with the expected counts of milestone 1, so that their gain is not counted again. If it fails, remove the code and keep the results here. Do not leave an unused sampler in the package.

Also time 400 people, 10,000 people, and 55 contacts a day, where less is gained. With 100,000 people time only the draw and report its memory. A whole experiment does not fit in 1 GiB: with 10 contacts a day, the contacts before and after recording alone take 576 MiB, and an earlier prototype reached 2 GiB. CI runs small cases and checks no times.

#### ✅ Milestones 2 to 4, built on 2027-01-01

They were built before a study needed them, because the owner asked for it. Measured as described above, on the same machine:

| Whole experiment, 2,000 people | `Network` | `SparseNetwork` | Median ratio | Memory of a worker |
| ------------------------------ | --------: | --------------: | -----------: | -----------------: |
| Equal activity, full           |     6.4 s |           0.7 s |          9.3 |    at most 113 MiB |
| Gamma activity, 70% attendance |     9.1 s |           0.7 s |         12.8 |    at most 113 MiB |

| One draw, 28 days | Contacts a day | `Network` | `SparseNetwork` |
| ----------------: | -------------: | --------: | --------------: |
|               400 |             11 |    0.03 s |          0.02 s |
|             2,000 |             11 |     1.2 s |           0.1 s |
|             2,000 |             55 |     1.2 s |           0.6 s |
|            10,000 |             10 |     30 s¹ |           0.6 s |
|           100,000 |             10 |   not run |          10.7 s |

¹ One group and persistence 0.3, a single run. The other rows have eight groups and equal activity. With Gamma activity and 70% attendance `SparseNetwork` takes about the same.

The draw for 100,000 people used 1.2 GiB at its peak.

Three things differ from the design:

- **Each group's activity is added up on its own.** In one running total, as in the prototype, a group with an activity of 10²⁰ would have hidden a group with an activity of 1, which would then never meet.
- **`_draw` takes the network and a key**, and not seven arrays, so that `Network.chance` stays the only formula.
- **Histories are checked with 300 people of five kinds**, whose pairs are independent, and not with 12,000 draws of five people. That gives 43,200 or more pairs of most kinds in 12 draws.

21 deliberate mistakes were made in this change, 16 of them in the sampler. The tests caught 18. Two of the others change no result. One lost the last pair of a listed block, and the test of block sizes now catches it.

#### Version 0.6.0, measured again on 2027-01-01

Two things changed after [a second review](second-review-fixes-plan.md):

- **Each pair is proposed or listed by its own odds**, and not together with all pairs of its two groups, as "High chances" above says. One very active person had caused 48 million proposals a day for 15,000 contacts. Draws changed, and not their distribution.
- **A script repeats the comparison.** The times above came from one that is not in the repository. These come from `uv run python research/contact_networks/speed.py --sparse 7 --repetitions 7`, which takes about five minutes, on another machine: four Intel Xeon cores at 2.3 GHz, Python 3.12.3 and NumPy 2.6.0.

| Whole experiment, 2,000 people | `Network` | `SparseNetwork` | Median ratio | Lowest and highest of 7 |
| ------------------------------ | --------: | --------------: | -----------: | ----------------------: |
| Equal activity, full           |     5.6 s |          0.66 s |          8.5 |              7.8 to 9.2 |
| Gamma activity, 70% attendance |     8.0 s |          0.66 s |         12.1 |            10.9 to 16.2 |

No worker used more than 122 MiB. Drawing alone, with eight groups and persistence 0.64:

|   People | Activity            | Contacts a day | `Network` | `SparseNetwork` | Memory of `SparseNetwork` |
| -------: | ------------------- | -------------: | --------: | --------------: | ------------------------: |
|      400 | Equal               |             11 |    0.03 s |          0.03 s |                   125 MiB |
|    2,000 | Equal               |             11 |     1.1 s |          0.11 s |                   138 MiB |
|    2,000 | Gamma               |            5.5 |     1.5 s |          0.10 s |                   127 MiB |
|    2,000 | One person has half |              4 |     1.7 s |          0.05 s |                   125 MiB |
|    2,000 | Equal               |             55 |     1.1 s |          0.46 s |                   229 MiB |
|   10,000 | Equal               |             10 |     25 s¹ |           0.6 s |                   219 MiB |
|   10,000 | Gamma               |              5 |   not run |           0.5 s |                   169 MiB |
| 100,000¹ | Equal               |             10 |   not run |           7.1 s |                 1,175 MiB |
| 100,000¹ | Gamma               |              5 |   not run |           8.0 s |                   686 MiB |

¹ A single draw. The others are medians of 7. Gamma activity comes with 70% attendance. It and a dominant person leave fewer contacts than equal activity at the same chances between groups.

With 400 people nothing is gained. 100,000 people who are alike still take more than 1 GiB, because of the contacts themselves.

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
| Expected counts change in the last digits                               | Every saved study was compared in milestone 1. `match_totals` also computes them in workers, so they must not depend on threads |
| Everyone has a different activity, and people are many                  | Expected counts are still quadratic: about 1 s for 10,000 people. Report it, and never replace them with an approximation       |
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

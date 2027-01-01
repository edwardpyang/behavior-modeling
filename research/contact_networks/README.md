# What does knowing both people in a contact add?

Records of contacts can say which groups met, which person met someone, or which two people met. This study asks what each level adds, in worlds whose truth is known.

**All numbers are made up.** They show what could happen, and not what did in any real place. The question is always the share of contacts within a group.

## Reproduce

```bash
make study-contact-networks                        # about two minutes on two cores
uv run python research/contact_networks/speed.py   # about five minutes
```

## Contacts that repeat make the usual interval too narrow

There are 80 people in four groups on 14 days. Two people meet on a day with a chance of 12% within a group and 3% between groups, so 55.9% of contacts are within a group. Every model below has exactly these expected contacts. The table shows how often a 95% interval that takes contacts as independent misses the true share. It should be 5%.

| Model                                         | All 14 days | One day |
| --------------------------------------------- | ----------: | ------: |
| Independent events between groups             |        4.8% |    4.9% |
| Repeat actors, no habit                       |        5.1% |    5.3% |
| Repeat actors, uneven activity, no habit      |        5.1% |    4.9% |
| Repeat actors, habit 0.8                      |       65.3% |   20.1% |
| Repeat actors, uneven activity, habit 0.8     |       79.1% |   35.9% |
| Network, no persistence                       |        4.2% |    4.5% |
| Network, uneven activity, no persistence      |        2.1% |    2.4% |
| Network, persistence 0.64                     |       30.0% |    3.3% |
| Network, uneven activity and persistence 0.64 |       23.3% |    2.7% |

These are from 4,000 simulated datasets each, with a simulation error of at most ±1.5 points (95%). None failed to give an estimate. Repeat targets gave nearly the same rates as repeat actors.

- **Pairs that keep meeting raise the rate from 4.2% to 30.0%.** Nothing else differs between those two networks, so persistence is the cause. On a single day it does no harm, because a pair is then counted once.
- **Habits do harm even on one day**, because one person has several events in it that resemble each other.
- **The estimates are not biased.** No average error was larger than simulation error. Only the intervals are wrong.
- **Losing a random 20% of contacts changes little.** The rates with persistence fall by 2 to 3 points.
- **A network without persistence stays a little below 5%.** A pair can meet only once a day, so its contacts vary less than independent events do.

Do not read the gap between the habit and network rows as the value of knowing both people. The models also differ in how many events a pair can have, and in how strong their dependence is.

## Uneven activity did harm here only with new people

| Setting                                                        | Interval misses the truth |
| -------------------------------------------------------------- | ------------------------: |
| Even activity                                                  |                      4.0% |
| Uneven activity, the same people every time                    |                      2.7% |
| Uneven activity, new people, totals matched again for each set |                      2.2% |
| **Uneven activity, new people, chances fixed in advance**      |                 **38.3%** |
| Even activity, persistence 0.64                                |                     31.0% |
| Uneven activity, the same people every time, persistence 0.64  |                     25.6% |

The simulation error is again at most ±1.5 points. The networks with the same people are also in the first table, drawn again here. The last row shows chance at work: 23.3% there and 25.6% here. A longer run of 20,000 datasets gave 25.0% (±0.6).

If the same people appear in every repetition, their chances of meeting are fixed. With independent pairs and a fixed expected total, unequal chances make the number of contacts vary *less*. That is proven for counts and not for shares, so take the rates above as findings for these settings. They are about these 80 people only. A study that wants to speak about people in general has to allow for having drawn others. Then a few very active people move the share, and the interval misses the truth in 38.3% of datasets. Matching the totals again for each set of people hides this.

The share is also slightly too high with new people: +0.015 on the logit scale (±0.003), which is significant and small.

## Loss biases the share when it is unequal

| What is lost                           | Recorded share | Interval misses the truth, all days |
| -------------------------------------- | -------------: | ----------------------------------: |
| Nothing                                |          55.9% |                                4.1% |
| Each contact, kept with chance 0.64    |          55.9% |                                4.2% |
| Each person, seen on 80% of days       |          55.9% |                                4.1% |
| Three whole days                       |          55.9% |                                4.8% |
| People of group A, seen on 40% of days |          58.8% |                               69.6% |
| Half of contacts within groups         |          38.8% |                              100.0% |

The true share is 55.9% in every row. In the last two, more data would not help: the bias is in the records, and what is left after removing it is no larger than simulation error.

Missing a person for a whole day loses all of their contacts at once. Here that made no measurable difference to the interval compared with losing the same number of contacts one by one.

**Small networks often give no answer.** With 12 people, 1,478 of 4,000 datasets had no estimate for a single day even when everything was recorded, because all contacts or none were within a group. When each person was seen on 40% of days it was 3,734. The rest are an unusual selection, so do not read their averages as if nothing had failed.

## What only a network can say

| Network                           | Daily contacts per person | Spread between people | Pairs that meet again the next day |
| --------------------------------- | ------------------------: | --------------------: | ---------------------------------: |
| Even activity                     |                      4.08 |                  0.02 |                               8.1% |
| Even activity, persistence 0.64   |                      4.08 |                  0.05 |                              66.8% |
| Uneven activity                   |                      4.08 |                  4.05 |                              27.5% |
| Uneven activity, persistence 0.64 |                      4.09 |                  4.06 |                              73.8% |

All four have the same expected contacts between groups. **Pairs met again more than three times as often when activity was uneven, although no pair had any memory.** Two active people meet often on any day. A high share of returning pairs is therefore not evidence of stable relationships.

## Different worlds, same records

**Fewer contacts or fewer records.** In one network, two people of group A meet with a chance of 0.2 and every contact is recorded. In another the chance is 0.4 and half are recorded. The records have the same distribution, so no amount of them can tell the two apart. The true same-group shares are 25% and 40%.

**Why the same pairs meet again.** Each row gives another reason. In all of them half of the pairs meet on any day.

| Reason                                       | Meet after a contact | Meet after two in a row | One person meets both of two members of a group |
| -------------------------------------------- | -------------------: | ----------------------: | ----------------------------------------------: |
| Pairs repeat what they did, persistence 0.64 |                82.0% |                   82.0% |                                           25.0% |
| Pairs differ, with chances of 0.1 or 0.9     |                82.0% |                   89.0% |                                           25.0% |
| People prefer one of two groups              |                82.0% |                   89.0% |                                           41.0% |
| People prefer a group, and pairs repeat      |                93.5% |                   94.3% |                                           41.0% |

These are calculated exactly, and 2,000 simulated datasets agree with them to within ±0.1 point.

- **Two days cannot separate the first three.** They agree on the whole two-day history.
- **Three days separate persistence from lasting differences between pairs.**
- **Knowing whom each person met on one day** separates a taste for a group from differences between pairs.

This separates these examples. It does not identify the reason in real records, where other reasons and unequal recording can produce the same figures.

`AgentEngine` can produce the taste for a group, but not name the second person. With a habit of 0.8, a person's first two events are with the same group in 81.9% of cases (±0.3, exactly 82%), and in 50.2% with no habit (exactly 50%).

## Would knowing the pair predict tomorrow better?

A forecast that knows who met whom can look good for another reason: some people meet everybody. So a fair test compares it with forecasts that know only groups or single people. This checks the test itself, in five made-up worlds where the answer is known. Each has 120 people, 21 days to learn from and 7 to predict. The figures are mean squared errors times 1,000 (Brier scores) over 60 studies, where lower is better.

| World                                      | Group rates | Individual histories | Fitted activity | Persistence | Pair history | Pairs credited   |
| ------------------------------------------ | ----------: | -------------------: | --------------: | ----------: | -----------: | ---------------- |
| Pairs of the same groups are alike         |       47.90 |                48.05 |           47.95 |       47.90 |        49.81 | Neither          |
| People differ in activity                  |       47.94 |                38.07 |           37.60 |       45.67 |        39.10 | Neither          |
| A few people are 100 times as active       |       47.40 |                28.49 |           25.88 |       37.56 |        26.98 | Neither          |
| Pairs differ for good                      |       47.87 |                47.31 |           47.56 |       46.01 |        40.02 | Both             |
| Pairs often repeat what they did yesterday |       47.65 |                47.98 |           47.77 |       35.70 |        51.76 | Persistence only |

A pair forecast is credited only if it beats all three others by more than three simulation errors. A tie is not a win.

- **The test is right in all five.** It credits pairs only where pairs carry information.
- **The third world shows why the fitted activity is needed.** Pair history beats the other two there, although no pair has any memory or preference.
- **A win is about prediction.** Persistence wins where pairs differ for good, and nobody there remembers yesterday.

## What a real set of hospital records can answer

The forecast test above is checked in made-up worlds. Running it on the i-Bird hospital records, which the
[2015 paper](https://doi.org/10.1371/journal.pcbi.1004170) describes and the
[2015 release](https://doi.org/10.6084/m9.figshare.1290932) publishes, needs a copy of those records. They carry no
license, so no row of them is in this repository, and nothing derived from them is either. `ibird.py` reads a copy from
a path outside it and prints counts only:

```bash
uv run python research/contact_networks/ibird.py                       # the made-up fixture beside the script
uv run python research/contact_networks/ibird.py \
    --contacts /path/outside/this/repository/mat.day.csv \
    --manifest /path/outside/this/repository/run.json                   # counts, coverage and exclusions
```

The audit decides what the records support, and refuses to write its manifest anywhere inside this repository.

- **One pair-day is one contact.** Each sensor records the other, so a pair usually appears twice a day. The two
  readings are never added. The duration is their mean, with the smallest and largest kept beside it, because readings
  of one pair-day disagree often enough to matter.
- **Every reading is accounted for.** Exact duplicate rows are removed before grouping. Two readings of the same
  ordered pair-day that disagree cannot be told apart, so both are quarantined and neither becomes a contact. The
  counts of pair-days, readings from one side, duplicates and quarantines must add back to the number of input rows.
- **A day with no reading is not a day without contact.** Every calendar day between the first and the last is listed,
  and one with no reading stays an *unresolved* gap until a separate source calls it a known outage or a verified
  zero-contact day. The records cannot tell a sensor that failed from a person who met nobody.
- **Published totals are the only ones quoted here.** The 2015 paper reports 85,025 daily interactions among 590
  participants. The release's own totals, the residual gap against that figure and its terms stay in the private run
  manifest. No count is tuned to close that gap.

**The held-out forecast is not run on these records, and the reason is in them.** The release holds observed contacts
alone. The admission dates and staff schedules are not in it, and the authors' public copy of the
[2024 algorithm study](https://github.com/qleclerc/network_algorithm) points to an institutional archive for them.
Without a dated roster from another source, the only way to say which pairs could have met on a day would be the
contact records themselves, which puts the outcome into the denominator. `--roster` takes such a roster, counts the
people on one side only instead of assuming that identifiers line up, and keeps a scheduled person who was never
recorded. Until one is verified, the comparison stays on made-up worlds.

## The same test on real records

The hospital records above cannot carry the held-out forecast, because nothing in them says who was present on a day.
The [Copenhagen Networks Study](https://doi.org/10.6084/m9.figshare.7267433) can, and for one reason: when a phone
scanned and found nobody, the release still holds a row for it. Coverage is then evidence about a person rather than a
by-product of whom they met, so a covered person with no contact stays in the denominator instead of disappearing from
it. The release describes more than 700 university students over four weeks, scanning every five minutes.

```bash
uv run python research/contact_networks/copenhagen.py --proximity <outside>/bt_symmetric.csv \
  --genders <outside>/genders.csv --manifest <outside>/run.json
```

**The rules were fixed in [the plan](../../docs/plans/contact-networks-plan.md) before the first fit**, and are
repeated by `copenhagen.py`: a day is `timestamp // 86400`, days 0 to 20 fit and days 21 to 27 are predicted, a
contact is a pair-day with at least one scan of that pair, a person is covered on a day when their device produced any
scan row, and a pair is scored on a test day when both people were covered on it and on the day before. The only
attribute released with the contacts is gender, so a group here is a gender, not a ward. The figshare record states no
license, so no row of it and no description of its population is in this repository; `--manifest` writes those counts
outside it, and what follows is this study's own score.

| Forecast                | Brier x 1,000 | Return fraction, error |
| ----------------------- | ------------: | ---------------------: |
| Group rates             |        36.006 |                  0.184 |
| Individual histories    |        35.191 |                  0.160 |
| Fitted activity         |        35.294 |                  0.161 |
| Persistence             |        35.274 |                  0.079 |
| **Pair history**        |    **32.372** |              **0.059** |
| Carry forward yesterday |        62.173 |                  0.782 |
| Constant return         |        35.271 |                  0.078 |

**Knowing the pair pays here, and persistence does not.** Pair history beats all three forecasts that do not use pair
identity, by 3.63, 2.82 and 2.92 per 1,000, and it is ahead on 5 of the 7 days against each. Persistence beats group
rates by 0.73 but not the two activity forecasts (-0.08 and +0.02), so it is not credited: what looks like memory of
yesterday is mostly people who meet a lot. This is the fourth made-up world, not the fifth.

The gap is widest where it should be. Scored over the pairs recorded on both preceding days, pair history is at 164.7
against 296.0 for persistence and 391.0 for group rates; over the pairs with no contact the day before, 29.4 against
31.0. Both sensitivities the plan declared keep the same ordering: taking coverage from the empty and non-participant
scans alone, where a contact can never be its own evidence of presence, gives 32.64 for pair history against 35.47 to
36.32; cutting the contacts to readings at -75 dBm or stronger lowers every score, because fewer pairs then count as
having met, and leaves pair history ahead by 1.25 to 1.37.

- **One study, so the daily differences are the report.** There is no second dataset here to measure a simulation
  error against, and a mean of seven days with five of them in one direction is not a significance test.
- **Prediction, not mechanism.** That knowing a pair predicts tomorrow says nothing about anything passing between
  those two people, which is the warning the made-up worlds exist to make.
- **Students, not patients.** Nothing here transfers to a ward, and the only attribute is gender.
- **The forecasts match the share within a gender closely**, within a few points of the recorded one; the figures are
  in the private manifest with the rest of the description.

## Speed and memory

Is NumPy fast enough, or is a version in Rust worth writing? The budget was set in [the plan](../../docs/plans/contact-networks-plan.md) before these workloads were timed: 10 minutes for each study and 1 GiB for each process.

| Study, with two workers                |         Time | Peak memory of one process |
| -------------------------------------- | -----------: | -------------------------: |
| 400 people, 28 days, 1,000 repetitions | 0.29 minutes |                    108 MiB |
| 2,000 people, 28 days, 100 repetitions | 1.24 minutes |                    276 MiB |

**Decision: no Rust.** The representative study used 3% of its time. Drawing contacts is where the time goes, about 90% of it, so that is the part to look at again if a study needs many thousands of people. Time grows with the square of the number of people.

Each model has the same groups, days, expected contacts, share recorded (80%) and estimator. Times are medians in milliseconds per repetition:

| People, and records per repetition | Independent events | Habits | Network | Network, contacts only | Added by recording | Degrees and return visits |
| ---------------------------------- | -----------------: | -----: | ------: | ---------------------: | -----------------: | ------------------------: |
| 400, about 48,900                  |                1.1 |     18 |      34 |                     29 |                  3 |                         3 |
| 2,000, about 1,230,000             |                1.0 |    502 |   1,378 |                  1,278 |                 87 |                        81 |
| 2,000, about 246,000               |                1.2 |     98 |   1,270 |                  1,263 |                 15 |                        16 |

- **A network costs more when only the groups matter**, about 30 times as much as independent events with 400 people. Use one if the question needs both people: who has many contacts, which pairs return, or what is lost when a person is not seen.
- **The number of pairs decides the cost**, and not the number of contacts: 79,800 pairs a day with 400 people and 1,999,000 with 2,000.
- **Setup is separate** and happens once: about 1 ms, with 400 people or 2,000, for every model. All of them need the expected contacts, which are added up over people who are alike, as everyone in a group is here. It took 13 ms and 0.3 s when every pair was listed. With a different activity for each person, expected contacts take about 3 ms and 40 ms.
- **Habits used more memory than the budget** at 1,230,000 records: 1,292 MiB, against 276 MiB for the network. That engine keeps every event at once.
- **The number of groups hardly changes the time, but it sets the memory.** With 80 groups a process used 739 MiB. With 100, or with 40 and loss that differs by day, the table of recording chances alone would pass 1 GiB while it is made, so those cases were skipped.

A first version took 3.2 seconds per repetition with 2,000 people. Listing pairs without a search and comparing contacts without removing repeats brought that to 1.4 without changing a single draw.

Since 2027-01-01 there is also `SparseNetwork`, which draws contacts and not pairs. Whole experiments like those with 2,000 people here ran about 9 times as fast with 11 contacts a day, and about 12 times with uneven activity and absences, see [the plan](../../docs/plans/sparse-networks-plan.md#version-060-measured-again-on-2027-01-01). `speed.py` times it beside the others, and `speed.py --sparse 7` repeats that comparison in about five minutes.

Measured on 2026-12-31 on two ARM Cortex-A78 cores with 7 GiB of memory, Linux, Python 3.12.3 and NumPy 2.6.0. Contacts had a persistence of 0.64 and two people met with a chance of 8% within a group and 2% between groups. The third row divides those chances by five.

## Limits

- The rates depend on the made-up sizes and chances. They show how large the problem can be, not how large it is anywhere.
- "Uneven activity, the same people" is about one random set of 80 people. Another set would give another rate.
- People are always present here. The library also handles absences.
- Contacts have no order within a day, no duration, and no effect on each other. There is no limit on a person's contacts.

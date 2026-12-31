# Do repeat people break the usual test?

Standard tests for event data treat events as independent. The same person may cause many of them. This study asks how much that matters, in worlds with **no true association**, where every rejection is a false positive.

All counts are made up: 25,000 events, 1,200 strata, 12 zones and four unnamed groups.

## Reproduce

```bash
make study-repeat-people   # about four minutes on two cores
```

## Result

False-positive rate of the Mantel-Haenszel test at the 5% level, from 2,000 simulated datasets per cell. "Even" means everyone in a pool is equally active. "Uneven" means a few people account for most events. Habit is the chance that an event follows the person's own fixed tendency toward certain groups on the other side.

**Repeat actors**, each with a tendency toward certain target groups:

| People per group and zone | Activity | Events from repeat people | No habit | Habit 0.25 | Habit 0.5 | Habit 0.9 |
| ------------------------: | -------- | ------------------------: | -------: | ---------: | --------: | --------: |
|                       100 | Even     |                       98% |     4.7% |      10.3% |     25.5% |     44.1% |
|                       100 | Uneven   |                       99% |     5.9% |      40.1% |     64.1% |     78.8% |
|                     1,000 | Even     |                       53% |     4.5% |       4.9% |      7.4% |     10.7% |
|                     1,000 | Uneven   |                       88% |     5.0% |      10.8% |     25.2% |     45.1% |

**Repeat targets**, each with a tendency toward certain actor groups:

| People per group and zone | Activity | Events from repeat people | No habit | Habit 0.25 | Habit 0.5 | Habit 0.9 |
| ------------------------: | -------- | ------------------------: | -------: | ---------: | --------: | --------: |
|                       100 | Even     |                       98% |     5.1% |       8.5% |     18.2% |     36.2% |
|                       100 | Uneven   |                       99% |     4.6% |      31.8% |     59.5% |     74.2% |
|                     1,000 | Even     |                       48% |     5.2% |       5.8% |      6.0% |      8.7% |
|                     1,000 | Uneven   |                       87% |     4.5% |       8.8% |     18.6% |     39.5% |

Simulation error is at most ±2.2 points (95%).

- **Repeat people alone did no harm**, on either side. With no habit the rate stayed between 4.5% and 5.9%, even when 99% of events came from repeat people.
- **Repeat people with habits did**, on both sides. The rate rose with the habit and with how concentrated the events were.
- **Repeat targets did somewhat less harm than repeat actors here.** That depends on the made-up mix of groups, so do not expect it in general.
- **The estimate itself was not biased.** The average log odds ratio stayed within 0.006 of zero. The intervals were too narrow.
- **Conditional logistic regression did not help.** Its rates matched to within 0.1 point.

The reason is that a test within strata already accounts for how often each group acts. If a person's events are otherwise like anyone else's, who caused them adds no information. They mislead only when one person's events resemble *each other*.

## Limits

- Every group has the same number of people, so groups with more events have more events per person. `AgentEngine(events_per_person=...)` is the alternative when comparing real groups.
- It shows how large the problem could be, not how large it is in any real dataset. That depends on habits that anonymous records do not reveal.
- A person's habit applies in every stratum of a zone. Habits that change over time would do less harm.
- The mix of groups differs between zones and not within them, so a habit picks the same group every time. If the mix changed within a zone, one person's habit could pick different groups there.
- Only one side repeats at a time. Real data can have both.
- Repeat people do not make stratum totals more variable here. See [the design notes](../../docs/design.md#assumptions-and-omissions).

## Change on 2026-12-30

Version 0.2.0 changed how `AgentEngine` draws a habit, because the old way depended on the order of the groups when exposure varied within a zone. Here it does not vary, so the old and new models are the same and only the random draws differ. No figure in the tables moved by more than simulation error allows: the largest change was 2.5 points, from 23.0% to 25.5%. The conclusions stand.

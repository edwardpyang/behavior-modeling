# Do repeat people break the usual test?

Standard tests for event data treat events as independent. The same person may cause many of them. This study asks how much that matters, in worlds with **no true association**, where every rejection is a false positive.

All counts are made up: 25,000 events, 1,200 strata, 12 zones and four unnamed groups.

## Reproduce

```bash
make study-repeat-people   # about two minutes on two cores
```

## Result

False-positive rate of the Mantel-Haenszel test at the 5% level, from 2,000 simulated datasets per cell. "Even" means everyone in a pool is equally active. "Uneven" means a few people account for most events. Habit is the chance that an event follows the person's own fixed tendency toward certain targets.

| People per group and zone | Activity | Events from repeat people | No habit | Habit 0.25 | Habit 0.5 | Habit 0.9 |
| ------------------------: | -------- | ------------------------: | -------: | ---------: | --------: | --------: |
|                       100 | Even     |                       98% |     5.3% |      10.2% |     23.1% |     45.0% |
|                       100 | Uneven   |                       99% |     4.6% |      41.5% |     64.2% |     81.7% |
|                     1,000 | Even     |                       53% |     5.1% |       5.9% |      6.3% |     10.2% |
|                     1,000 | Uneven   |                       88% |     4.2% |      10.8% |     23.3% |     47.4% |

Simulation error is at most ±2.2 points (95%).

- **Repeat people alone did no harm.** With no habit the rate stayed between 4.2% and 5.3%, even when 99% of events came from repeat people.
- **Repeat people with habits did.** The rate rose with the habit and with how concentrated the events were.
- **The estimate itself was not biased.** The average log odds ratio stayed within 0.011 of zero. The intervals were too narrow.
- **Conditional logistic regression did not help.** Its rates matched to within 0.1 point.

The reason is that a test within strata already accounts for how often each group acts. If a person's events are otherwise like anyone else's, who caused them adds no information. They mislead only when one person's events resemble *each other*.

## Limits

- It shows how large the problem could be, not how large it is in any real dataset. That depends on habits that anonymous records do not reveal.
- A person's habit applies in every stratum of a zone. Habits that change over time would do less harm.
- Repeat people do not make stratum totals more variable here. See [the design notes](../../docs/design.md#assumptions-and-omissions).

# How long does an infection take to spread?

It depends on chance, on who starts it, on how often people meet and on whom they meet. This study measures each of these in a made-up population whose truth is known. Then it asks how much of that daily case counts can show.

**The population, its contacts, the risk of a contact and the reporting are made up.** Only the timing of infection comes from data: an incubation period of 5.8 days on average, and infections centered 1.7 days before symptoms, from [a fit to 93 published pairs](../presymptomatic/README.md) of one outbreak of the Delta variant. Nothing here is a prediction for a real place.

## Reproduce

```bash
make study-spread   # about ten minutes on two cores
```

## How long it takes

There are 2,000 people with 10 contacts a day on average, unless a row says otherwise. A typical case infects 1.62 others at first, and cases double every 6.7 days. Times are the median and the middle 95% of outbreaks that got that far, from 1,000 outbreaks a row (200 for 20,000 people).

| Setting                      | Days to 10% infected |    Days to 50% | Never reached 10% |
| ---------------------------- | -------------------: | -------------: | ----------------: |
| 1 person starts it           |        43 (28 to 77) | 72 (53 to 111) |               39% |
| 3 people start it            |        35 (24 to 65) |  63 (48 to 95) |                7% |
| **10 people start it**       |        23 (17 to 35) |  51 (40 to 68) |                0% |
| 10 people, among 500         |         11 (7 to 18) |  35 (26 to 58) |                0% |
| 10 people, among 20,000      |        45 (38 to 57) |  73 (65 to 86) |                0% |
| 10 people, 6 contacts a day  |       78 (43 to 165) |          never |               81% |
| 10 people, 15 contacts a day |        14 (11 to 18) |  24 (21 to 29) |                0% |

- **When one person starts it, luck decides.** Four in ten of these outbreaks die out early. The others take from 4 to 11 weeks to reach 10%.
- **Ten times as many people take about 22 days longer**, and not ten times as long, because cases multiply.
- **Contacts matter most.** With 15 a day instead of 10, half are infected in half the time. With 6, a typical case infects 0.97 others, so most outbreaks fade.
- **The timing of infectiousness matters too.** If it peaks 3 days before symptoms or on the day of symptoms, 50% are infected after 77 or 48 days and not 51.

## Meeting the same people

There are 400 people, and 5 of them start it. Pairs can meet afresh each day, often repeat what they did yesterday, or be lasting: each person has about 1.5 times as many regulars as daily contacts, and meets each on half of the days. In the last case, people meet the same others every day.

| 4 contacts a day          | Infections per case | Doubling time | Infected in the end | Never reached 50% |
| ------------------------- | ------------------: | ------------: | ------------------: | ----------------: |
| New contacts              |                1.61 |      6.7 days |                 65% |                2% |
| **Equal risk a contact**  |                     |               |                     |                   |
| Often repeat yesterday    |                1.50 |      7.8 days |                 59% |               10% |
| Lasting pairs             |                1.51 |      7.7 days |                 60% |                8% |
| The same people every day |                1.35 |     10.5 days |                 47% |               58% |
| **Equal early growth**    |                     |               |                     |                   |
| Often repeat yesterday    |                1.60 |      6.7 days |                 65% |                2% |
| Lasting pairs             |                1.59 |      6.7 days |                 65% |                2% |
| The same people every day |                1.56 |      6.7 days |                 63% |                3% |

- **At equal risk, meeting the same people slows an infection down.** A second contact with someone who is already infected does nothing.
- **It matters less when people have many contacts.** With 10 a day, the same people every day give 1.47 infections per case and 57% infected.
- **Once growth is equal, almost nothing is left of the difference.** All four reach 10% after 14 to 15 days and 50% after 41. So for timing, early growth says nearly everything here, and who meets whom matters through it.

The share infected in the end is an average over outbreaks that reached 10%, with a simulation error of at most ±0.6 points. A [2025 preprint](https://arxiv.org/abs/2507.10257) finds that frequent contacts give *larger* epidemics at equal growth. Here they give slightly smaller ones, 63% against 65%. The models differ, and this study does not explain the gap.

## Staying home after symptoms

There are 2,000 people, and 10 of them start it.

| Who stops meeting others        | Infections per case | Infected in the end | Never reached 10% | Infections before symptoms |
| ------------------------------- | ------------------: | ------------------: | ----------------: | -------------------------: |
| Nobody                          |                1.62 |                 65% |                0% |                        66% |
| 90%, 3 days after symptoms      |                1.57 |                 63% |                0% |                        68% |
| 90%, one day after              |                1.34 |                 47% |                0% |                        79% |
| 50%, on the day of symptoms     |                1.34 |                 46% |                1% |                        79% |
| **90%, on the day of symptoms** |                1.11 |                 23% |               26% |                        95% |

- **Speed counts as much as numbers.** Half of the people at once do as much as 90% a day later. After three days there is little left to prevent.
- **Isolation cannot stop this infection alone**, because two thirds of infections come before symptoms.
- **The share before symptoms is not a property of the infection.** It rises from 66% to 95% when people isolate quickly. The [Guangdong pairs](../presymptomatic/README.md) hint at a rise during the outbreak. This shows that faster isolation could cause one, and not that it did.

## What case counts say

The usual method fits a straight line to the logarithm of daily counts. Here it uses 21 days from the tenth reported case, or the last 14 days before the records are read, which is when 100 cases have been reported. The true growth is 10.9% a day.

| Records                              | Unlimited records | 2,000 people | 100,000 people | Interval holds the truth, 2,000 | 100,000 |
| ------------------------------------ | ----------------: | -----------: | -------------: | ------------------------------: | ------: |
| Every case at once                   |             10.9% |         8.9% |          10.1% |                             72% |     81% |
| 30% of cases, 2.8 days late          |             10.9% |         7.5% |          10.1% |                             63% |     91% |
| Share reported rises from 10% to 40% |             13.6% |         9.3% |          13.2% |                             82% |     72% |
| Last 14 days, by day of report       |             10.9% |         7.6% |          11.4% |                             83% |     95% |
| Last 14 days, by day of symptoms     |             −1.0% |        −3.4% |          −0.4% |                              2% |     13% |

Averages are from 1,000 outbreaks, or 100 among 100,000 people.

- **Counting recent cases by day of symptoms can hide an outbreak.** Cases double every 6.7 days, and the counts seem to fall, because late reports are still missing. Counting the same cases by day of report avoids this.
- **Missing a constant share of cases does not bias growth.** A share that rises looks like faster spread.
- **Small populations run out of people**, so growth over three weeks falls short of early growth. No reporting is at fault.
- **The usual interval is too narrow** even for complete counts, because one day's cases cause the next ones.
- **Counts cannot say how many people a case infects.** That needs an assumed time between infections. The right one gives 1.62 from unlimited records. One that is twice as long gives 2.28 from the same counts.

## Limits

- Nobody has overlapping circles of contacts, such as a household or a class where everyone meets everyone. [Published work](https://doi.org/10.1186/1742-4682-6-11) finds that such circles slow an infection further, so real times could be longer.
- Everyone with an infection has symptoms, is present every day and stays immune. Nobody changes behavior, except those who isolate.
- The fitted timing describes infections that happened, which already reflect contacts and isolation in that outbreak. It stands in for infectiousness here.
- Each kind of lasting pairs is one random set of friendships.
- With 2,000 people and 10 first cases, half a percent are infected on day 0.

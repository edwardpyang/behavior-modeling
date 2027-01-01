# How long does an infection take to spread?

It depends on chance, on who starts it, on how often people meet and on whom they meet. This study measures each of these in a made-up population whose truth is known. Then it asks how much of that daily case counts can show.

**The population, its contacts, the risk of a contact and the reporting are made up.** Only the timing of infection comes from data: an incubation period of 5.8 days on average, and infections centered 1.7 days before symptoms, from [a fit to 93 published pairs](../presymptomatic/README.md) of one outbreak of the Delta variant. Nothing here is a prediction for a real place.

## Reproduce

```bash
make study-spread   # about 6 minutes on two cores
```

## How long it takes

There are 2,000 people with 10 contacts a day on average, unless a row says otherwise. A typical case infects 1.62 others at first, and cases double every 6.7 days. Times are the median and the middle 95% of outbreaks that got that far, from 1,000 outbreaks a row (200 for 20,000 people).

| Setting                      | Days to 10% infected |    Days to 50% | Never reached 10% |
| ---------------------------- | -------------------: | -------------: | ----------------: |
| 1 person starts it           |        43 (28 to 76) | 71 (53 to 109) |               37% |
| 3 people start it            |        35 (24 to 60) |  63 (49 to 92) |                6% |
| **10 people start it**       |        23 (17 to 34) |  50 (41 to 66) |                0% |
| 10 people, among 500         |         11 (7 to 19) |  35 (25 to 56) |                0% |
| 10 people, among 20,000      |        46 (39 to 57) |  74 (66 to 87) |                0% |
| 10 people, 6 contacts a day  |       80 (45 to 169) |          never |               81% |
| 10 people, 15 contacts a day |        14 (11 to 18) |  24 (21 to 29) |                0% |

- **When one person starts it, luck decides.** Almost four in ten of these outbreaks die out early. Most of the others take 4 to 11 weeks to reach 10%.
- **Ten times as many people take about 23 days longer**, and not ten times as long, because cases multiply.
- **Contacts matter most.** With 15 a day instead of 10, half are infected in half the time. With 6, a typical case infects 0.97 others, so most outbreaks fade.
- **Earlier infectiousness is faster if each case infects as many people.** At 1.62 infections per case, a peak 3 days before symptoms gives half infected after 43 days, and a peak on the day of symptoms after 62.
- **At equal risk per contact, that is reversed**, because a peak before symptoms often falls before a person can infect anyone. Infections per case are then 1.39 and 1.81. Half are infected after 78 and 48 days, and 44% of the outbreaks with the early peak never get that far.

## Meeting the same people

There are 400 people with 4 contacts a day, and 5 of them start it. Pairs can meet afresh each day, or often repeat what they did yesterday, or last. "Regulars" are 6 people whom each person meets on half of the days. "The same 4 daily" are met every day.

| 4 contacts a day             | Infections per case | Doubling time | Infected in the end | Days to 50% | Never reached 50% |
| ---------------------------- | ------------------: | ------------: | ------------------: | ----------: | ----------------: |
| New contacts                 |                1.61 |      6.7 days |                 65% |          41 |                2% |
| **Equal risk a contact**     |                     |               |                     |             |                   |
| Often repeat yesterday       |                1.50 |      7.8 days |                 59% |          48 |               10% |
| Regulars on half of the days |                1.38 |     10.0 days |                 57% |          57 |               21% |
| The same 4 daily             |                1.02 |      219 days |                 26% |         103 |               98% |
| About 4 daily, more for some |                1.34 |     10.7 days |                 47% |          63 |               58% |
| **Equal early growth**       |                     |               |                     |             |                   |
| Often repeat yesterday       |                1.60 |      6.7 days |                 65% |          42 |                2% |
| Regulars on half of the days |                1.59 |      6.7 days |                 72% |          38 |                0% |
| The same 4 daily             |                1.53 |      6.7 days |                 87% |          30 |                0% |
| About 4 daily, more for some |                1.56 |      6.7 days |                 64% |          40 |                2% |

- **At equal risk, meeting the same people slows an infection down, and can almost stop it.** A second contact with someone who is already infected does nothing, and one of the four infected them in the first place.
- **At equal early growth, it is the other way round.** The same 4 people daily then give a *larger* and *faster* epidemic: 87% infected and not 65%, and half of all people after 30 days and not 41. Equal growth takes a riskier infection there. So early growth alone does not say how an epidemic goes on.
- **Uneven numbers of friends hide both effects.** In the last row of each block people have 4 friends on average, and between none and 13. Nothing else differs from the row with exactly 4. This row was the only one in the first version of this page, which therefore said that equal growth leaves almost no difference.
- **It matters less when people have many contacts.** With 10 a day, the same 10 people daily give 1.35 infections per case and 56% infected at equal risk, and 73% at equal growth.

So "do people meet the same others?" has no single answer. It depends on what is held equal, and on how evenly friends are spread. A [2025 preprint](https://arxiv.org/abs/2507.10257) also finds larger epidemics from frequent contacts at equal growth. Its model differs, with homes, schools and workplaces.

Infected in the end and days are for outbreaks that reached 10% and 50%. Where pairs last, each row averages 10 random sets of friendships. With equal numbers of friends, the sets agree within about two points. With uneven numbers they range from 46% to 49% at equal risk, and from 62% to 65% at equal growth.

## Staying home after symptoms

There are 2,000 people, and 10 of them start it.

| Who stops meeting others        | Infections per case | Infected in the end | Never reached 10% | Infections before symptoms |
| ------------------------------- | ------------------: | ------------------: | ----------------: | -------------------------: |
| Nobody                          |                1.62 |                 65% |                0% |                        66% |
| 90%, 3 days after symptoms      |                1.57 |                 63% |                0% |                        68% |
| 90%, one day after              |                1.34 |                 47% |                1% |                        79% |
| 50%, on the day of symptoms     |                1.34 |                 46% |                1% |                        79% |
| **90%, on the day of symptoms** |                1.11 |                 22% |               23% |                        95% |

The third column is for outbreaks that reached 10%. Among all outbreaks in the last row, 18% are infected on average.

- **Speed counts as much as numbers.** Half of the people at once do as much as 90% a day later. After three days there is little left to prevent.
- **Isolation cannot stop this infection alone**, because two thirds of infections come before symptoms.
- **The share before symptoms is not a property of the infection.** It rises from 66% to 95% when people isolate quickly. The [Guangdong pairs](../presymptomatic/README.md) hint at a rise during the outbreak. This shows that faster isolation could cause one, and not that it did.

## What case counts say

The usual method fits a straight line to the logarithm of daily counts. Here it uses 21 days from the tenth reported case, or the last 14 days before the records are read, which is when 100 cases have been reported. The true growth is 10.9% a day.

| Records                              | Unlimited records | 2,000 people | 100,000 people | Interval holds the truth, 2,000 | 100,000 |
| ------------------------------------ | ----------------: | -----------: | -------------: | ------------------------------: | ------: |
| Every case at once                   |             10.9% |         8.9% |          10.0% |                             70% |     86% |
| 30% of cases, 3.0 days late          |             10.9% |         7.5% |          10.0% |                             65% |     94% |
| Share reported rises from 10% to 40% |             13.6% |         9.2% |          12.6% |                             82% |     80% |
| Last 14 days, by day of report       |             10.9% |         7.8% |          11.3% |                             84% |     97% |
| Last 14 days, by day of symptoms     |             −1.0% |        −3.3% |          −0.7% |                              2% |      9% |

Averages are from 1,000 outbreaks, or 100 among 100,000 people. In a column, all rows see the same outbreaks, so they differ only in what was reported and how it was fitted.

- **Counting recent cases by day of symptoms can hide an outbreak.** Cases double every 6.7 days, and the counts seem to fall, because late reports are still missing. Counting the same cases by day of report avoids this.
- **Missing a constant share of cases does not bias growth by itself**, as unlimited records show. In 2,000 people the tenth report comes later, when more people have been infected already, and most of the extra shortfall comes from that. A share that rises looks like faster spread.
- **Small populations run out of people**, so growth over three weeks falls short of early growth. No reporting is at fault.
- **The usual interval holds the truth too rarely**, even for complete counts among 100,000 people: 86% and not 95%. It takes days as independent, which they are not in an outbreak. In the small population, people running out adds to this.
- **Counts cannot say how many people a case infects.** That needs an assumed time between infections. The right one gives 1.62 from unlimited records. One that is twice as long gives 2.41 from the same counts.

## Limits

- Nobody has overlapping circles of contacts, such as a household or a class where everyone meets everyone. [Published work](https://doi.org/10.1186/1742-4682-6-11) finds that such circles slow an infection further, so real times could be longer.
- Everyone with an infection has symptoms, is present every day and stays immune. Nobody changes behavior, except those who isolate.
- The fitted timing describes infections that happened, which already reflect contacts and isolation in that outbreak. It stands in for infectiousness here.
- Lasting pairs were tried among 400 people only.
- With 2,000 people and 10 first cases, half a percent are infected on day 0.

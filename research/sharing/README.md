# Do people need several nudges before they share something?

Someone sees a post from one friend and ignores it, then from a second, and shares it. Or one look is enough, or people tire of it. Which of the three matters for a campaign: whether to reach many people once, or fewer people often. This page asks what records of a campaign could say about it. **Everything here is made up.**

## Result

**The amount of data is not the problem.** One campaign that about 300 people take up was enough to find a real trend in 98% of repetitions or more, and five campaigns of 30 people each in 94%. When there was no trend, the fit claimed one in 6% and 8%, where 5% is expected.

**Differences between people are.** With 5,000 people taking it up, a fit that ignores them is sure of a wrong answer, when in truth one exposure is enough:

- **If willingness varies** from person to person, the fit says that people **lose interest** in 98% of repetitions. The willing act early, and those who are left are not.
- **If active people are more willing**, or if **friends are alike**, it says that people **need several** in 100%. People with many exposures are then the willing ones.

**Comparing like with like repairs the second kind**, if records show who is active and who belongs together. Nothing here repairs the first.

**Poor records do less harm.** If half of the contacts go unnoticed, or ads are missing from the records, the trend looks weaker than it is but keeps its direction.

So a small trend in real records means little, in either direction. In these worlds false trends reached 0.14 where the real ones were 0.5. Larger differences between people would give larger false ones.

## Reproduce

```bash
make study-sharing   # under an hour on two cores
```

## The made-up world

20,000 people for 28 days. The average person meets 4 others a day, and half of the pairs repeat the day before. There are five levels of activity, from a quarter of the average to four times, and two circles of friends who keep nine of ten contacts to themselves. Twenty people start each campaign. Everyone who takes it up shows it to everyone they meet from the next day on, and each such contact is an exposure.

The hazard of taking it up at exposure `k` is that of the first times `k ** trend`. The trend is -0.5 if people lose interest, 0 if one exposure is enough and 0.5 if they need several: the fourth exposure then works half as well as the first, as well, or twice as well. The first chance is set so that the campaign reaches the wanted number of people on average.

The records hold every contact with someone who shows it, and who took it up from whom. `fit_trend` estimates the trend, with a level of its own for each campaign and kind of people. Its 95% interval decides: below 0, above 0, or neither.

## How many people must take it up?

How often the fit says the right thing, in 200 repetitions. For "one is enough" that means it finds no trend.

| People who take up each campaign | Campaigns | Lose interest | One is enough | Need several |
| -------------------------------: | --------: | ------------: | ------------: | -----------: |
|                         about 30 |         1 |           20% |           94% |          44% |
|                         about 30 |         5 |           94% |           92% |          94% |
|                        about 100 |         1 |           80% |           96% |          82% |
|                        about 100 |         5 |          100% |           94% |         100% |
|                        about 300 |         1 |           98% |           94% |         100% |
|                      about 1,000 |         1 |          100% |           94% |         100% |

A perfect method would find a false trend in 5%, so 95% is the best to hope for in the middle column. The error of each share is at most 3.5 points.

## What if the world or the records differ?

Five campaigns of about 1,000 people each. The first three columns give the average estimate. Its simulation error is 0.002 or less.

| What differs                          | True -0.5 | True 0 | True 0.5 | Sure of a false trend when it is 0 |
| ------------------------------------- | --------: | -----: | -------: | ---------------------------------: |
| Nothing                               |     -0.50 |   0.00 |     0.50 |                                 4% |
| Half of contacts are not noticed      |     -0.33 |   0.00 |     0.35 |                                 2% |
| Half of contacts are not recorded     |     -0.54 |   0.00 |     0.50 |                                 8% |
| Ads that are not recorded             |     -0.47 |   0.00 |     0.45 |                                 6% |
| Willingness varies                    |     -0.56 |  -0.09 |     0.36 |                            **98%** |
| Active people are more willing        |     -0.36 |   0.14 |     0.63 |                           **100%** |
| ... compared by activity              |     -0.50 |   0.00 |     0.50 |                                 6% |
| One circle of friends is more willing |     -0.41 |   0.09 |     0.59 |                           **100%** |
| ... compared by activity              |     -0.39 |   0.10 |     0.61 |                           **100%** |
| ... compared by activity and circle   |     -0.50 |   0.00 |     0.50 |                                 6% |

Comparing by activity and circle did not help when willingness varies for no reason that records show: the estimate stayed at -0.09.

Willingness varies like an exponential distribution with an average of 1. Active people are more willing by the square root of their activity, so the most active are four times as willing as the least. One circle is three times as willing as the other.

With "need several" the right direction was found in every condition and repetition, and the same for "lose interest". The size of the trend was often wrong.

## What this means for real records

- **Records of campaigns with a few hundred people can be worth studying**, such as the five campaigns in the virtual world Timik.pl ([Jankowski and others, 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5634324/)). They name sender, receiver and time of 4,981 transfers, and there are records of messages, visits, friendships and logins.
- **Compare people of similar activity and the same circles of friends**, and say how much that changes the answer.
- **A trend near 0 does not show that one exposure is enough**: "need several" and varying willingness can cancel out.
- **The same people in several campaigns could help** with willingness, because a person who took up one thing early may do so again. This is not built or tested.

## Limits

- The chance does not change over time here. If something grows old or becomes fashionable, later exposures work less or better for a reason that has nothing to do with their number.
- Repeated contacts with one friend count like contacts with several. Studies of sharing often ask whether *different* people are needed.
- A chance that first rises and then falls does not fit a single trend.
- The fit knows the day's contacts in order, and when each person stopped counting.
- How much false trends matter depends on how different people are, which is made up here.

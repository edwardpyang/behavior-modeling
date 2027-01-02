# Does it help if several neighbors show someone the same thing?

In the [Detective Game](https://arxiv.org/abs/2010.02188) (James Houghton, 2020), 2,400 people solved a made-up crime in groups of 20. Each began with four clues and could see the clues that three neighbors were keeping. They could keep a clue, which showed it to their own neighbors, or file it as a dead end. Who sat where and who began with which clue was random, and every move was recorded.

So each clue spreads from person to person like a post that is shared, and [the made-up study of sharing](../sharing/README.md) says what to beware of: people who differ look like repeats that work less, or more.

> **Being revised (2027-01-01).** A review found faults in the part about persuasion, and the code has changed since the numbers below were made. Do not rely on them until this note is gone.

## Result

**Another neighbor persuades people, a little.** Judged against 200 sets of simulated games in which neighbors do not persuade:

- **People take back a rejected clue more often after another neighbor shows it**: 1.46 times as often as the delay alone gives, where the simulated games give 1.05 (0.93 to 1.19). That is significant (p = 0.005). It is still rare: 249 of 2,142 times, about 70 more than without persuasion.
- **People who file a clue keep it more often if two or more neighbors show it.** That is significant too (p = 0.01), and worth about 2 percentage points on 71%.

**Whether repeats work less and less cannot be said.** A second showing seemed to be worth 0.42 of a first one in getting a clue taken up. But simulated games in which every showing works alike, and people have opinions of their own about each clue, look nearly the same.

## Reproduce

```bash
git clone https://github.com/JamesPHoughton/interdependent-diffusion /outside/game   # this page used commit de26f03
make study-detective-game GAMES=/outside/game/experiment/results-anonymized/experiment   # over an hour on two cores
```

The records state no license. Keep them outside this repository. This page gives totals only.

## The records

120 games, half with clues that build on each other ("linked") and half with clues that do not ("separate").

| What                                                          |  Count |
| ------------------------------------------------------------- | -----: |
| A neighbor shows a person a clue that they did not begin with | 73,956 |
| The person keeps it, at once or later                         | 36,406 |
| The person files it, either way                               | 48,293 |
| The person first rejects it                                   | 14,061 |
| Another neighbor then shows the rejected clue                 |  2,142 |
| The person takes it back after that                           |    249 |

`games.py` replays the log of every game. Before this was used, it was compared with the table that the author made from the same log: 36,404 of the 36,406 times when a clue was taken up were in both, less than a second apart.

## Do more neighbors persuade?

The first two rows of each part are log odds of keeping a clue, among people who file it at that moment. The third is how many times as often people take back a rejected clue after another neighbor shows it, compared with equally well liked clues as long after their rejection.

"Without any" is the average and the middle 95% of 200 sets of simulated games in which neighbors do not persuade. It is not 0, or 1, because well-liked clues are shown by more neighbors, and the method only removes a part of that. So the real answer has to be compared with it. `p` is the share of those sets with an answer at least as high, so it is one-sided.

| Clues    | Question                            | Real games |          Without any |     p |
| -------- | ----------------------------------- | ---------: | -------------------: | ----: |
| All      | Keep it: two or more, against one   |       0.20 |  0.12 (0.05 to 0.19) | 0.010 |
|          | Keep it: three, against two         |       0.23 | 0.11 (-0.03 to 0.28) | 0.080 |
|          | Take it back after another shows it |       1.46 |  1.05 (0.93 to 1.19) | 0.005 |
| Separate | Keep it: two or more, against one   |       0.28 |  0.15 (0.06 to 0.23) | 0.010 |
|          | Keep it: three, against two         |       0.27 | 0.12 (-0.08 to 0.32) | 0.090 |
|          | Take it back after another shows it |       1.71 |  1.04 (0.88 to 1.26) | 0.005 |
| Linked   | Keep it: two or more, against one   |       0.10 | 0.08 (-0.01 to 0.17) | 0.303 |
|          | Keep it: three, against two         |       0.16 | 0.07 (-0.17 to 0.31) | 0.224 |
|          | Take it back after another shows it |       1.21 |  1.04 (0.88 to 1.21) | 0.035 |

0.005 is the lowest `p` that 200 sets can give. A first run, with other random numbers, gave 0.015 and 0.005 for all clues.

The effect is clearer for separate clues than for linked ones. That difference itself was not tested.

## Do repeats work less and less?

Each showing adds to the chance per minute that a person takes up a clue, rising within seconds and fading over minutes. The fit gives a second and a third showing a worth against the first, with effects of each person, each clue and each minute. It finds the right worth in simulated games.

| Games                                                   | Second | Third | Second, if within 10 s | 10 to 30 s | 30 to 90 s | Later |
| ------------------------------------------------------- | -----: | ----: | ---------------------: | ---------: | ---------: | ----: |
| **Real**                                                |   0.42 |  0.21 |                   0.50 |       0.38 |       0.47 |  0.40 |
| Simulated: a second is worth 0.42, a third 0.21         |   0.42 |  0.23 |                   0.44 |       0.43 |       0.42 |  0.42 |
| Simulated: all worth the same, no opinions of one's own |   0.99 |  1.00 |                   1.01 |       0.99 |       1.00 |  0.99 |
| Simulated: all worth the same, opinions vary by 1.0     |   0.49 |  0.31 |                   0.60 |       0.56 |       0.52 |  0.45 |
| Simulated: all worth the same, opinions vary by 1.5     |   0.36 |  0.20 |                   0.44 |       0.42 |       0.38 |  0.34 |

"Vary by" is the variance of how much one person likes one clue, against an average of 1. It is made up, and nothing in the records says what it is. If a second showing comes soon, people have had little time to decide, so opinions should matter less. That does not separate the two accounts either.

## What this means for campaigns

- **Reaching people through a second friend can be worth it even if the first one failed**, but here it changed few minds.
- **Fewer responses to a second exposure do not show that people tire of it.** Those who like it may simply have said yes already.
- **To know more, choose at random who gets a second exposure**, and compare. The sharing of a coupon in a [country-wide experiment](https://sociologicalscience.com/articles-v12-28-685/) did that.

## Limits

- **These questions were chosen after a first look at the counts**, and not in advance. The experiment was made for another question.
- There are nine comparisons. The two with p = 0.005 would survive a correction for that, and those with 0.010 would not.
- The comparison with simulated games is as good as the simulated players. They differ in speed and liking, with the spread and the correlation that make the fit give what it gives for the real games. Neighbors who like a clue for reasons that the next person shares, beyond the clue itself, would look like persuasion. Seats were random, so neighbors were not alike to begin with.
- People were paid to be right, and had eight minutes. A clue that two others believe is evidence. A post that two friends share may not be.

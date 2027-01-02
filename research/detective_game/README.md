# Does it help if several neighbors show someone the same thing?

In the [Detective Game](https://arxiv.org/abs/2010.02188) (James Houghton, 2020), 2,400 people solved a made-up crime in groups of 20. Each began with four clues and could see the clues that three neighbors were keeping. They could keep a clue, which showed it to their own neighbors, or file it as a dead end. Who sat where and who began with which clue was random, and every move was recorded.

So each clue spreads from person to person like a post that is shared, and [the made-up study of sharing](../sharing/README.md) says what to beware of: people who differ look like repeats that work less, or more.

## Result

**Whether repeats work less and less cannot be said.** A second showing seemed to be worth 0.42 of a first one in getting a clue taken up. But simulated games in which every showing works alike, and people have opinions of their own about each clue, look nearly the same.

**The records are consistent with a little persuasion, and do not establish it.**

- **People take back a rejected clue 1.46 times as often after another neighbor shows it.** If someone out of their sight shows it, 1.08 times. So it is not just that the whole game came to like the clue. But if tastes drift together among neighbors, and nobody persuades anybody, such a ratio can appear too: 1.27 on average with a strong drift, and 1.46 or more in 4 of 300 sets of games.
- **That people keep a clue more often if two neighbors show it says nothing about persuasion.** It was the same for someone out of sight, and drifting tastes give as much.

An earlier version of this page claimed more. A review of it led to the worlds with drifting tastes, the people out of sight and the withdrawals below.

## Reproduce

```bash
git clone https://github.com/JamesPHoughton/interdependent-diffusion /outside/game   # this page used commit de26f03
make study-detective-game GAMES=/outside/game/experiment/results-anonymized/experiment   # over an hour on two cores; see WORKERS
```

The records state no license. Keep them outside this repository. This page gives totals only.

## The records

120 games, half with clues that build on each other ("linked") and half with clues that do not ("separate").

| What                                                          |  Count |
| ------------------------------------------------------------- | -----: |
| A neighbor shows a person a clue that they did not begin with | 73,943 |
| The person files it, either way                               | 48,293 |
| The person first rejects it                                   | 14,061 |
| Another neighbor then shows the rejected clue                 |  2,142 |
| The person takes it back after that                           |    249 |
| A person withdraws a clue that they began with                |  4,020 |
| A person withdraws a clue that they kept                      |  4,666 |

`games.py` replays the log of every game. Before this was used, it was compared with the table that the author made from the same log: 36,404 of the 36,406 times when a clue was taken up were in both, less than a second apart.

**A neighbor who showed a clue may no longer show it.** So there are two questions: how many neighbors have *ever* shown it, and how many show it *now*. Of the decisions by people to whom two or three neighbors had shown a clue, 10% came when fewer were showing it. The answers below are given for both.

## Do repeats work less and less?

Each showing adds to the chance per minute that a person takes up a clue, rising within seconds and fading over minutes. The fit gives a second and a third showing a worth against the first, with effects of each person, each clue and each minute. It finds the right worth in simulated games.

| Games                                                   | Second | Third | Second, if within 10 s | 10 to 30 s | 30 to 90 s | Later |
| ------------------------------------------------------- | -----: | ----: | ---------------------: | ---------: | ---------: | ----: |
| **Real**                                                |   0.42 |  0.21 |                   0.50 |       0.38 |       0.47 |  0.40 |
| Real, if a showing ends when it is withdrawn            |   0.47 |  0.21 |                   0.60 |       0.47 |       0.52 |  0.43 |
| Simulated: a second is worth 0.42, a third 0.21         |   0.42 |  0.23 |                   0.44 |       0.43 |       0.42 |  0.42 |
| Simulated: all worth the same, no opinions of one's own |   0.99 |  1.00 |                   1.01 |       0.99 |       1.00 |  0.99 |
| Simulated: all worth the same, opinions vary by 1.0     |   0.49 |  0.31 |                   0.60 |       0.56 |       0.52 |  0.45 |
| Simulated: all worth the same, opinions vary by 1.5     |   0.36 |  0.20 |                   0.44 |       0.42 |       0.38 |  0.34 |

"Vary by" is the variance of how much one person likes one clue, against an average of 1. It is made up, and nothing in the records says what it is. If a second showing comes soon, people have had little time to decide, so opinions should matter less. That does not separate the two accounts either.

## Do more neighbors persuade?

The questions are whether people who file a clue keep it more often if more neighbors show it (in log odds, where 0 is no difference), and how many times as often people take back a rejected clue after another neighbor shows it. The second compares them with equally well liked clues, as long after their rejection.

Both are also asked about **people out of sight**, two seats away. They cannot persuade anybody directly. What they seem to do shows how much comes from the clue itself.

Popular clues are shown by more neighbors, so the answers are not 0 and 1 even if nobody persuades anybody. So each is compared with five kinds of simulated games without persuasion. In the first, tastes stay the same. In the others they drift, with a standard deviation of 1 or 2 in log odds and a memory of two minutes: among neighbors, who drift half together, or in the whole game. **How much tastes really drift is not known, so these worlds are made up.** Each cell is the average, with the middle 95%, of 2,000 sets of games in the first world and 300 in each of the others.

| All clues                                   | Real | Tastes stay the same | Neighbors drift, by 1 | Neighbors drift, by 2 | Whole game drifts, by 1 | Whole game drifts, by 2 |
| ------------------------------------------- | ---: | -------------------: | --------------------: | --------------------: | ----------------------: | ----------------------: |
| Keep: two or more ever showed it            | 0.21 |  0.09 (0.03 to 0.15) |   0.15 (0.09 to 0.22) |   0.24 (0.18 to 0.31) |     0.11 (0.05 to 0.17) |     0.16 (0.09 to 0.23) |
| Keep: two or more show it now               | 0.26 |  0.09 (0.03 to 0.16) |   0.18 (0.12 to 0.25) |   0.30 (0.23 to 0.38) |     0.15 (0.08 to 0.21) |     0.22 (0.15 to 0.29) |
| Keep: someone out of sight showed it        | 0.21 |  0.09 (0.02 to 0.17) |   0.12 (0.04 to 0.19) |   0.14 (0.07 to 0.21) |     0.15 (0.07 to 0.22) |     0.24 (0.16 to 0.31) |
| Take back: another ever showed it           | 1.46 |  1.04 (0.90 to 1.18) |   1.12 (0.97 to 1.27) |   1.27 (1.10 to 1.44) |     1.13 (0.97 to 1.29) |     1.45 (1.27 to 1.65) |
| Take back: more show it now                 | 1.51 |  1.04 (0.89 to 1.19) |   1.16 (1.01 to 1.34) |   1.36 (1.17 to 1.55) |     1.18 (1.01 to 1.36) |     1.57 (1.37 to 1.82) |
| Take back: only someone out of sight did it | 1.08 |  1.02 (0.90 to 1.15) |   1.06 (0.94 to 1.19) |   1.08 (0.96 to 1.21) |     1.12 (1.00 to 1.27) |     1.44 (1.27 to 1.61) |

- **Steady tastes do not fit.** The real games have far more keeping after someone out of sight showed a clue than this world gives (p = 0.002). So its small p-values for the other questions (0.0005, the lowest that 2,000 sets can give) say that *something* is missing, and not that it is persuasion.
- **A strong drift of the whole game does not fit either.** It gives the 1.46, but also 1.44 for people out of sight, where the real games have 1.08. None of its 300 sets was that low.
- **A strong drift among neighbors fits best of the five**, though not in everything: it gives a little less keeping after someone out of sight (p = 0.03). It gives as much keeping as the real games, and a part of the taking back. What is left of that is significant for neighbors who ever showed the clue (p = 0.017) and not for those who show it now (p = 0.07). A stronger drift would leave less.

The effect on taking back is larger for separate clues (1.72) than for linked ones (1.21). For separate clues, 1.72 or more came in none of the 300 sets with a strong drift among neighbors. For linked clues, 1.21 or more came in 63% of them. That difference itself was not tested, and the two kinds were looked at after the fact.

### How often would games without persuasion pass for it?

If one trusted the world with steady tastes, and called everything in its highest 5% persuasion:

| World without persuasion    | Keep: two or more ever showed it | Take back: another ever showed it |
| --------------------------- | -------------------------------: | --------------------------------: |
| Tastes stay the same        |                               5% |                                5% |
| Neighbors drift, by 1       |                              67% |                               30% |
| Neighbors drift, by 2       |                             100% |                               89% |
| The whole game drifts, by 1 |                              16% |                               35% |
| The whole game drifts, by 2 |                              68% |                              100% |

That is what the earlier version of this page did.

### Are the simulated games like the real ones?

Players are tuned, separately for each world and kind of clues, until the same analysis finds the same in simulated games as in the real ones: speeds, differences between people and clues, and how often clues are kept, rejected, withdrawn, shown again and taken back. What matters is how well liked clues *seem*, in both.

| All clues                                                   |   Real | Tastes stay the same | Neighbors drift, by 2 |
| ----------------------------------------------------------- | -----: | -------------------: | --------------------: |
| Clues shown to someone by a neighbor                        | 73,943 |               79,038 |                75,587 |
| Share of them filed                                         |  65.3% |                67.2% |                 65.6% |
| Share of those kept                                         |  70.9% |                71.0% |                 70.3% |
| Starting clues withdrawn                                    |  4,020 |                4,083 |                 4,078 |
| Kept clues withdrawn                                        |  4,666 |                5,072 |                 4,722 |
| Rejected clues that another neighbor then shows             |  15.2% |                19.3% |                 16.7% |
| Taken back in 100 minutes without it: the least liked fifth |    3.1 |                  3.1 |                   3.0 |
| The second fifth                                            |    4.1 |                  4.2 |                   4.0 |
| The third fifth                                             |    5.4 |                  6.7 |                   6.4 |
| The fourth fifth                                            |   10.6 |                 10.4 |                   9.7 |
| The best liked fifth                                        |   14.5 |                 17.7 |                  14.9 |

Most of it agrees. In simulated games too many rejected clues are shown again by another neighbor, least so if neighbors drift together. So neighbors in the real games seem to share tastes that the other worlds lack.

## With a GPU

Almost all of the time goes to playing 120 games again, 3,200 times, and asking the same questions. `device.py` plays and fits many sets of games at once, with [MLX](https://github.com/ml-explore/mlx). It is off unless you give a batch.

```bash
make speed-detective-game CUDA=1 AGREE=2000                                  # made-up games: is it faster, and are the answers the same?
make study-detective-game CUDA=1 BATCH=16 WORKERS=8 GAMES=/outside/game/...  # the study
```

`CUDA=1` is for an Nvidia GPU on Linux, with a driver of 550.54.14 or later. That installs about 4 GB. Leave it out on a Mac.

**Nobody has run it on a GPU yet**, so how much faster it is remains unknown. All of the results above come from the processor.

- **The games are others than without a GPU**, though as likely. They do not depend on the batch or the number of workers.
- **The rules are the same.** Given the same random numbers, a plain loop written for the test does exactly the same things, to the second. One detail differs from `players.py`: if two neighbors begin to show a clue in the same second, here the one in the lower seat counts as the first.
- **The fits are the same to 1% of a standard error**, in 32 bits. Those that 32 bits may be too few for go to the processor.

## What this means for campaigns

- **Fewer responses to a second exposure do not show that people tire of it.** Those who like it may simply have said yes already.
- **That people follow several friends does not show that the friends persuaded them.** Ask what people do who could not see those friends.
- **To know, choose at random who gets a second exposure**, and compare. The sharing of a coupon in a [country-wide experiment](https://sociologicalscience.com/articles-v12-28-685/) did that.

## Limits

- **Seats were random, and later exposures were not.** Neighbors see the same clues from one another, so their tastes can come to agree without either persuading the other about this clue.
- **These questions were chosen after a first look at the counts**, and the worlds after a review of the first answers. Nothing here was planned in advance, and there are 24 comparisons for each world.
- The sizes of the drifts are made up, and so are the memory of two minutes and that neighbors share half of it.
- People out of sight can matter indirectly, through a neighbor in between.
- People were paid to be right, and had eight minutes. A clue that two others believe is evidence. A post that two friends share may not be.

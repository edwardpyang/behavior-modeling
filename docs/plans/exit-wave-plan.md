# Exit wave: what online surveys can say about a wave through millions of people

**Status:** ⏳ Partially implemented (2026-12-31). Milestone 1 is built, see [the report](../../research/exit_wave/README.md). Whether to go on is open, see "What milestone 1 found".

_Original status: 📋 Not started (2026-12-31). Waits for the faster outbreak code. Milestone 1 does not need it._

## Goal

Simulate a wave of infection through millions of people, pass it through surveys like those of Sichuan in December 2022, and measure what the surveys can and cannot recover: how many were infected, when the wave peaked and how fast it grew.

This is also the first study at the scale of millions. It does **not** estimate how many people in Sichuan were infected.

## Why Sichuan

Sichuan has about 84 million people. Strict controls ended within weeks, few people had been infected before, and a single wave followed. The provincial health agency ran three large online surveys. That is closer to what `Epidemic` can describe than places where rules kept changing.

### Published totals

These are the figures as first planned. Milestone 1 corrected the first row: about 480,000 people answered from December 17 to 19. What its 46.9% counts is not stated.

| Survey                    |         Answers | Tested positive | Symptoms, not tested | Counted as infected by the source |
| ------------------------- | --------------: | --------------: | -------------------: | --------------------------------: |
| First, to December 19     | to be confirmed | to be confirmed |      to be confirmed |                             46.9% |
| Second, December 24 to 25 |         158,506 |           63.5% |            about 28% |        63.5%, positive tests only |
| Third, January 6 to 12    |         138,073 |           57.4% |                17.0% |          74.3%, tests or symptoms |

Sources: a [report of the second survey](https://www.jiemian.com/article/8649845.html) that also gives the first (in Chinese), and a [study of the third](https://pmc.ncbi.nlm.nih.gov/articles/PMC10709916/). In the third, 79,206 people had tested positive and 23,439 had symptoms and no test.

**The three percentages are not one rising series.** The second and third count different things. Counted alike, the share with a positive test *fell* from 63.5% to 57.4%, which should not happen among the same people. Different people answered. Anyone could take part, and children, older people and country people were too few. The health agency itself said that the true share was above 63.5%.

Other published figures, for comparison only:

- Infections in Sichuan grew by 0.37 to 0.43 a day on a logarithmic scale ([Goldberg and others, 2023](https://www.nature.com/articles/s41467-023-39638-4)). This comes from the second survey, so it is not independent of it.
- New symptoms were concentrated from December 12 to 23. Cities peaked between December 8 and 20 (study of the third survey).
- In the third survey 80% of city people and 60% of country people counted as infected. In the second, 65% and 55% had tested positive.

## What scratch runs showed

One wave each among a million made-up people, with a prototype that is not reviewed. Early growth is 0.40 a day in every row. Infections follow each other after 3.3 to 3.7 days on average.

| People                             | Infections per case | Infected in the end | Days above half the peak | Infected on the peak day | Change a day, 5 to 9 days after the peak |
| ---------------------------------- | ------------------: | ------------------: | -----------------------: | -----------------------: | ---------------------------------------: |
| All alike                          |                3.26 |                 96% |                        8 |                    10.2% |                                    −0.39 |
| Contacts often repeat              |                3.19 |                 95% |                        9 |                    10.2% |                                    −0.39 |
| 70% stay home a day after symptoms |                2.91 |                 93% |                        8 |                     9.7% |                                    −0.36 |
| Somewhat uneven activity (CV 0.5)  |                3.26 |                 85% |                        9 |                     8.4% |                                    −0.31 |
| City and country                   |                3.26 |                 80% |                       10 |                     7.0% |                                    −0.20 |
| Very uneven activity (CV 1)        |                3.26 |                 61% |                       10 |                     5.5% |                                    −0.26 |
| Very uneven, and 70% stay home     |                2.91 |                 57% |                        9 |                     5.2% |                                    −0.27 |

**The same early growth can end at 57% or at 96%.** So growth alone does not say how many will be infected, and the total is what separates these worlds.

**The width of the wave hardly separates them.** The fall after the peak does a little, but it also depends on growth: for people who are all alike it is −0.32 if growth is 0.35, and −0.45 if growth is 0.44.

**The totals of the third survey fit almost any answer.** They were compared with true shares on a grid, for people who are somewhat more or less likely to answer if infected, with 50 to 100% of infected people without a test reporting symptoms, and up to 30% of others reporting symptoms from another cause.

| True share infected | Can it give the totals?  | Odds that an infected person answers, against others | Infected people who tested positive |
| ------------------: | ------------------------ | ---------------------------------------------------: | ----------------------------------: |
|                 60% | Yes                      |                                           1.2 to 5.0 |                           65 to 90% |
|                 75% | Yes                      |                                           0.6 to 3.5 |                           63 to 90% |
|                 90% | Yes                      |                                           0.2 to 1.1 |                           63 to 89% |
|                 95% | Yes, if they answer less |                                           0.2 to 0.6 |                           63 to 72% |

So these surveys cannot say which row of the first table is right. A study that claims to find the true share from them would be wrong, however large the simulation.

**Milestone 1 changed this.** The table takes the third survey alone. With the second as well, far fewer shares remain.

## What milestone 1 found

- **The surveys contradict each other unless who answers changed between them.** Infected people were at least 1.6 times as willing to answer in December as in January, compared with others.
- **Both together allow 78% to 90%**, if infected people were at most twice as likely to answer as others, or half as likely. January alone allows 46% to 90%.
- **It rests on one sentence**, on what "28% of the surveyed people" means. A figure on coughs supports the plain reading.
- **The questionnaires were not found.** The sources were read through a tool that summarizes pages.
- **11 deliberate mistakes were made one at a time, and a test caught each.** Simulated surveys, asked person by person, never fell outside the ranges when they kept to the limits.

**What this means for the rest.** A large simulation would not narrow the share infected. What is missing is who answered, and no simulation can supply that. Milestones 2 to 4 are still useful for the other questions: whether growth and the day of the peak survive such surveys better than the total does. Question 1 is answered. Do the rest only if that is of interest in itself, and not to learn more about Sichuan.

## Questions

1. **What range of true shares is compatible with the published totals**, and what would narrow it most: knowing who answers, who gets tested, or how many have symptoms from something else?
1. **What can one survey recover if its weaknesses are known?** Score the share infected, the day of the peak and early growth, in worlds whose truth is known.
1. **Does growth from a survey hold up better than the total?** Who answers changes the level. It may change the curve less, unless it also depends on when people were ill.
1. **When do millions of people matter?** Compare 100,000, 1 and 8 million.
1. **Do cities that start at different times widen the wave** as much as uneven contacts do?

Write down the expected answers before the full run.

## Scope

In: a wave in a constant world, among people in cities and countryside with uneven activity; online surveys with voluntary answers, unequal access to tests, symptoms from other causes, and two definitions of an infection; published totals with their sources.

Out: an estimate for Sichuan or China; changes in behavior during the wave, vaccination, age, and deaths; households and workplaces; infection without symptoms in `Epidemic`, which the survey stage only approximates by people who report none; survey records of single people.

**The controls ended in steps, and people changed what they did.** `Epidemic` keeps chances the same on every day. So the wave starts when controls have ended, with some people already infected, and nothing before that is described.

## Design

```text
research/exit_wave/exit_wave.py            NEW  bounds (built), worlds, surveys, tables
research/exit_wave/test_exit_wave.py       NEW
research/exit_wave/README.md               NEW  report
Makefile, README.md                        MOD  target and summary
docs/plans/exit-wave-plan.md               MOD  status and what changed
```

Nothing is added to `socialsim` at first. If the survey turns out to be useful elsewhere, move it into the library in a change of its own.

- **`Survey(day, answers, odds, tested, symptoms, elsewhere)`**. Draws who answers, without replacement. `odds` is that of an infected person answering against others. `tested` is the share of infected people who know it from a test. `symptoms` is the share of the rest who report symptoms. `elsewhere` is the share of people who were not infected and report symptoms. People answer for the time up to `day`.
- **`SurveyCell(epidemic, survey)`**. A condition with `truth`, `recorded` and `draw`, like `EpidemicCell`, so that the existing `Experiment` scores it.
- **Estimands:** share infected by a day, the day of the peak by symptoms, and early growth. Each result names its own.
- **Estimators:** the share with a positive test; the share with a test or symptoms; the same corrected with known `tested`, `symptoms` and `elsewhere`; weights for city and countryside; growth and peak from reported days of symptoms.
- **Bounds.** For each true share, solve for the survey settings that give the published totals, and list which shares remain under stated limits. This needs no simulation. Use the second and third surveys together, since the share infected cannot fall between them.

**Worlds.** 21 cities of unequal size, each with city and country people and three levels of activity, 126 kinds in all. Start with one growth rate for all, then let cities start up to 12 days apart. Contacts within and between cities are made up. Match early growth in every world, and report infections per case.

**Timing.** Incubation of 3.4 days on average and 3.3 to 3.6 days between infections, from the two studies above. The rest of the course is made up. Vary it.

**Scale.** Use 8 million people as the largest routine case, a tenth of the province. Shares do not depend on size once few people start it. Show that, and do not assume it. Run 84 million once if a machine has the memory: the prototype needs about 100 bytes a person, so about 8 GB.

## Implementation order

Each milestone ends with `make check` and an update of the status above.

|      | Milestone            | Done when                                                                                                                                               |
| ---- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 ✅ | Sources and bounds   | Every published figure is checked against its original, with the question as asked. The bounds are computed. Decide whether the rest is worth doing     |
| 2    | Survey and estimates | Draws match `recorded`. Estimators recover the truth in worlds without the weakness that they ignore, and fail by the expected amount in worlds with it |
| 3    | Worlds at scale      | Results for 100,000, 1 and 8 million agree within simulation error. Time and memory are reported                                                        |
| 4    | Study and report     | The five questions are answered, with simulation error and with failures counted                                                                        |

**Stop after milestone 1** if the originals show that the surveys cannot be described this way, for instance if the questions differ from those above. The bounds are then the result.

## Testing strategy

| What                  | Checked against                                                                              | Why it is independent           |
| --------------------- | -------------------------------------------------------------------------------------------- | ------------------------------- |
| Share infected, alike | The final size equation, `z = 1 − exp(−R z)`                                                 | Textbook formula                |
| Survey draws          | Exact shares from a small population listed person by person                                 | Shares no code with the sampler |
| Bounds                | Simulated surveys from worlds inside and outside the bounds                                  | Uses draws and not the formula  |
| Corrections           | Worlds where the correction is exactly right, and worlds where one input is wrong by a tenth | Known answer in both            |
| Peak and growth       | `GrowthFit` on complete daily counts from the same outbreak                                  | Existing, tested code           |
| Size                  | The same world at three sizes                                                                | Only the size differs           |

Then make deliberate mistakes: odds turned upside down, sampling with replacement, infections after the survey counted, tests given to people who were not infected, and the two definitions swapped. Each must fail a test.

## Risks and Gaps

| Risk                                                     | Resolution                                                                                                                                            |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Readers take a matching world for what happened          | Say beside every table that several worlds match. Never present one best world                                                                        |
| Published figures are misread, or definitions differ     | Milestone 1. The second and third surveys already differ                                                                                              |
| The growth rate comes from the same survey as the totals | Do not call an agreement between them a test. Show results for growth from 0.30 to 0.50                                                               |
| Who answers depends on when a person was ill             | Add odds by time since symptoms as a variation, and report how the peak and growth change                                                             |
| Cities, contacts and activity are made up                | Label them so. Vary each, and keep the order of conclusions only if it survives                                                                       |
| One outbreak of millions has almost no chance in it      | Vary the worlds and the surveys, and not only the seed. Report the survey's own error separately                                                      |
| The daily curve exists only as a chart                   | Do not trace it. Use the published dates, or ask the authors for the data                                                                             |
| Useful data has no license                               | The [code of a national analysis](https://github.com/caijun/ChinaExitWave) holds weekly test results without one. Cite it, and commit nothing from it |
| The faster outbreak code is late                         | Milestones 1 and 2 need at most 100,000 people                                                                                                        |

## What would test the model itself

A place where the true share is known from a random sample of blood tests, and where rules stayed the same. None of the places looked at has both.

| Place               | People          | Known total                                                                                                                                              | What is missing                                |
| ------------------- | --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| Hong Kong, 2022     | 7.4 million     | 45% (41 to 48%), from [5,310 blood samples](https://pmc.ncbi.nlm.nih.gov/articles/PMC9941049), mostly from blood donors                                  | Rules and vaccination changed during the wave  |
| Manaus, 2020        | Over 2 million  | [76%](https://pmc.ncbi.nlm.nih.gov/articles/PMC7857406/), then [47.6%](https://boris.unibe.ch/189487/1/kwad226.pdf) in another analysis of the same data | Agreement on the total                         |
| New York City, 2020 | About 8 million | [About 22%](https://www.nature.com/articles/s41586-020-2912-6)                                                                                           | The wave was cut short by a stay-at-home order |
| Iquitos, Peru, 2020 | About 467,000   | [70% (67 to 73%)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8133769)                                                                                      | Size, and daily records                        |

Hong Kong is the best of these, once `Epidemic` can change chances over time and give people immunity from a vaccine. That is now [planned](hong-kong-plan.md). Manaus would suit a study of blood tests that fade with time, and [its data is public](https://datadryad.org/dataset/doi:10.5061/dryad.c59zw3r5n).

## Assumptions

- Few people had been infected before the wave. Sources describe immunity as very low, and the model takes it as none. Vaccination is ignored.
- Nobody is infected twice within two months.
- People report their days of symptoms correctly. Rounding and false memory are a later variation.

## Review

**First draft.** It asked whether the model, matched to early growth, predicts the share infected in three surveys: 47%, 64% and 74%.

**Review of 2026-12-31.** Reading the definitions showed that these are not one series. Scratch runs then showed that growth of 0.40 a day can end anywhere between 57% and 96%, and that the survey totals fit true shares from 60% to 95%. A good match would have meant nothing. The question became what such surveys can recover, which has a known answer in a simulation. The bounds moved to milestone 1, because they may end the study early.

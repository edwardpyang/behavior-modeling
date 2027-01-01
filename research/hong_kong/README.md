# Can contacts that people reported predict Hong Kong's wave of 2022?

Hong Kong had one large COVID-19 wave in early 2022. People were asked about their contacts before and during it. Other people gave blood, or tested themselves once a week. So the contacts can be used to predict how many were infected, and the prediction can be checked. This page asks first whether such a check could tell anything.

## Result

**It could not. Four different accounts of the wave all pass.** People can be all alike or as uneven as they said, and contacts can stay as before or fall as they said. Each of the four gives a range that contains, or overlaps with, everything that was seen. So the [plan](../../docs/plans/hong-kong-plan.md) stops here, by the rule that was written down before.

**Early growth is the reason.** It can only be read from reported cases, and depends on the days that are used. A small change in it makes a large one in how many are infected.

**A close match is easy to find, and means nothing.** An earlier calculation with one plausible set of inputs gave 46% infected, where antibodies say 45%. With the ranges that the sources allow, the same account gives 19% to 51%.

## Reproduce

```bash
git clone https://github.com/hcchoihk/Social_contact_survey_HK /outside/survey   # this page used commit c472c81
uv run --no-project --with pyreadr python research/hong_kong/export.py /outside/survey /outside/tables
make study-hong-kong SURVEY=/outside/tables   # ten seconds
```

The survey states no license. Keep both folders outside this repository. This page gives totals only.

## The test

| General population  | People asked | Contacts a day (middle 95% if people were chosen again) |
| ------------------- | -----------: | ------------------------------------------------------: |
| January 7 to 24     |          881 |                                        6.0 (5.6 to 6.3) |
| January 25 to Feb 9 |          625 |                                        5.0 (4.7 to 5.4) |
| February 10 to 28   |          195 |                                        4.5 (3.9 to 5.1) |
| March               |          164 |                                        3.7 (3.1 to 4.3) |

People differ in a way that lasts from one day to another: the standard deviation is 0.70 of the average (0.56 to 0.85). Answers from April to July 2022 are not used. In them the spread between people suddenly falls by two thirds, which looks like a change in the survey and not in people.

Each version below is one equation for new infections a day. It is set to match early growth, and the number of cases by February 20. Nothing later is used. Ranges are the middle 95% of 2,000 draws of all inputs together.

| Version                         | Infected by July | Positive on March 7 | Positive on March 22 |
| ------------------------------- | ---------------: | ------------------: | -------------------: |
| **Seen**                        |   **41% to 59%** |   **9.2% to 12.5%** |     **0.7% to 2.0%** |
| All alike, contacts unchanged   |       46% to 79% |         5.0% to 29% |          0.4% to 11% |
| All alike, contacts as reported |       30% to 71% |         2.7% to 23% |         0.5% to 8.3% |
| Uneven, contacts unchanged      |       27% to 57% |         4.1% to 19% |         0.2% to 5.9% |
| Uneven, contacts as reported    |       19% to 51% |         2.2% to 15% |         0.2% to 4.4% |

"Seen" for the share infected is the published 45% (41 to 48%), up to the 59% that the source gives if a quarter of infected people made no antibodies. For the two days it is an interval for about 1,400 tests.

### Would the rules notice a wrong version?

Each row takes one version as true and draws what would then be seen. The columns say how often the rules reject each version.

| True version                    | Alike, unchanged | Alike, as reported | Uneven, unchanged | Uneven, as reported |
| ------------------------------- | ---------------: | -----------------: | ----------------: | ------------------: |
| All alike, contacts unchanged   |               2% |                 5% |               30% |                 66% |
| All alike, contacts as reported |              18% |                 4% |               11% |                 22% |
| Uneven, contacts unchanged      |              40% |                 6% |                2% |                  3% |
| Uneven, contacts as reported    |              73% |                25% |               20% |                  4% |

Only the two extremes are told apart with some success. If either one thing or the other is missing, the rules rarely notice.

### Would better data help?

| If this were known exactly              |  Uneven, as reported | Alike, unchanged |
| --------------------------------------- | -------------------: | ---------------: |
| Nothing more                            |           19% to 51% |       46% to 79% |
| Early growth                            |           24% to 45% |       53% to 74% |
| Time from one infection to the next     |           20% to 48% |       48% to 77% |
| Any other single input                  | 18% to 50%, or wider |       45% to 79% |
| Both growth and time between infections |           26% to 43% |       58% to 70% |

Even with both known, the two extremes lie on either side of what was seen, and both still touch it. Early growth matters most, and it cannot be measured again.

## Inputs that are not from the survey

| Input                                              | Range          | Basis                                                                                                                                     |
| -------------------------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Growth of infections a day, on a logarithmic scale | 0.13 to 0.28   | Reported cases give 0.14, 0.19 and 0.22 for three windows. Published: doubling in 3.1 days, or 0.22                                       |
| Days from one infection to the next                | 2.3 to 3.5     | [Contact tracing](https://wwwnc.cdc.gov/eid/article/28/9/22-0613): 2.7 days between symptoms for BA.2 from 13 pairs, 3.3 for BA.1         |
| Share protected at the start                       | 2% to 20%      | Chosen. The [serosurvey](https://pmc.ncbi.nlm.nih.gov/articles/PMC9941049) gives two vaccine doses 5% to 13% against infection            |
| Share of infections reported by February 20        | 10% to 50%     | Chosen. Published: 25% for laboratory tests over the whole wave                                                                           |
| Days until a test is positive, and for how many    | 1 to 3, 5 to 9 | Chosen around the [surveillance team's](https://www.med.hku.hk/en/news/press/20230103-real-time-community-surveillance-initiative) 7 days |
| Chance that a test finds an infection              | 65% to 85%     | Chosen around the same team's 75%                                                                                                         |

What is compared: [antibodies](https://pmc.ncbi.nlm.nih.gov/articles/PMC9941049), 45%, and [weekly tests of about 10,000 people](https://doi.org/10.1080/22221751.2022.2060137), 10.76% on March 7 and 1.25% on March 22. Cases add up to 53,944 by February 22 in the data used here, and the [government](https://gia.info.gov.hk/general/202203/21/P2022032100446_389626_1_1647847110940.pdf) gave 53,943.

## Limits

- **The sources were read through a tool that summarizes pages.** The survey's numbers were worked out from its data.
- **The check was not blind.** The same results had been seen before the rules were written.
- The adult blood samples are from donors who came by themselves.
- Everyone meets everyone in proportion to activity. There are no households, ages or districts.
- More contacts are taken to mean more risk of catching and of passing on an infection, equally.
- It is a small calculation, and not `socialsim`'s `Epidemic`. Nothing in the library was changed for it.

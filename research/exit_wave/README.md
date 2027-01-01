# How many people did the wave infect? What online surveys can say

In December 2022 China ended its strict COVID-19 controls, and a single wave went through Sichuan, a province of about 84 million people. The provincial health agency asked people online whether they had been infected. The published answers are 47%, 64% and 74%. This page asks which true shares could have produced them.

**This is not an estimate for Sichuan.** The totals are published. The limits on what they leave open are made up, and every range below depends on them.

## Reproduce

```bash
make study-exit-wave   # a second
```

## Result

**The two later surveys cannot both be taken at face value.** Infected people must have been at least 1.6 times as willing to answer in December as in January, compared with others. If symptoms always meant an infection, it is 3.7 times.

**Together they say far more than either alone**, because nobody becomes uninfected. If infected people were at most twice as likely to answer as others, or others twice as likely as they were, January alone allows 46% to 90%. Both surveys allow 78% to 90%.

**All of this rests on one sentence** of the December report, which says that 28% of "the surveyed people" had symptoms and no test. If it meant 28% of those without a positive test, the contradiction disappears, and so does most of the information: 47% to 90%.

## The surveys

| Survey                            |       Answers | Tested positive | Symptoms, not tested | Either |
| --------------------------------- | ------------: | --------------: | -------------------: | -----: |
| First, December 17 to 19          | about 480,000 |      not stated |           not stated |        |
| Second, December 24 to 25 at noon |       158,506 |           63.5% |            about 28% |  91.5% |
| Third, January 6 to 12            |       138,073 |           57.4% |                17.0% |  74.3% |

- **The published percentages are not one series.** The 64% counts positive tests only. The 74% also counts people with symptoms and no test. What the 47% counts is not stated where it was found, so it is not used.
- **Counted alike, both shares fell from December to January.** That cannot happen to the same people, so the people who answered differed.
- **Anyone could answer, and for their family too.** The reports say that answers came mostly from city people who use phones a lot and follow the agency. Children, older people and country people were too few.
- The second survey went on after December 25 and reached more than 230,000 answers. Only the first part has published details.

Sources: [second survey](https://www.jiemian.com/article/8649845.html) and [numbers of answers in the first two](https://www.cn-healthcare.com/articlewm/20230101/content-1492341.html), both in Chinese; [third survey](https://pmc.ncbi.nlm.nih.gov/articles/PMC10709916/), BMC Public Health, 2023. They were read through a tool that summarizes pages, and the main figures agree across several reports. The questionnaires themselves were not found.

## Which true shares fit

Three things are unknown, and each gets a limit:

- **Who answers.** Infected people are at most so many times as likely to answer as others, or others as they are. This may differ between the surveys.
- **Infected people without a positive test.** At least 70% of those who answered had symptoms.
- **Everyone else.** At most 30% of those who answered had symptoms from something else.

Everyone with a positive test counts as infected.

Among the people who **answered**, 88% to 100% were then infected by December 25, and 63% to 82% by January. For **everyone**, by January:

| Infected people are up to ... as likely to answer, or others are | January alone | Both surveys |
| ---------------------------------------------------------------- | ------------: | -----------: |
| Equally                                                          |    63% to 82% | nothing fits |
| 1.25 times                                                       |    58% to 85% | nothing fits |
| 1.5 times                                                        |    54% to 87% |   83% to 87% |
| **Twice**                                                        |    46% to 90% |   78% to 90% |
| 3 times                                                          |    37% to 93% |   71% to 93% |
| 5 times                                                          |    26% to 96% |   59% to 96% |

"Nothing fits" means that the surveys contradict each other under that limit.

**What would narrow it most is knowing who answers.** With the limit at twice, other knowledge changes the range less:

| Known about symptoms                                        | Both surveys |
| ----------------------------------------------------------- | -----------: |
| As above                                                    |   78% to 90% |
| At least 90% of infected people without a test had symptoms |   78% to 87% |
| At most 10% of others had symptoms                          |   83% to 90% |
| Both of these                                               |   83% to 87% |
| Up to 50% of others had symptoms                            |   71% to 90% |

A narrow range is not a good sign here. It appears where the limits are almost too strict for the surveys to agree at all.

## Does the 28% mean what it says?

One more figure supports the plain reading. In the second survey 77% of **all** who answered had a cough. The agency's director gave 86% as the share of cases with a cough, though the report does not say how that was counted. If 91.5% were infected, one would expect 79% to cough, which is close. If only 73.7% were, as in the other reading, about half of the people who were not infected would have needed a cough as well.

## What this does not say

- **No range here is a confidence interval.** The samples are huge, and chance hardly matters. What matters is who answered, and no sample size helps with that.
- The limits are choices. Change them in `Limits` and see what remains.
- A false positive test, a wrong memory, or a family entered twice is not considered.
- The agency's director judged that "over 80%" had been infected. That fits most of the ranges, and it rests on the same surveys.

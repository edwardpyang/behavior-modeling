# Who spreads COVID-19, and who gets tested

People infected with COVID-19 who never have symptoms seem to infect fewer others. But if contacts are tested only when they have symptoms, part of that difference can come from the testing. This study asks how much.

It uses published totals from Zhejiang Province, China, in 2020: 8,999 contacts of 730 patients, where contacts were tested regularly while in quarantine. That is treated as the truth. The question is what the same outbreak would look like if only contacts with symptoms had been tested. That was a real policy: in [Yichang](https://wwwnc.cdc.gov/eid/article/27/9/20-2035_article), contacts without symptoms were not tested.

## Reproduce

```bash
make study-covid-contacts   # a few seconds
```

## Result

| Patient          | Contacts | Infected |      |
| ---------------- | -------: | -------: | ---: |
| Without symptoms |    1,098 |       11 | 1.0% |
| With symptoms    |    7,901 |      316 | 4.0% |

A contact's risk was 3.99 times as high when the patient had symptoms (95% interval 2.20 to 7.26). The difference is significant (p < 0.001).

People infected by a patient without symptoms were also more likely to have none themselves. So testing by symptoms misses more of *their* infections. How much more is uncertain. The source gives a ratio of 0.3, with intervals of 0.1 to 0.9 for mild illness and 0.1 to 0.8 for moderate:

| Ratio               | Infections missed: patient without symptoms | Infections missed: patient with symptoms | Recorded risk ratio | Recorded if the true one were 1 |
| ------------------- | ------------------------------------------: | ---------------------------------------: | ------------------: | ------------------------------: |
| 0.9                 |                                         21% |                                      19% |                4.10 |                            1.03 |
| 0.5                 |                                         36% |                                      18% |                5.12 |                            1.28 |
| **0.3 (published)** |                                     **58%** |                                  **17%** |            **7.80** |                        **1.95** |
| 0.2                 |                                         82% |                                      16% |               18.75 |                            4.70 |

- **Testing by symptoms could double the ratio,** from 4 to 8, at the published 0.3. Within the published interval, it could change almost nothing or far more.
- **It could also create a difference from nothing.** If both kinds of patient infected contacts equally, records would still show a ratio near 2. In 84% of simulated studies of this size it would be significant.
- **Missing infections evenly does no harm here.** If testing missed the same share of infections for everyone, the ratio of risks would stay at 3.99. The damage comes from who is missed.
- **The usual interval hides the problem.** With testing by symptoms it still holds the true 3.99 in 80% of simulated studies, though the typical estimate is about twice that. So few infections are left in one group that the interval is very wide.

**Could this explain the measured 3.99?** Suppose, as the worst case, that Zhejiang had in fact tested by symptoms and there was no true difference. The published ratio would have to be 0.21, not 0.3, to give 3.99. It would only have to be 0.28 to give 2.20, the low end of the interval. Contacts there were tested regularly, so the real effect should be smaller than this worst case.

**Contacts of one patient are not independent.** Some patients infect many people and most infect few. If 25% of contacts' outcomes followed the patient's own fixed tendency, 95% intervals would hold the truth 88% of the time. At 10% it would be 94%. These shares are assumed. The source does not report how much patients varied within each group.

## Limits

- **The counts behind the 0.3 are not published.** It is adjusted for age and other things, and this study applies it as if it were not. It rests on 11 infections from patients without symptoms.
- **The truth is not complete.** The source left out 97 patients whose contacts were not tested, and says that infections without symptoms may have been missed.
- **It is about one setting:** the original virus, strict quarantine and no vaccines.
- The ratio describes contacts of these patients. It does not show that symptoms cause spread. For example, patients without symptoms could have had different kinds of contact. The source's ratios adjusted for such things are similar, 4.0 for mild and 4.3 for moderate illness.
- "Without symptoms" means through at least 90 days of follow-up. People who developed symptoms later count as having them.

## Sources

- Ge Y, Martinez L, Sun S, et al. [COVID-19 Transmission Dynamics Among Close Contacts of Index Patients With COVID-19: A Population-Based Cohort Study in Zhejiang Province, China](https://pmc.ncbi.nlm.nih.gov/articles/PMC8383161). JAMA Internal Medicine 181(10), 2021. Table 2 and the text.
- Yichang's testing policy: [Emerging Infectious Diseases 27(9), 2021](https://wwwnc.cdc.gov/eid/article/27/9/20-2035_article).

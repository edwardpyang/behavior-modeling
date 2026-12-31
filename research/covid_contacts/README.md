# Who spreads COVID-19, and who gets tested

People infected with COVID-19 who never have symptoms seem to infect fewer others. But if contacts are tested only when they have symptoms, part of that difference can come from the testing. This study asks how much.

It uses published totals from Zhejiang Province, China, in 2020: 8,999 exposures of 8,852 contacts to 730 patients, where contacts were tested regularly while in quarantine. An exposure is one contact of one patient. There are more exposures than contacts because some people were contacts of several patients. That is treated as the truth. The question is what the same outbreak would look like if only contacts with symptoms had been tested. That was a real policy: in [Yichang](https://wwwnc.cdc.gov/eid/article/27/9/20-2035_article), contacts without symptoms were not tested.

## Reproduce

```bash
make study-covid-contacts   # a few seconds
```

## Result

| Patient          | Exposures | Infected |      |
| ---------------- | --------: | -------: | ---: |
| Without symptoms |     1,098 |       11 | 1.0% |
| With symptoms    |     7,901 |      316 | 4.0% |

The risk per exposure was 3.99 times as high when the patient had symptoms (95% interval 2.20 to 7.26). The difference is significant (p < 0.001). That treats exposures as independent, and exposures to one patient are not. It would stay significant unless this made the error 2.3 times as large.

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

### Other studies found less

| Study           | Patient without symptoms | Patient with symptoms |               Ratio |
| --------------- | -----------------------: | --------------------: | ------------------: |
| Zhejiang (here) |       1.0% (11 of 1,098) |   4.0% (316 of 7,901) | 3.99 (2.20 to 7.26) |
| Hunan           |         1.7% (15 of 898) |   2.7% (194 of 7,261) | 1.60 (0.95 to 2.69) |
| Ningbo          |          4.1% (6 of 146) |   6.3% (126 of 2,001) | 1.53 (0.69 to 3.42) |

- **Hunan's ratio is significantly lower than Zhejiang's if contacts are independent** (p = 0.024). Contacts of one patient are not, and a modest amount of clustering would remove the significance: p reaches 0.05 if the error of the difference is 1.154 times as large, and 0.051 at 1.16 times. In the simulations below, letting 25% of outcomes follow the patient raises Zhejiang's error more than that, and 10% raises it less. The published counts used here do not say how much clustering there was.
- **Ningbo's ratio is not significantly lower** (p = 0.061), even with independent contacts, and its own interval is wide. Neither Hunan's nor Ningbo's ratio alone is significantly different from 1.
- **So 3.99 may be high.** The table of testing errors above starts from it. The errors multiply whatever the true ratio is, so testing by symptoms would still about double it at the published 0.3.
- **Testing by symptoms does not explain why Hunan is lower.** Hunan tested only contacts with symptoms until February 7, 2020. By the argument above, that should raise its ratio.
- **The studies are not fully comparable.** Ningbo is a city in Zhejiang, so some contacts may be in both. The Zhejiang figures count exposures, and the other two count contacts as their sources do. The studies also differ in who counts as a contact, and in how patients without symptoms were found.

### What the counts leave out

**Exposures to one patient are not independent.** Some patients infect many people and most infect few. If 25% of outcomes followed the patient's own fixed tendency, 95% intervals would hold the truth 89% of the time. At 10% it would be 95%, against 96% for independent exposures. Simulation error is at most ±1 point. Estimates would vary 1.31 times as much at 25% and 1.05 times at 10% (about ±0.04). These shares are assumed. The source does not report how much patients varied within each group.

## Limits

- **The counts behind the 0.3 are not published.** It is adjusted for age and other things, and this study applies it as if it were not. It rests on 11 infections from patients without symptoms.
- **The truth is not complete.** The source left out 97 patients whose contacts were not tested, and says that infections without symptoms may have been missed.
- **It is about one setting:** the original virus, strict quarantine and no vaccines.
- The ratio describes contacts of these patients. It does not show that symptoms cause spread. For example, patients without symptoms could have had different kinds of contact. The source's ratios adjusted for such things are similar, 4.0 for mild and 4.3 for moderate illness.
- "Without symptoms" means through at least 90 days of follow-up. People who developed symptoms later count as having them.

## Sources

- Ge Y, Martinez L, Sun S, et al. [COVID-19 Transmission Dynamics Among Close Contacts of Index Patients With COVID-19: A Population-Based Cohort Study in Zhejiang Province, China](https://pmc.ncbi.nlm.nih.gov/articles/PMC8383161). JAMA Internal Medicine 181(10), 2021. Table 2 and the text.
- Hunan: Hu S, Wang W, Wang Y, et al. [Infectivity, susceptibility, and risk factors associated with SARS-CoV-2 transmission under intensive contact tracing in Hunan, China](https://pmc.ncbi.nlm.nih.gov/articles/PMC7943579). Nature Communications 12, 2021. Table 2.
- Ningbo: Chen Y, Wang AH, Yi B, et al. 宁波市新型冠状病毒肺炎密切接触者感染流行病学特征分析 (Epidemiological characteristics of infection in COVID-19 close contacts in Ningbo city). Chinese Journal of Epidemiology 41(5), 2020. The paper was not opened: counts are from its abstract and a [review](https://www.cebm.net/study/covid-19-epidemiological-characteristics-of-covid-19-close-contacts-in-ningbo-city/).
- Yichang's testing policy: [Emerging Infectious Diseases 27(9), 2021](https://wwwnc.cdc.gov/eid/article/27/9/20-2035_article).

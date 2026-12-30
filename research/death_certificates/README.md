# How wrong labels reverse a comparison of death rates

Death certificates often give the wrong race for American Indian or Alaska Native (AI/AN) people. CDC measured how often, by matching certificates to what the same people had said about themselves in a survey. As recorded, AI/AN mortality is 16% *lower* than White mortality. Corrected, it is 16% *higher*.

This study asks whether `socialsim`, given CDC's corrected rates and measured errors, reproduces the wrong answer that the records give. It uses published totals only.

## Reproduce

```bash
make study-death-certificates   # a few seconds
```

## Result

AI/AN death rate divided by the White one, 2009–2011:

| Ages                  | As recorded (CDC) | Predicted: errors by age | Predicted: one error rate for all ages | Predicted: same errors among the living |
| --------------------- | ----------------: | -----------------------: | -------------------------------------: | --------------------------------------: |
| 0                     |              0.87 |                     0.87 |                                   0.72 |                                    0.97 |
| 1–4                   |              1.11 |                     1.11 |                                   0.85 |                                    1.15 |
| 5–14                  |              1.14 |                     1.13 |                                   0.87 |                                    1.17 |
| 15–24                 |              1.26 |                     1.26 |                                   0.94 |                                    1.26 |
| 25–34                 |              1.21 |                     1.21 |                                   1.04 |                                    1.41 |
| 35–44                 |              1.25 |                     1.25 |                                   1.07 |                                    1.44 |
| 45–54                 |              1.04 |                     1.03 |                                   1.03 |                                    1.40 |
| 55–64                 |              0.94 |                     0.93 |                                   0.89 |                                    1.20 |
| 65–74                 |              0.92 |                     0.91 |                                   0.96 |                                    1.30 |
| 75–84                 |              0.79 |                     0.79 |                                   0.76 |                                    1.03 |
| 85+                   |              0.65 |                     0.65 |                                   0.67 |                                    0.91 |
| **All, age-adjusted** |          **0.84** |                 **0.83** |                               **0.82** |                                **1.11** |

- **Who is mislabeled matters most.** The comparison reverses because labels are wrong for people who died and right for the living, who describe themselves in the census. The same errors in both would only shrink the gap, from 1.16 to 1.11.
- **One error rate gets the total nearly right and the ages wrong.** It would show lower mortality at ages 1–24, where the records show higher.
- **More data makes the wrong answer more certain.** In a made-up state with 50,000 AI/AN residents and 3 million White ones, one year of mislabeled records shows significantly *lower* AI/AN mortality in 89% of simulated datasets, and never significantly higher. With correct labels it is significantly higher in 83%, and never significantly lower.

The age-adjusted figures come from the library's own `Rate`. At CDC's corrected rates it gives 858.9 deaths per 100,000 for AI/AN people, and with the measured errors 621.6. Both are the published figures. Comparing those rates, instead of the odds within ages, changes the 89% above to 92% and the 83% to 82%.

## Is this circular?

Partly. CDC made its corrected rates by multiplying the recorded ones by the same corrections that this study then undoes. Matching the recorded rates by age therefore shows that the library applies errors correctly. It does not show that CDC is right.

Two things are not circular:

- **The last two columns.** Nothing guaranteed that simpler errors would fail, or how.
- **A separate study.** Recorded and White mortality would be equal at a correction of 1.20. CDC's survey match gives 1.40. A match to Indian Health Service patient records, with a different way of knowing who is AI/AN, gives 1.23. That also exceeds 1.20, but only just. It covers 1990–2009, and it misses AI/AN people who never used the service.

## Limits

- Only the net correction is published by age. This study treats it as AI/AN deaths that lost their label, with no White deaths gaining it. That fixes the recorded count correctly, but not which people are in it.
- The White rate is left as recorded. CDC's own corrected ratios by age are up to 0.03 higher, probably because it corrects the White rates slightly too.
- Labels are assumed right for the living.
- The figures describe mortality in 2009–2011. They say nothing about why it differs.

## Sources

- Rates, corrections and error rates: Arias E, Heron M, Hakes JK. [The validity of race and Hispanic-origin reporting on death certificates in the United States: An update](https://stacks.cdc.gov/view/cdc/45533). Vital and Health Statistics 2(172), 2016. Tables 1, 2 and 4.
- Indian Health Service match: Jim MA, et al. [Racial misclassification of American Indians and Alaska Natives by Indian Health Service Contract Health Service Delivery Area](https://pmc.ncbi.nlm.nih.gov/articles/PMC4035863). American Journal of Public Health 104(S3), 2014. Table 1, both kinds of county together.
- Age weights: the 2000 U.S. standard population. The tests check that these weights and the age rates give CDC's published age-adjusted rates.

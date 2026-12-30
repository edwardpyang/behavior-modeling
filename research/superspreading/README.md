# Does incomplete contact tracing hide superspreading?

A few people with COVID-19 infected many others, and most infected nobody. Studies measure this with a number called the **dispersion**. Small values, well below 1, mean superspreading. The number comes from contact tracing, which misses people. This study asks what that does to it.

It starts from published figures for Hong Kong, January to April 2020: 171 traced pairs, and a mean of 0.58 infections per case. No individual records are used.

## Reproduce

```bash
make study-superspreading   # under a minute
```

## Result

### Where the unevenness was

A case that infected anyone infected 1.36 people on average in a family or at work, and 2.89 in social settings. From those averages alone:

| Setting        | Mean infections per case | Dispersion |
| -------------- | -----------------------: | ---------: |
| Family or work |                     0.39 |       1.23 |
| Social         |                     0.19 |      0.037 |

So infections at home and at work were fairly even, and social ones were extremely uneven. Two published figures were not used, and agree. The model gives an overall dispersion of 0.54, against a published 0.45 (0.31 to 0.76). It says that 66% of cases infected nobody, against 68%.

### What tracing does

Three explanations give the same mean and the same dispersion when tracing is complete. The first uses the averages above. The others are made up: some *people* are more infectious everywhere, or both settings are equally uneven. Dispersion as recorded, when every family and work link is found:

| Social links found | Social settings differ | People differ | Both settings alike |
| ------------------ | ---------------------: | ------------: | ------------------: |
| 100%               |                   0.54 |          0.54 |                0.54 |
| 75%                |                   0.65 |          0.54 |                0.51 |
| 50%                |                   0.83 |          0.54 |                0.45 |
| 25%                |                   1.11 |          0.54 |                0.38 |

- **Missing social links can hide superspreading, or change nothing, or exaggerate it.** It depends on why some cases infect more. Hong Kong's averages point to the first column. There, dispersion passes 1 once fewer than 34% of social links are found.
- **Missing cases that infected nobody hides it in every column.** Such cases have no known contacts among the infected, so they are easy to miss. If half are missed, dispersion is above 1 whichever explanation is right. In the first column it passes 1 once fewer than 56% are found.
- **Missing links evenly does much less.** At 50% of all links, dispersion is 0.47 to 0.54. The mean still falls by half.
- **"80% of infections came from 22% of cases" is a poor warning sign.** In the first column that share stays at 22% while dispersion doubles, because the mean falls at the same time.
- **Clusters look smaller.** In the first column, 31% of cases belong to chains of 10 or more. With 25% of social links, only 9% would appear to.

### Would a study notice?

Simulated studies of 295 cases, as in Hong Kong:

- **With complete tracing, the usual 95% intervals are too narrow in the first column.** They hold the true dispersion in 86% of studies. The method assumes that infections per case follow one negative binomial distribution, and the sum of two very different ones does not. In the other two columns it is 95% to 96%.
- **With half of lone cases missed,** they hold it in 19%.

## Limits

- **How much tracing missed is not known.** The shares are assumptions. This shows what each would do, not what happened.
- **The published figures come from tracing too.** They are treated as the truth here. If social links were missed, social settings were even more uneven than this.
- **The settings are assumed independent.** The averages imply that about 104 minus 94, or 10, cases infected people in both settings. Independence would give 6. The truth may lie between the first two columns.
- The interval check above is about this model. It does not show that Hong Kong's interval is wrong.
- Averages by setting come from the preprint. The final paper reports nearly the same overall figures: mean 0.58, dispersion 0.43, 169 pairs.
- There is no time, immunity or limit on contacts in the model.

An [earlier simulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10793487), a preprint, found that household-first tracing hides superspreading. This agrees for the first column, and adds that it need not.

## Sources

- Adam DC, Wu P, Wong JY, et al. Clustering and superspreading potential of SARS-CoV-2 infections in Hong Kong. [Preprint](https://www.researchsquare.com/article/rs-29548/v1), and [Nature Medicine 26, 2020](https://doi.org/10.1038/s41591-020-1092-0).

# Did most Delta infections really happen before symptoms?

A study of the Delta outbreak in Guangdong, China, in May and June 2021 reported that 73.1% of infections happened before the infector had symptoms. Nobody sees the moment of infection. The figure comes from 93 pairs of people, the days on which one could have infected the other, and the days on which each fell ill. This study asks how much those dates can support.

## Reproduce

```bash
make study-presymptomatic PAIRS=/path/outside/this/repository/delta.csv   # about ten minutes
```

The authors publish their pairs in [a repository](https://github.com/XinHKU/Delta-variant) as `dataset/delta.csv`, with no license, so the rows are not here. This page gives totals only. They come from commit `226e97c`, and the file's SHA-256 starts with `93a2b9f7a33b`. Without `PAIRS`, the study runs on a **made-up** outbreak and prints different numbers.

## Result

**Most infections probably did happen before symptoms, but one figure for the whole outbreak hides a change.** Among pairs whose infector fell ill early it was 57%, and among later pairs 93%.

### What the days say, and what assumptions add

| Method                                                 | Share before symptoms (95% interval) | Mean incubation period |
| ------------------------------------------------------ | -----------------------------------: | ---------------------: |
| The days alone, with nothing assumed                   |                           38% to 91% |                        |
| Every infection on the first day of its window         |                     73% (63% to 81%) |               7.2 days |
| Every infection in the middle                          |                     65% (54% to 74%) |               5.9 days |
| Every infection on the last day                        |                     38% (28% to 48%) |               4.5 days |
| Smooth curves over every day in the window (joint fit) |                     78% (69% to 85%) |               5.8 days |
| Published                                              |                     73% (33% to 91%) |               5.8 days |

- **The published interval is about as wide as assuming nothing.** The narrower ones come from their assumptions.
- **The shape of the curve matters little.** Four shapes give 74% to 78%.
- **The rows differ on the day of symptoms itself.** The joint fit divides that day at the moment they begin. The three simple methods count earlier days only.

### 93 pairs are fewer than they look

Pairs infected together are not independent. The data do not say who infected whom, but 12 pairs share the infector's day of symptoms and the same one-day window, and so could be one event. In simulated studies, the usual 95% intervals hold the truth in 96% of studies if every pair is separate, in 85% if two come from each event, and in 70% if four do.

| Pairs are treated as                               | Groups | 95% interval |
| -------------------------------------------------- | -----: | -----------: |
| Separate                                           |     93 |   69% to 85% |
| Grouped by day of symptoms and window              |     54 |   69% to 89% |
| Grouped by the infector's day of symptoms (widest) |     17 |   65% to 95% |

### The share changed during the outbreak

| Infector fell ill | Pairs | Share before symptoms |
| ----------------- | ----: | --------------------: |
| Before day 9      |    44 |                   57% |
| Day 9 or later    |    49 |                   93% |

Day 9 is the median, counted from the first infector. **The difference is significant** (p = 0.008), even if all pairs with the same infector day count as one observation.

The authors saw the same direction: they report that infectiousness peaked at the start of symptoms early in the outbreak, and 1.3 days before them later. One possible reason is that sick people were isolated faster as the outbreak went on, which prevents infections after symptoms. These dates cannot show that. If it is right, 73% or 78% describes *this outbreak under these controls*, and not the virus.

### A prediction that failed

While an outbreak is going on, quick pairs are seen first. That should make the incubation period look too short and the share before symptoms too high. This outbreak ended, so both views exist. Change from day 12, with 40 pairs, to the end, with 93:

|                        |     Found | Expected if the share never changed | Expected if it changed halfway |
| ---------------------- | --------: | ----------------------------------: | -----------------------------: |
| Mean incubation period | +1.5 days |            +1.3 days (+0.6 to +2.1) |       +1.6 days (+0.9 to +2.3) |
| Share before symptoms  | +3 points |              −10 points (−23 to −1) |            +1 point (−7 to +8) |

The incubation period behaved as predicted. The share did not, and it is outside the 95% range. A share that changed accounts for it. That is not an independent check, because the change was measured in the same pairs.

### Which errors in dates could mislead?

If the joint fit is right, this is what unlimited pairs with each error would show. The last column asks the reverse: if the dates had this error and the fit still came out at 78%, what is true? The sizes are assumptions.

| Error                                         | Joint fit finds | Truth behind a fit of 78% |
| --------------------------------------------- | --------------: | ------------------------: |
| Infector's symptoms misremembered by a day    |             76% |                       81% |
| Misremembered by two days                     |             72% |                       97% |
| Contacts traced from 4 days before symptoms   |             75% |                none found |
| Contacts traced from 2 days before            |             59% |                none found |
| 30% of infections near day 0 written as day 0 |             76% |                       80% |
| Reversed pairs dropped                        |             76% |                       83% |
| Reversed pairs turned around                  |             78% |                       79% |
| Outbreak growing 10% a day when analyzed      |             84% |                       71% |
| Outbreak growing 20% a day when analyzed      |             88% |                       63% |

- **Only growth makes the share look too high**, and this outbreak was over. The others hide infections before symptoms, by a little or a lot.
- **No firm limit on tracing fits these pairs.** Seven people were certainly infected more than 4 days before. Tracing may still have missed some early infections, which leave no sign in the data. That would raise the share.
- **The infections on the day of symptoms are probably not careless dates.** 15 pairs are known to be infected on exactly that day, and the curve expects 5. But 12 of the 15 could be one event.

## Limits

- **Windows are taken as right**, and any day in one as equally likely before the curves weigh it. If infections really fell late in their windows, the share would be nearer 38%.
- **Events are guessed from equal dates.** People could share dates by chance, or one event could have several windows.
- The time of infection and the incubation period are assumed independent, and each error is tried alone.
- "None found" means that a search found no times that would give this fit. It is not a proof.
- Splitting the pairs in two is the simplest way to see a change. It was not planned before the failed prediction was seen.
- People who never had symptoms are not in the data. The variant was Delta, and 16 of the 167 cases were fully vaccinated, so do not read a difference from 2020 figures as an error in either.

## Sources

- Kang M, Xin H, Yuan J, et al. Transmission dynamics and epidemiological characteristics of SARS-CoV-2 Delta variant infections in Guangdong, China, May to June 2021. [Eurosurveillance 27, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8915401).

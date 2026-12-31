# Did most Delta infections really happen before symptoms?

A study of the Delta outbreak in Guangdong, China, in May and June 2021 reported that 73.1% of infections happened before the infector had symptoms. Nobody sees the moment of infection. The figure comes from 93 pairs of people, the days on which one could have infected the other, and the days on which each fell ill. This study asks how much those dates can support.

## Reproduce

```bash
make study-presymptomatic PAIRS=/path/outside/this/repository/delta.csv   # about twenty minutes
```

The authors publish their pairs in [a repository](https://github.com/XinHKU/Delta-variant) as `dataset/delta.csv`, with no license, so the rows are not here. This page gives totals only. They come from commit `226e97c`, and the file's SHA-256 starts with `93a2b9f7a33b`. Without `PAIRS`, the study runs on a **made-up** outbreak and prints different numbers.

## Result

**Most infections probably did happen before symptoms, and 73% is less certain than it looks.** The dates alone allow 38% to 91%. Narrower ranges rest on assumptions, and the pairs are not as independent as those assume. There are signs that the share rose during the outbreak, but they are not conclusive.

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
- **The day of symptoms matters more than the shape of the curve.** Four shapes give 74% to 78%. The one with a long early tail fits best, and better than the normal curve used elsewhere on this page (log-likelihood −354 against −364). With no curve at all, 55% of infections fall on earlier days and 33% on the day of symptoms, so the share depends on how that day is divided.
- **The rows differ on the day of symptoms itself.** The joint fit divides that day at the moment they begin. The three simple methods count earlier days only.

### 93 pairs are fewer than they look

Pairs infected together are not independent. The data do not say who infected whom, but 12 pairs share the infector's day of symptoms and the same one-day window, and so could be one event. In simulated studies, the usual 95% intervals hold the truth in 96% of studies if every pair is separate, in 85% if two come from each event, and in 70% if four do.

| Pairs are treated as                               | Groups | 95% interval |
| -------------------------------------------------- | -----: | -----------: |
| Separate                                           |     93 |   69% to 85% |
| Grouped by day of symptoms and window              |     54 |   69% to 89% |
| Grouped by the infector's day of symptoms (widest) |     17 |   65% to 95% |

**Even the widest interval is probably too narrow.** With so few groups, and such unequal ones, resampling misses the truth too often. In 171 simulated outbreaks with group sizes like these, intervals grouped by infector day held the truth about 85% of the time, and those grouped by apparent event about 90%. That check was run once in review and is not part of the script.

### Signs of a change during the outbreak

Later infectors seem to have infected more people before their symptoms. How strong that looks depends on where the pairs are divided. Days count from the first infector's symptoms, and these are all the cuts that leave at least 20 pairs on each side:

| Late pairs start on | Pairs, early and late | Share before symptoms, early and late |     p |
| ------------------- | --------------------: | ------------------------------------: | ----: |
| Day 7               |             21 and 72 |                           60% and 83% |  0.35 |
| Day 8               |             43 and 50 |                           55% and 93% | 0.005 |
| Day 9               |             44 and 49 |                           57% and 93% | 0.008 |
| Day 10              |             61 and 32 |                           76% and 85% |  0.74 |
| Day 11              |             64 and 29 |                           76% and 88% |  0.63 |
| Day 12              |             69 and 24 |                           76% and 90% |  0.58 |

- **The change is not significant once the choice of cut is allowed for** (p = 0.08). Two cuts are significant alone. They rest on 22 pairs whose infectors fell ill on day 7 and 17 on day 9.
- **A trend that needs no cut is mixed.** Infection moves earlier with the infector's day. This is significant for the start of the window (p = 0.005) and the middle (p = 0.02), and not for the end (p = 0.17).
- **The dates are also of different quality.** All 15 pairs with a known infection on day 0 are among those whose infectors fell ill before day 9, and later windows are longer.

So the pairs hint at a change and do not establish it. All p-values shuffle whole days, so pairs with the same infector day count as one observation. Some shuffles had no estimate and are left out, up to 9% of them at day 7.

The authors report a shift in the same direction, with infectiousness peaking at the start of symptoms early in the outbreak and 1.3 days before them later. Their analysis uses the same pairs, so it is not separate evidence. If the change is real, faster isolation could be one reason, because it prevents infections after symptoms. Nothing here tests that.

### A prediction that failed

While an outbreak is going on, quick pairs are seen first. That should make the incubation period look too short and the share before symptoms too high. This outbreak ended, so both views exist. Change from day 12, with 40 pairs, to the end, with 93:

|                        |     Found | Expected if the share never changed | Expected if it changed on day 9 |
| ---------------------- | --------: | ----------------------------------: | ------------------------------: |
| Mean incubation period | +1.5 days |            +1.3 days (+0.6 to +2.1) |        +1.6 days (+0.9 to +2.3) |
| Share before symptoms  | +3 points |              −10 points (−23 to −1) |             +1 point (−7 to +8) |

The incubation period behaved as predicted. The share did not, and it is outside the 95% range. The same holds on days 10 and 14, and not on day 17. A share that changed on day 9 would account for it, but the evidence for that change is weak, and it comes from the same pairs. So the model of one constant share does not describe these dates well, and the reason is not established.

### Which errors in dates could mislead?

If the joint fit is right, this is what unlimited pairs with each error would show. The last column asks the reverse: if the dates had this error and the fit still came out at 78%, what is true? The sizes are assumptions.

| Error                                         | Joint fit finds | Truth behind a fit of 78% |
| --------------------------------------------- | --------------: | ------------------------: |
| Infector's symptoms misremembered by a day    |             76% |                       81% |
| Misremembered by two days                     |             72% |                       97% |
| Contacts traced from 4 days before symptoms   |             75% |                 about 96% |
| Contacts traced from 2 days before            |             59% |             nothing close |
| 30% of infections near day 0 written as day 0 |             76% |                       80% |
| Reversed pairs dropped                        |             76% |                       83% |
| Reversed pairs turned around                  |             78% |                       79% |
| Outbreak growing 10% a day when analyzed      |             84% |                       71% |
| Outbreak growing 20% a day when analyzed      |             88% |                       63% |

- **Of these errors, only growth makes the share look too high**, and this outbreak was over. The others hide infections before symptoms, by a little or a lot.
- **Late tracing could hide a lot.** A limit at 4 days would let a true share of about 96% look much like these pairs. The best match misses the fit by half a standard error, and nearby shares do about as well. But seven people were certainly infected more than 4 days before, so there was no firm limit there. Tracing may still have missed some early infections, which leave no sign in the data. That would raise the share.
- **A limit at 2 days does not fit.** The closest world is off by 5.8 standard errors, and 20 people were certainly infected earlier than that.
- **The infections on the day of symptoms are probably not careless dates.** 15 pairs are known to be infected on exactly that day, and the curve expects 5. But 12 of the 15 could be one event.

## Limits

- **Windows are taken as right**, and any day in one as equally likely before the curves weigh it. If infections really fell late in their windows, the share would be nearer 38%.
- **Events are guessed from equal dates.** People could share dates by chance, or one event could have several windows.
- The time of infection and the incubation period are assumed independent, and each error is tried alone.
- Looking for a change was not planned before the failed prediction was seen. An earlier version of this page reported only the cut at day 9 and called the change significant. A review showed that this depends on the cut.
- People who never had symptoms are not in the data. The variant was Delta, and 16 of the 167 cases were fully vaccinated, so do not read a difference from 2020 figures as an error in either.

## Sources

- Kang M, Xin H, Yuan J, et al. Transmission dynamics and epidemiological characteristics of SARS-CoV-2 Delta variant infections in Guangdong, China, May to June 2021. [Eurosurveillance 27, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8915401).

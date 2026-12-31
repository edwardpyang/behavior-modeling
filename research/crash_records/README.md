# What police records miss about cyclists

Many road injuries never reach police records. If police simply missed most cyclists, the fix would be easy: weight cyclists up. England's hospital records show why that fails.

The Department for Transport matched hospital admissions after road crashes to police records, for 1999 to 2009. This study treats the hospital's counts as the truth and asks what police records would lead someone to conclude. It uses published totals only.

## Reproduce

```bash
make study-crash-records   # a few seconds
```

## Result

Some people are hurt without colliding with anything, such as a cyclist who falls. How many of each group's admissions were matched to a police record depends on the road user *and* the crash:

| Road user    | Matched: no collision | Matched: other crashes | Matched: all |
| ------------ | --------------------: | ---------------------: | -----------: |
| Cyclist      |                    3% |                    43% |          18% |
| Motorcyclist |                   25% |                    52% |          44% |
| Car occupant |                   48% |                    51% |          50% |

So the two sources describe cyclists very differently. This is the share of each group hurt without a collision:

| Road user    | Hospital | Police | Police, weighted by road user |
| ------------ | -------: | -----: | ----------------------------: |
| Cyclist      |      61% |     9% |                            9% |
| Motorcyclist |      32% |    19% |                           19% |
| Car occupant |      12% |    12% |                           12% |

- **The comparison reverses.** In hospital records, a cyclist's odds of having been hurt without a collision are 3.2 times a motorcyclist's. In police records they are 0.45 times. Against car occupants the odds ratio goes from 11.2 to 0.80.
- **The usual correction changes nothing.** Weighting each road user by how often police record them restores the number of cyclists, and leaves the 9% as it was.
- **Neither side's gap alone causes this.** If recording depended only on the road user, or only on the kind of crash, the odds ratio would still be 3.2. The harm comes from the combination. This holds because the comparison is between two road users and two kinds of crash. If motorcyclists and car occupants were pooled, recording that depended only on the road user would move the ratio, though only from 6.6 to 6.9.
- **A share is easier to distort than an odds ratio.** If recording depended only on the kind of crash, these odds ratios would be right and the 61% would still be recorded as 36%.
- **A smaller dataset would still mislead.** In one simulated year for a region with a tenth of England's admissions, police records give a ratio significantly *below* 1 against motorcyclists in 69% of datasets, and never significantly above 1. Hospital records give one significantly above 1 every time.

## Limits

- **Not matched does not mean not reported.** The source says that some matches were missed, about 13% of matched records in its check of 2004. Missed matches spread evenly would not change any odds ratio here. To explain the whole gap, uneven missed matches would have to change the odds ratio by a factor of about 7.
- **The hospital's counts are not the whole truth.** They cover people admitted, not everyone hurt, and they leave out deaths. Hospital staff can also record the kind of crash wrongly.
- "Other crashes" includes those where the hospital did not record what was hit.
- The road user totals and the no-collision counts come from two tables. Their labels for car occupants differ slightly, so trust the motorcyclist comparison more.
- The study reproduces the police counts because it is given the measured recording rates. What it adds is which simpler explanations and corrections would fail.

A newer official match, for [2000 to 2024](https://www.gov.uk/government/statistics/linking-police-and-health-data-on-road-collisions-feasibility-study/linking-police-and-health-data-on-road-collisions-hospital-admissions-data), used different methods and found the same pattern for cyclists: 4% matched with no collision, against 64% when a motor vehicle was involved. It publishes percentages and not counts for these, so this study uses the older one.

## Source

Department for Transport (2012). [Linking Police and Hospital data on Road Accidents in England: 1999 to 2009 results](https://assets.publishing.service.gov.uk/media/673f6a5eb3f0df6d2ebaf0b9/hes-linkage.pdf). Tables B2 and B3.

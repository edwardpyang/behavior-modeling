# Do doctors refer some patients less, or do records only look that way?

Records show that patients in group Y are referred less often than patients in group X. Several different causes would leave the same records. This study builds one world for each and asks which comparisons can tell them apart.

**All data are made up**, and the worlds were tuned to match. They show what could happen, not what does. They say nothing about any real patients, doctors or practices.

## Reproduce

```bash
make study-referrals   # under a minute
```

## Setup

There are 20,000 visits where a referral was worth deciding on, to 320 doctors in 40 practices. Doctors differ in how often they refer. Practices differ in which patients they see.

Three worlds are tuned so that, within practices, the records show the same odds ratio of 0.75 for a referral, group Y against group X:

- **Doctors refer Y less.** Every doctor does, with an odds ratio of 0.73.
- **Y's referrals go unrecorded.** Doctors treat everyone alike, but 16% of group Y's referrals are never entered. Those visits stay in the data as "not referred".
- **Y sees doctors who refer less.** Each doctor treats everyone alike, but group Y more often sees the ones who refer less.

A fourth world has the first one's real gap, but 16% of group X's referrals are never entered.

## Result

Odds ratios that unlimited data would show:

| World                         | True, same doctor | Recorded, same doctor | True, same practice | Recorded, same practice |
| ----------------------------- | ----------------: | --------------------: | ------------------: | ----------------------: |
| No gap                        |              1.00 |                  1.00 |                1.00 |                    1.00 |
| Doctors refer Y less          |              0.73 |                  0.73 |                0.75 |                    0.75 |
| Y's referrals go unrecorded   |              1.00 |                  0.73 |                1.00 |                    0.75 |
| Y sees doctors who refer less |              1.00 |                  1.00 |                0.75 |                    0.75 |
| Real gap, hidden by records   |              0.73 |                  1.00 |                0.75 |                    1.00 |

- **Comparing within practices cannot separate the three causes.** In all 2,000 simulated datasets for each, the gap was statistically significant (p < 0.05).
- **Comparing within doctors exposes one of them.** The gap disappears when patients see different doctors. Both true values are right: they answer different questions.
- **No comparison here separates unequal care from missing entries.** Both show 0.73 within doctors. More data would not help.
- **Finding no gap does not show equal care.** In the last world the real gap was found in only about 5% of datasets, the same rate as chance.

## What would settle it

Checking charts. If missing entries explained the whole gap, about 10% of group Y's "not referred" visits would hold a referral. Checking 28 of those charts at random would find at least one 95% of the time, if a check never misses a referral.

Finding none would be strong evidence against that explanation. Finding some would not prove it: group X's charts need the same check, to see whether entries go missing equally often.

## Limits

- Every visit is assumed to need a decision about referral. If one group's visits needed fewer referrals, that would be a fourth cause.
- The share of referrals that go unrecorded is the same for every doctor. If a real gap were also the same everywhere, the two would differ slightly between doctors who refer often and rarely. Relying on that would mean assuming the answer.
- Each world has one cause. Real records could mix them.

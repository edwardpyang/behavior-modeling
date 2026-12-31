# Do doctors refer some patients less, or do records only look that way?

Records show that patients in group Y are referred less often than patients in group X. Several different causes could leave records that look alike. This study builds one world for each and asks what can tell them apart.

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
- **Neither comparison separates unequal care from missing entries.** Both show 0.73 within doctors. Whether more data would help depends on what else is assumed, as the next section shows.
- **Finding no gap does not show equal care.** In the last world the real gap was found in only about 5% of datasets, the same rate as chance.

## Could more data separate unequal care from missing entries?

**Nearly the same: one entry rate for all doctors.** The two worlds above are close but not equal. The recorded odds ratio within doctors is 0.7259 with unequal care and 0.7288 with missing entries, and expected counts differ by up to 2 visits per doctor. A lost entry lowers the odds more for a doctor who refers often. So if the gap is known to be the same for every doctor, either as an odds ratio or as an entry rate, the better-fitting explanation is probably the right one:

| Visits | Better fit is right: unequal care | Better fit is right: missing entries |
| -----: | --------------------------------: | -----------------------------------: |
| 20,000 |                               89% |                                  89% |
| 31,000 |                               94% |                                  93% |

These are shares of 2,000 simulated datasets (±1.4 points at most), with the same 320 doctors.

**Exactly the same: an entry rate that varies by doctor.** Nothing requires every doctor to enter the same share. Suppose that a doctor who refers a share p of other patients would, under unequal care, refer group Y with an odds ratio of 0.726. Equal care gives exactly the same expected records if that doctor enters this share of group Y's referrals:

```text
0.726 / (1 - p + 0.726 p)
```

Here that is 74% to 94%, higher for doctors who refer more. The two tables of expected records agree to rounding, for every doctor, group and outcome. When visits are independent, as here, whole datasets are then equally likely in both worlds. No analysis of these records, and no number of visits, could separate them.

So the comparison in the first table rests on the assumption that the entry rate is the same for everyone. The records cannot check that.

## What would settle it

Checking charts. If missing entries explained the whole gap, in either of the two ways above, about 10% of group Y's "not referred" visits would hold a referral. Checking 28 of those charts at random would find at least one 95% of the time, if a check never misses a referral.

Finding none would be strong evidence against that explanation. Finding some would not prove it: group X's charts need the same check, to see whether entries go missing equally often.

## Limits

- Every visit is assumed to need a decision about referral. If one group's visits needed fewer referrals, that would be a fourth cause.
- In the main table, the share of referrals that go unrecorded is the same for every doctor. Relying on that to separate the causes would mean assuming part of the answer.
- The exact match is between expected records. It extends to whole datasets because events are independent. If they were not, other features of the records might differ.
- Each world has one cause. Real records could mix them.

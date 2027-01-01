# Hong Kong 2022: contacts that change, immunity, and a test of the model

**Status:** ⏳ Partially implemented (2027-01-01). Milestones 1 to 4 are done. Milestone 5, the test of Hong Kong, will not be run: milestone 1 showed that it cannot tell the versions apart, see [the report](../../research/hong_kong/README.md). Milestones 2 to 4 were built for another reason: to compare what could be done in a made-up epidemic.

_Original status: 📋 Not started (2026-12-31)._

## Goal

Let contacts in an `Epidemic` change from day to day, and let people start with different protection. Then feed the model what was **measured** about contacts in Hong Kong before and during its wave of early 2022, and check whether it predicts how many people were infected and how many tested positive each day.

## Why Hong Kong

About 7.4 million people, hardly any infections before, and one large wave of Omicron BA.2. Unlike the other places looked at in the [exit wave plan](exit-wave-plan.md), both sides of a test exist, and come from different people:

| What                        | Published value                                                                                   | Source                                                                                                                                                                                                                                                      | Used as           |
| --------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| Contacts a day              | 6.2 before the wave, 5.1 during it (January 7 to April 20), people chosen by random phone numbers | [Contact survey](https://pmc.ncbi.nlm.nih.gov/articles/PMC13587307/), [data](https://github.com/hcchoihk/Social_contact_survey_HK) at commit `c472c81`                                                                                                      | Input             |
| Trips with transit cards    | By day, for adults, students and older people                                                     | Same repository                                                                                                                                                                                                                                             | Input, instead    |
| Time between symptoms       | 2.7 days on average for BA.2, from 13 pairs, and 3.3 for BA.1, from 30. Incubation 4.4 days       | [Contact tracing](https://wwwnc.cdc.gov/eid/article/28/9/22-0613)                                                                                                                                                                                           | Input             |
| Reported cases by day       | 1,341,363 from January to July. Doubling in 3.1 days while it grew                                | Same, and [serosurvey](https://pmc.ncbi.nlm.nih.gov/articles/PMC9941049)                                                                                                                                                                                    | Early growth only |
| Protection by vaccines      | Two doses 13% and 5% against infection by type, three doses 48% and 30%, falling within months    | Serosurvey                                                                                                                                                                                                                                                  | Input             |
| **Share infected**          | 45% (41 to 48%) by July, from antibodies. 50% or 59% if 10% or 25% of infected people made none   | Serosurvey, 5,310 samples                                                                                                                                                                                                                                   | **Held out**      |
| **Share positive each day** | 7% (5 to 11%) at the peak in early March; 10.8% on March 7, 1.25% on March 22                     | About 10,000 people tested once a week: [peak](https://academic.oup.com/jid/article/232/3/e476/8152731), [days](https://www.tandfonline.com/doi/full/10.1080/22221751.2022.2060137), [method](https://covid19.sph.hku.hk/covid19-daily-point-prevalence-md) | **Held out**      |

**There is a question here beyond the test.** A published model [fitted to cases](https://academic.oup.com/jid/article/232/3/e476/8152731) needs measures that cut transmission by 67% (52 to 78%). People in the contact survey reported 18% fewer contacts. Both cannot describe the same thing.

**What is weak**

- The adult blood samples are from donors who came by themselves, and not from a random sample. Only 137 samples are from children.
- The daily tests were reported by the participants. Their daily values are shown as a chart, and only a few are in print.
- All sources were read through a tool that summarizes pages. Milestone 1 checks the figures.

## What scratch work showed

### Contacts fell more than the average for the wave says

Worked out from the public answers of the general population. These are totals, and the rows stay out of this repository, because it states no license.

| Period              | People asked | Contacts a day (95% interval) |
| ------------------- | -----------: | ----------------------------: |
| January 7 to 24     |          912 |              6.0 (5.7 to 6.3) |
| January 25 to Feb 9 |          625 |              5.0 (4.7 to 5.4) |
| February 10 to 28   |          204 |              4.5 (3.9 to 5.1) |
| March               |          178 |              3.7 (3.2 to 4.4) |

Trips by adults fell from 0.80 of normal in mid-January to 0.45 in early March. These two measures do not share people.

**People differ a lot, and the difference lasts.** Each person reported two days. From what the two days have in common, the standard deviation between people is 0.67 of the mean in January 7 to February 9, and 0.82 from then to the end of March. The second figure is from 65 people.

**Something changed in the survey in April.** The spread between people falls from a standard deviation of 4 to 6 contacts to 1.7, for April to July, and comes back in August. People do not change like that. Do not use these months, and ask the authors.

### A small calculation with these inputs

Not the library: one equation for new infections each day, with early growth of 0.22 a day, 3.3 days between infections, one in ten protected, and a quarter of infections reported by late February. Unevenness acts on both catching and passing on an infection.

| People                       | Contacts                  | Infected | Positive at the peak | Positive on March 22 |
| ---------------------------- | ------------------------- | -------: | -------------------: | -------------------: |
| All alike                    | As before                 |      76% |                  22% |                 4.7% |
| All alike                    | Fall as in the survey     |      68% |                  18% |                 5.8% |
| Uneven as measured (0.7)     | As before                 |      52% |                  14% |                 2.9% |
| **Uneven as measured (0.7)** | **Fall as in the survey** |  **46%** |              **12%** |             **2.9%** |
| Uneven as measured (0.7)     | Fall as trips did         |      45% |                   9% |                 3.9% |
| *Reported*                   |                           |    *45%* |      *7% (5 to 11%)* |              *1.25%* |

- **Unevenness does most of the work**, and the change in contacts less. The published model with its cut of 67% has three age groups, and people within them are alike.
- **The result moves with the inputs.** Growth from 0.18 to 0.28 gives 39% to 55%. A gap between infections of 2.5 to 4.0 days gives 37% to 51%.
- **The decline after the peak is too slow in every row.** This may be how long tests stay positive, or behavior, or the model.

**This comparison is no longer blind.** These numbers were seen before the plan was written. So a match in the full study is weak evidence. The rules below are fixed now to keep it from becoming weaker.

## What milestone 1 found

- **All four versions pass.** With every input drawn from its range, people who are uneven and change their contacts as reported give 19% to 51% infected. People who are all alike and change nothing give 46% to 79%. Seen: 41% to 59%.
- **The ranges above were too narrow.** Cases grew by 0.14, 0.19 or 0.22 a day, depending on the days used. Early growth alone causes about a third of the width.
- **The good match above was luck.** It came from one set of inputs.
- **Better data would not rescue it.** With growth and the time between infections known exactly, the two extremes still both touch what was seen.
- The rules reject the wrong one of the two extremes in 66% to 73% of tries, and versions that differ in one thing in 3% to 40%.
- **14 deliberate mistakes were made one at a time.** The tests caught 13. One mixed up which version is true, and a test was added for it.

## What milestones 2 to 4 built

- **Protection needed no separate classes.** The plan feared that attempts could not be thinned by protection when contacts persist. They can, with a higher hazard to start from: the one that takes each contact at the chance that a pair has met *without* knowing that no infection happened (`highest_hazard`). It holds for every level of protection.
- **Tables are shared between days** that are followed by the same contacts. One table for each day made a draw about 20 times slower.
- **Two small additions**, because comparing choices needs them: `first_cases` can name people, and `arrivals` infects people from outside on given days.
- **Checks.** Seven settings and six ways of drawing agree with the loop over every contact. Without the new fields, 303 outbreaks were bit for bit the same as in version 0.3.0.
- **17 deliberate mistakes were made one at a time.** The tests caught 15. Two slipped through: people who arrive infected kept an earlier infector, and early growth counted chains through immune people. Each now has a test.
- **Time for 8 million people, 40 kinds, 200 days, one core:** 3 to 7 seconds with or without changing contacts, and 18 to 24 with protection as well. Peak memory 1.2 GiB. One or two draws each.

## Rules for the test

1. Inputs come only from the rows marked "Input", and early growth from cases up to February 20. Nothing is fitted to anything held out.
1. Every input has a range from its source. Draw all of them together, 500 times, and report the middle 95% of the predictions.
1. Four versions are always shown together: people alike or uneven, contacts unchanged or as measured.
1. A version **fails** if the published interval for the share infected, widened to 59% for missing antibodies, lies outside its range. The same holds for the share positive on March 7 and on March 22.
1. A version that passes with a range wider than 30 points has said nothing. Report the width beside every result.
1. Report what fails first. Do not add a mechanism to repair a failure and count that as a prediction.

## Scope

In: a factor by day for all contacts; protection that differs between people and does not change; the study.

Out: protection that fades or is added during the wave, apart from a variation in the study; age groups with their own contacts, until the simple version is done; households and workplaces; infection without symptoms; deaths; the sixth wave; advice on policy.

## Architecture

```text
src/socialsim/epidemic.py                  MOD  factor by day, protection
src/socialsim/case_reports.py              MOD  refuse what `recorded` cannot describe yet
tests/test_epidemic.py                     MOD  loop over every contact with both features
tests/test_case_reports.py                 MOD
research/hong_kong/hong_kong.py            NEW  inputs, four versions, daily tests, tables
research/hong_kong/test_hong_kong.py       NEW
research/hong_kong/README.md               NEW  report
docs/design.md, README.md, AGENTS.md       MOD
Makefile, pyproject.toml                   MOD  target and paths
```

Calls of `Epidemic(...)` outside its own module: 1 in the README, 13 in the spread study and its tests, 40 in other tests. New fields come last, by name only, with a default that changes nothing, so none of them has to change.

## Public interfaces

```python
Epidemic(network, course, first_cases=1, *,
         contacts: Array | None = None,     # [D], multiplies the chance of a fresh contact on each day
         protection: Array | None = None)   # [N], in [0, 1], lowers the chance that a contact infects the person

Epidemic.early(self, day: int = 0) -> Array  # [2, A], if contacts stayed as they are on this day
```

- `contacts` must keep every chance at 1 or below. Refuse it otherwise, and name the pair of groups.
- With `persistence`, a pair that repeats yesterday's contact does so whatever the factor is today. So contacts follow the factor with a delay. Say this in the docstring.
- `protection` acts on every contact. It does not make some people fully immune and others not. For that, give 1 to some people and 0 to others. Protection lowers the chance of being infected, and not of infecting.
- Without these two fields, draws stay bit for bit as they are, and so do the results of the spread study. Manifests of cells with an `Epidemic` change, because they list the fields.

## Design

An outbreak is drawn by letting attempts come to each pair at the rate of its hazard ([fast outbreaks](fast-outbreaks-plan.md)). Today the hazard depends on the days since infection. It will also depend on the date and on the person who is exposed.

- **Factor by day.** Work out the table of hazards anew for each day on which someone is infected, with the factors of the days that follow. The chance of a contact `q` of a pair follows the same recursion, with a chance of a fresh contact that differs by day. The table has one row for each chance and course, so this costs little for up to a few thousand chances.
- **Protection.** The risk of a contact becomes `risk × (1 − protection)`. Where days are independent, draw attempts with the lowest protection in each class, and keep each with the ratio of the person's own hazard on that day to the one used.
- **Protection cannot be thinned when contacts persist.** The proof in the fast outbreaks plan covers a lower chance of contact. A lower risk is different: a protected pair without an infection so far is *more* likely to have met, and to meet again. A check on a grid showed ratios far above 1 once `persistence` is above 0, so dropping attempts would give too few infections, without an error. Then make protection part of a person's kind, and let a class hold one value of it. With `persistence` 0 the days are independent, and the ratio is safe.
- **The factor can be thinned.** A higher chance of a fresh contact on every day gives a higher chance of meeting on every day, by the same proof.
- **Early growth.** `early(day)` holds contacts at the level of one day, and weighs people by protection. `EpidemicCell.recorded` uses a constant recursion, so it must refuse a factor that changes, with a clear message, until someone needs it.

### The study

- **People:** 7.4 million, in 20 to 40 levels of activity with the measured spread. Groups by age only as a later variation.
- **Contacts:** the survey by period, or trips by week, each with its own uncertainty.
- **Start:** a few hundred infected people in mid-January. The number is set so that the infections up to February 20 fit the reported cases, with 10% to 50% of cases reported. This is the one thing that is adjusted, and it changes the date of the peak more than the size.
- **Daily tests:** about 1,400 people a day, positive for 5 to 9 days, found with a chance of 75%. The study builds this itself from the days of infection.
- **Cost:** one outbreak of 8 million with 40 kinds takes about 6 seconds, so 500 draws of four versions are about 3.5 hours on one core. Use 1 million people, and show with 20 draws that 7.4 million give the same shares.

## Implementation order

Each milestone ends with `make check` and an update of the status above.

|      | Milestone                 | Done when                                                                                                                                                                              |
| ---- | ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 ✅ | Inputs                    | Every figure above is checked against its original. Periods, unevenness and growth are worked out by a script that reads the public data from outside the repository. Ranges are fixed |
| 2 ✅ | Contacts that change      | Draws match a loop over every contact, with persistence and isolation. Without the factor, draws are identical bit for bit                                                             |
| 3 ✅ | Protection                | The same, alone and together with the factor, and with persistence                                                                                                                     |
| 4 ✅ | Early growth and the docs | `early(day)` matches closed forms and simulated growth. What `recorded` refuses is tested                                                                                              |
| 5    | The test                  | All four versions are run under the rules, and the report opens with what failed                                                                                                       |

**Stop after milestone 1** if the ranges of the inputs are so wide that every version passes. Use the small equation above to find out, before changing the library.

## Testing strategy

| What                      | Checked against                                                                             | Why it is independent             |
| ------------------------- | ------------------------------------------------------------------------------------------- | --------------------------------- |
| Factor and protection     | The loop over every contact in `tests/test_epidemic.py`, with both added there              | Shares no code with the draws     |
| Factor of 1, protection 0 | Fixed draws from before                                                                     | Exact                             |
| Factor of 0 from a day on | Nobody is infected after that day, without persistence                                      | Known limit                       |
| Full protection for some  | The same outbreak in a population without them, for the chances that matter                 | Different population, same answer |
| Equal protection for all  | A lower `risk`                                                                              | Existing path                     |
| Final size                | The equation for uneven contacts, solved by itself                                          | Textbook                          |
| The ratio never above 1   | A grid of chances, persistence and factors; for protection only without persistence         | Direct                            |
| Study                     | The small equation above, for the same inputs                                               | Another method                    |
| The rules                 | A made-up Hong Kong whose truth is known: the true version passes in about 95% of 200 tries | Known answer                      |

Then make deliberate mistakes: the factor of the day of infection used instead of the day of contact; the factor shifted by a day; protection applied to the infector; protection applied twice; the lowest and highest protection swapped; attempts kept without the ratio. Each must fail a test.

## Risks and Gaps

| Risk                                                           | Resolution                                                                                                                     |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| A match is taken as proof                                      | The comparison is not blind, and several versions may pass. Say so in the first paragraph of the report                        |
| Several mechanisms give the same share                         | Known: unevenness and fewer contacts both lower it. Report the four versions together, and the share positive by day as well   |
| Unevenness in reported contacts is not unevenness in spreading | Contacts are not all alike. Vary the spread from 0.4 to 0.9, and state that the risk of a contact is taken as equal            |
| Two reported days say little about what lasts                  | Part of the difference may come from weekday and weekend. Work it out from pairs of like days where possible                   |
| Few people were asked in February and March                    | Use the intervals. Compare with trips, which cover everyone with a card                                                        |
| Households are missing                                         | Infections at home hardly fall when people stay in. State it. The plan for households comes after this one                     |
| Testing positive for longer or shorter than assumed            | Vary it. It decides the decline, which is where the small calculation already fails                                            |
| Early growth is taken from cases while testing was changing    | Rapid tests counted from February 26. Use cases up to February 20 only, and vary growth from 0.18 to 0.28                      |
| The source data has no license                                 | Read it from outside the repository, and publish totals with the commit. Commit nothing from it                                |
| The hazards by date make draws slow with many chances          | Time it with 2,000 chances. Fall back to thinning with the highest factor, which is safe because a higher chance of contact is |

## Assumptions

- Nobody had been infected before, and nobody twice within the wave.
- Protection from vaccines is small and is taken as constant. Third doses given in February and March are a variation.
- People who were infected but not reported behave like the others. Isolation is a variation.
- Contacts are as likely between any two people as their activity says.

## Review

**First draft.** It fitted the change in contacts to the reported cases and then compared the share infected. That is circular, because the cases already contain the infections.

**Review of 2026-12-31.** Changes in contacts now come from people who were asked about them. The small calculation showed that unevenness matters more than that change, so its measurement became an input with a range. It also showed a good match for some inputs, and that these results had been seen, so the rules were written down. The first idea for protection was to thin by it in all cases. The older proof does not cover that, and a check showed that it is wrong when contacts persist.

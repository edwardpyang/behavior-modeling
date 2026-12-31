# Spread: an infection moving through a population

**Status:** ✅ Completed (2026-12-31). All five milestones are built. What changed and what was found is under "What changed while building".

_Original status: 📋 Not started (2026-12-31). Reviewed twice._ The figures below come from scratch simulations of made-up people. Builds on `Network` from [contact networks](contact-networks-plan.md).

## Goal

Say how long an infection takes to spread through a known population, with a range and not one number. Then ask how well the usual figures, daily growth and infections per case, can be read from late and incomplete case reports.

## Scope

In: people who meet as in `Network`, including pairs that repeat and pairs that differ for good; an infection whose course follows symptoms, as in the [timing work](timing-plan.md); people who stop meeting others after symptoms; people who run out; daily case reports that are few, late or cut off; estimates of growth and infections per case.

Out: forecasts of a real outbreak; a real population; births, deaths, lost immunity, vaccines and variants; infection without symptoms; behavior that reacts to the outbreak; absences; households and other overlapping circles of contacts; changes over time in risk or isolation; Rust and [sparse networks](https://github.com/edwardpyang/behavior-modeling/pull/4), which this does not need.

**Why no forecasts.** With 2,000 people and 30% of cases reported, 10% of people were infected a median of 2 days after the 20th report. There is little left to forecast by the time a curve can be fitted. A larger population leaves more time, and that would be a study of its own.

## What the scratch simulations showed

Unless a table says otherwise, all use 2,000 people, about 10 contacts a day, a mean incubation period of 5.8 days, infectiousness that peaks a day before symptoms (sd 2.2 days), and enough risk for each case to infect 1.71 others at first. Pairs do not repeat unless stated.

**How long it takes is mostly chance when few people start it.** Days until 10% have been infected:

| People infected at the start | Dies out | Median days | Middle 95% |
| ---------------------------: | -------: | ----------: | ---------: |
|                            1 |      29% |          44 |   29 to 69 |
|                            3 |       3% |          35 |   24 to 61 |
|                           10 |       0% |          23 |   18 to 31 |

**Meeting the same people matters when contacts are few.** The risk per contact is the same within each pair of rows:

| Contacts a day            | Infections per case | Doubling time | Infected in the end |
| ------------------------- | ------------------: | ------------: | ------------------: |
| 10, new people each day   |                1.71 |      6.4 days |                 70% |
| 10, the same 10 every day |                1.59 |      7.4 days |                 64% |
| 4, new people each day    |                1.71 |      6.4 days |                 70% |
| 4, the same 4 every day   |                1.43 |      9.5 days |                 53% |

**What is held equal decides the answer.** With 4 daily contacts and the risk raised until growth is equal, the same people every day give 67% infected and not 53%. A comparison must say whether contacts and risk are equal, or growth.

**Reports mislead in ways that more data does not fix.** The true growth is 10.8% a day on the log scale. Means over 60 to 400 simulated outbreaks:

| Records                                               | 2,000 people | 100,000 people |
| ----------------------------------------------------- | -----------: | -------------: |
| Every infection, 21 days                              |        0.085 |          0.107 |
| 30% reported, by day of report                        |        0.075 |          0.105 |
| Share reported rises from 10% to 40%                  |        0.095 |          0.129 |
| Last 14 days by day of symptoms, as known at the time |       −0.030 |         −0.007 |

- **Reporting a constant share does no harm** beyond wider intervals.
- **Small populations run out of people**, so growth looks about 20% too slow.
- **Recent days look like a decline** in an outbreak that doubles every 6.4 days, because late reports are missing.

**Isolation changes when infections happen.** Here infectiousness peaks 1.7 days before symptoms, as in the Guangdong fit. If 90% of people stop meeting others on the day of symptoms, infections fall to 69% and the share before symptoms rises from 65% to 95%. The Guangdong pairs hinted at a rise from 57% to 93%. This shows that isolation could do that. It does not show that it did.

## Model

Time runs in days. Someone infected on day `d` can infect others from day `d + 1`.

1. **Course.** Symptoms start `o` days after infection, from a gamma incubation period and a random time of day, as in `Pairs`. On a day `x` days after symptoms start, one contact infects with chance `risk * exp(-((x - peak) / sd)² / 2)`. With chance `isolated`, a person meets nobody from `isolation_delay` days after symptoms.
1. **Contacts.** Two people meet as in `Network`: a chance for their groups, activity weights and persistence.
1. **Infection.** A susceptible person is infected on the first day on which any contact infects them, and never again.

**Only pairs with an infected person matter.** Pairs in a `Network` are independent of each other. So when a person is infected, the day on which they would first infect each other person can be drawn at once, from its exact distribution. Everyone's day of infection is the earliest of these. No other contact has to be drawn. Scratch simulations gave the same epidemics as drawing every contact of every day, for 5,000 outbreaks in each of three settings. An outbreak among 2,000 people took about 20 ms.

**The first day of infection within a pair.** Keep two numbers for each pair: the chance that they met today and that nobody has been infected yet, and the chance that they did not meet and nobody has been infected yet. Each day applies the transition of `Network` and then removes the infected part. This accounts for repeated contacts exactly. Pairs start at the chance of a fresh contact, which is right on every day because everyone is always present.

**Early growth is exact as well.** Let `K[i, j, a]` be the expected infections of `j` by `i`, `a` days after `i` was infected, while nearly everyone is susceptible. Growth `r` makes the largest eigenvalue of `Σ K[a] exp(-r a)` equal to 1, and its eigenvector says who the new cases are. Averaging over them gives `k[a]`, infections by one typical case, with `Σ k[a] exp(-r a) = 1` and `Σ k[a]` infections per case. The rate is right for a population so large that nobody meets an infected person twice by different routes. The scratch simulations approached it as the population grew.

## Architecture

```text
src/socialsim/epidemic.py            NEW  Course, Epidemic, EpidemicDraw, days_to_reach
src/socialsim/case_reports.py        NEW  Reports, EpidemicCell
src/socialsim/growth.py              NEW  DailyGrowth, EarlyInfections, GrowthFit, InfectionsFit
src/socialsim/__init__.py            MOD  exports
tests/test_epidemic.py               NEW
tests/test_case_reports.py           NEW
tests/test_growth.py                 NEW
research/spread/spread.py            NEW  the study
research/spread/test_spread_study.py NEW
research/spread/README.md            NEW
README.md, docs/design.md, AGENTS.md MOD
Makefile, pyproject.toml             MOD  study target and test path
```

No existing signature changes. The runner already accepts any `Condition`, and an estimand may already set `needs_method`. `Outbreak` stays as it is: it counts infections per case and has no time or network.

## Public interfaces

```python
@dataclass(frozen=True)
class Course:
    incubation_mean: float
    incubation_shape: float
    peak: float                      # most infectious day, after symptoms start; often negative
    sd: float                        # days
    risk: float                      # chance that one contact on that day infects
    isolated: float = 0.0
    isolation_delay: int = 0

@dataclass(frozen=True)
class Epidemic:
    network: Network                 # everyone present every day; its days limit the epidemic
    course: Course
    first_cases: int = 1             # chosen at random in every draw, infected on day 0
    def early(self) -> Array         # k, [2, A]: before and after symptoms, by days since infection
    def draw(self, generator: Generator) -> EpidemicDraw

class EpidemicDraw(NamedTuple):      # each [N]; NEVER = -1
    infected: Array                  # day
    symptoms: Array                  # day
    infector: Array                  # person

def days_to_reach(draw: EpidemicDraw, share: float) -> float   # NaN if never

@dataclass(frozen=True)
class Reports:
    share: ArrayLike = 1.0           # scalar or [D], by day of report
    delay: ArrayLike = (1.0,)        # chances of 0, 1, 2, ... days from symptoms to report
    dated: Dated = Dated.REPORT      # or Dated.SYMPTOMS
    until: int | None = None         # cases reported when the records are read; default: at the end

@dataclass(frozen=True)
class EpidemicCell:                  # a Condition
    epidemic: Epidemic
    reports: Reports = Reports()
    # truth() -> [2, A]; recorded() and draw() -> [D], NaN for days not known yet

DailyGrowth(); EarlyInfections()     # estimands on the log scale, both with needs_method
GrowthFit(start: int = 10, days: int = 21, latest: bool = False)
InfectionsFit(growth: GrowthFit, interval: tuple[float, ...])
```

- `DailyGrowth` is the factor by which new cases grow each day, `exp(r)`. A factor is positive, so the log scale of the library fits, and falling outbreaks need no special case.
- `GrowthFit` fits a straight line to log counts by quasi-Poisson regression, over `days` days from the one on which reports reach `start`, or over the last `days` known days. It is a frozen dataclass and not a closure, so it crosses processes and appears in the manifest.
- `InfectionsFit` turns growth into infections per case with an **assumed** distribution of days between infections. That assumption is an argument, because records of cases cannot supply it.
- `recorded()` holds the expected reports of an outbreak that starts with typical cases and never runs out of people, by a linear recursion on `k`. Truth against `recorded` is then the effect of reporting alone. What remains between `recorded` and the average estimate comes from people running out, from chance, and from outbreaks that died out and give no estimate. The docstring must say so, because in other cells `recorded` covers the whole difference.

## Implementation order

Each milestone ends with `make check` and an update of the status above.

|      | Milestone                        | Done when                                                                                                    |
| ---- | -------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 1 ✅ | One pair, and whole epidemics    | Draws match a separate simulation that draws every contact on every day, for all settings alone and together |
| 2 ✅ | Early growth                     | It matches closed forms, and simulations in a population large enough not to run out                         |
| 3 ✅ | Reports, the cell and estimators | Average reports match `recorded` before people run out; every rate above is reproduced in pattern            |
| 4 ✅ | The study                        | It answers the four questions below with ranges, and every table says what was held equal                    |
| 5 ✅ | Documentation                    | README example runs; design notes, limits and invariants are written; earlier results are identical          |

Milestones 1 and 2 already answer "how long does it take". They can be released alone if the rest is delayed.

### The study

1. **How long until 10% and 50% are infected?** By number of first cases, contacts per day and risk. Report the share that dies out beside every median, and never hide it in the average.
1. **What does meeting the same people change?** Compare new contacts, contacts that repeat yesterday (`persistence`) and pairs that differ for good, once with equal contacts and risk and once with equal growth. The [Copenhagen comparison](../../research/contact_networks/README.md) credited lasting pairs and not persistence, so do not show persistence alone.
1. **What does isolation change?** Its share and delay, on time, final size and the share of infections before symptoms.
1. **What do reports say about growth?** The table above, with coverage of the usual interval.

Use the incubation period and timing fitted to published pairs from Guangdong in [the timing study](../../research/presymptomatic/README.md), with its source. Contacts, risk, reporting and population are made up. Say so beside every table, and vary each of them, because the answer depends on all four.

### What changed while building

- **The first formula for early growth was wrong for lasting pairs.** It counted infections between people, and so let a case infect the person who infected it. With the same contacts every day, four on average, it gave 1.78 infections per case. The study showed the contradiction: those outbreaks were smaller, not larger. The formula now counts over pairs of infector and case, gives 1.35, and is tested against simulated lasting pairs. The figures for scattered contacts did not change.
- **People are drawn by kind where there are few kinds**, so 200,000 people take under a second. The first version took minutes.
- **`Network.chance` is public.** The epidemic needs the chance of a contact between two given people, and the formula stays in one place.
- **`EarlyInfections` has no default estimator.** Any default would hide an assumption about the time between infections.
- **The study compares 400 people** where pairs differ, and 2,000 elsewhere, to keep the cost down.
- **At equal growth, meeting the same people gives larger epidemics**, as the preprint reports. The scratch result and the first version of the study said slightly smaller, because friendships were drawn at random and some people had many more than others.

12 deliberate mistakes were made one at a time. The tests caught 11. The one that survived kept the first infector found instead of the earliest, and a crowded setting was added that catches it.

### Review after building

An independent review found no error in the model, `early`, the reports or the fits. It found that the first study compared lasting pairs with uneven numbers of friends against a crowd in which everyone was alike, and so changed two things at once. With equal numbers of friends the conclusion turned around. It also found that moving the peak of infectiousness changed infections per case as well, that one random set of friendships was too few, and that seven deliberate mistakes passed the tests. All were corrected, and each of the seven is now caught.

### Second review after building

A review by the repository owner found seven faults. All were reproduced and corrected.

- **`early` could run forever.** With two separate couples, rounding left 1.8e-16 infections per case where the answer is 0, and the search for the rate at which cases fall went to minus infinity. Contacts without a loop now give exactly 0, and the search ends after 20 doublings with an error. In 700 random networks of separate parts none hung, and each grew as fast as its fastest part.
- **Uneven friendships still differed in two ways.** The ten sets averaged between 3.86 and 4.16 friends, so some had chance meetings and others more contacts. Every set now averages exactly 4.
- **The interval "twice as long" was 1.9 times as long.** Splitting each day in two moves the average by half a day too little.
- **The simulation error did not match its estimate.** The estimate counted every outbreak that took off equally, the error counted every set of friendships equally, and sets without one were left out. Both now come from one ratio over all sets.
- **`GrowthFit` closed up gaps**, so days that were not in a row were fitted as if they were. A missing day is now refused.
- **Reports are 3.0 days late on average**, and not 2.8.
- **Rows of the reporting table had their own outbreaks**, although the text said that they shared cases. Now they do.

Each correction was then undone on purpose, 12 ways in all. The tests caught 11. The one that survived gave outbreaks among the same friends separate weight in the error, and a check was added that catches it.

## Testing strategy

| What                       | Checked against                                                                                                          | Why it is independent                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------- |
| First infection in a pair  | Every history of contact and infection over four days, added up by hand                                                  | Uses no recursion                                 |
| Whole epidemics            | A day-by-day loop over `Network.draw`, in the tests only                                                                 | Shares no code with the shortcut                  |
| Final size                 | The Reed-Frost chain for four people who are infectious on one day and always meet. Timing cannot change who is infected | A textbook recursion                              |
| `early`, new contacts      | Contacts times risk, summed over the course, as contacts per pair go to 0                                                | Closed form                                       |
| `early`, the same contacts | `n(1 - Π(1 - b))` with contacts that never change                                                                        | Closed form                                       |
| `early`, two groups        | Eigenvalues of a 2 × 2 matrix by hand; and the same people listed one by one instead of by group                         | Different path through the code                   |
| Growth                     | Simulated outbreaks among 100,000 people, within simulation error                                                        | Uses the draws and not `early`                    |
| Isolation at once          | No infection after symptoms; and nothing changes when `isolated` is 0                                                    | Known limits                                      |
| Reports                    | Average draws against `recorded`, before 1% of people are infected                                                       | Draws are simulated and `recorded` is a recursion |
| Constant reporting         | Growth in `recorded` does not depend on `share`                                                                          | Known result                                      |
| `GrowthFit`                | `statsmodels`' quasi-Poisson fit                                                                                         | Another library                                   |
| Workers, streams, manifest | Same results for one and two workers; earlier studies unchanged                                                          | Existing checks                                   |

Before finishing, put deliberate mistakes into the pair recursion, the first infectious day, the isolation delay, the eigenvector average, the cut at `until` and the window, and confirm that a test fails for each.

## Risks and Gaps

| Risk                                                                                          | Resolution                                                                                                                                                                                 |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| The shortcut is wrong when pairs depend on each other                                         | They never do in `Network`. State it as an invariant in `AGENTS.md`: a network with limits on contacts, or shared events, needs the day-by-day path.                                       |
| Two worlds give the same case counts                                                          | They do. With growth of 10% a day, infections per case are 1.49 if infections are 4.2 days apart on average, and 2.14 if 8.4. Contacts and risk trade off too. Show it; claim growth only. |
| "Days to 10%" of the average outbreak is not the average of days to 10%                       | `days_to_reach` works on one draw. Never compute it from an average curve.                                                                                                                 |
| Outbreaks that take off grew fast by luck                                                     | Report the share that did not take off. Check growth estimates with one first case as well as ten.                                                                                         |
| Intervals treat days as independent                                                           | Coverage was 48% with 2,000 people and 88% with 100,000 for complete records. Report it and do not repair it here.                                                                         |
| `recorded` is misread as the average record                                                   | Name what it leaves out in the docstring, the summary table's note and the README.                                                                                                         |
| People in `Network` have no overlapping circles, so friends of friends do not meet more often | State it. Published work finds that overlap slows spread further, so times here are too short for such populations.                                                                        |
| Many distinct people make `early` slow or large                                               | Combine people with the same group and activity. Otherwise add up the discounted recursion without keeping ages. Allow 2,000 distinct people; refuse more with a clear message.            |
| Pairs that differ for good need one group per person                                          | `Network` allows it. Do not call `Network.expected` or `NetworkCell` on it, because both would keep a count for each pair and day.                                                         |
| A course longer than the table                                                                | Choose its length so that less than 1e-9 of infectiousness is lost. Refuse courses over 200 days.                                                                                          |
| `risk` near 1, or a pair that always meets                                                    | Test both ends. Chances stay in [0, 1] by construction.                                                                                                                                    |
| The numbers are read as facts about COVID-19                                                  | Only the timing is from data, from one outbreak of one variant. Label the rest as made up in code, tables and text.                                                                        |
| Cost                                                                                          | Budget: 10 minutes for the study with two workers. Per outbreak of 2,000: 20 ms with few groups and about 1.3 s if everyone is distinct. Use fewer repetitions there, and say so.          |
| PR #3 changes before it is merged                                                             | Only `Network` is used, through its fields. Rebase before milestone 1.                                                                                                                     |

## Assumptions

- Infectiousness follows symptoms, and not the time since infection alone. The [timing study](../../research/presymptomatic/README.md) fits infections to symptoms in one outbreak and cannot test this. It also describes infections that happened, which depend on contacts and isolation. Using its curve for infectiousness is therefore an approximation. The study varies `peak` and `sd`.
- Repeated contacts lower infections per case, most when contacts and risk are low: [Smieszek and others, 2009](https://doi.org/10.1186/1742-4682-6-11).
- At equal growth, frequent contacts can instead give *larger* epidemics: [a 2025 preprint](https://arxiv.org/abs/2507.10257). The scratch result here went slightly the other way, 67% against 70%, with another contact model. Treat this as open and report what the study finds.
- Infections seen in an outbreak come sooner than infectiousness alone suggests, because the same people are met again and people run out: [Park and others, 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7328397).

## Review

**First review.** Three designs were dropped. Drawing every contact of every day works and wastes almost all of it. A truth from simulation would have its own error and a cost in every experiment, and the exact early rate has neither. Scoring "days to 10%" in the runner would compare each outbreak with an average that no outbreak follows, so it is a description of draws and not an estimand.

**Second review.** Checking the theory against simulations showed growth 20% too low in 2,000 people. The gap closed as the population grew, so it is real and not an error in the formula. That led to separating people running out from reporting in `recorded`. The Copenhagen result added pairs that differ for good. Absences and changes over time were moved out, because early growth is not one number when chances change from day to day.

# Transmission: events that cause other events

**Status:** ✅ Completed (2026-12-30). All five milestones are built. Results and corrections are at the end.

_Original status: 📋 Not started (2026-12-30). Reviewed twice. The feasibility checks below were run in a scratch script._

## Goal

Let the library ask what incomplete contact tracing does to two common estimates: how many people each case infects on average (`R`), and how uneven that is (`k`; small means that a few cases cause most spread). COVID-19 is the first study.

## Scope

In: secondary cases per case, by setting; tracing that misses some settings or some cases more than others; estimates of `R`, `k` and the share of cases behind 80% of spread; whole chains of transmission; one study from published COVID-19 figures.

Out: networks of who knows whom, timing and serial intervals, depletion of susceptible people, interventions, vaccines and variants, forecasting, and any person-level data in this repository.

**Why no network.** The question is about counts of infections per case. A network matters when limits on a person's contacts, or overlap between them, change the answer. Add one when a study shows that they do.

## Architecture

```text
src/socialsim/
├── outbreak.py      NEW: Outbreak, Tracing, OutbreakCell
├── spread.py        NEW: Reproduction, Dispersion, TopShare, and their estimators
├── experiment.py    MOD: run anything that can draw records and state its truth
└── __init__.py      MOD
tests/test_outbreak.py, tests/test_spread.py   NEW
research/superspreading/                       NEW
README.md, docs/design.md, AGENTS.md           MOD
```

## Model

Each case infects a negative binomial number of people in each setting, with mean `R_j` and dispersion `k_j`. Settings are independent of each other. `Tracing` then loses information in this order:

1. **Links.** Each infection in setting `j` is traced with probability `q_j`.
1. **Cases.** A case with `n` traced infections is in the data with probability `d(n)`. This covers lone cases that are never linked to anyone.

The truth and the recorded distribution are both exact: each step is a matrix applied to a probability distribution. So `recorded` in the summary needs no simulation, as in the rest of the library.

## Public interfaces

| Name                                                 | Meaning                                                                                                                                 |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `Outbreak(settings, mean, dispersion, cases)`        | The world. `mean` and `dispersion` are `[J]`. `expected()` gives `[J, N]`, the expected number of cases with each count in each setting |
| `Tracing(links=1.0, cases=None)`                     | `links` is a scalar or `[J]`; `cases` is a scalar or `[N]`, by number of traced infections                                              |
| `OutbreakCell(outbreak, tracing, chains=False)`      | One condition for `Experiment`                                                                                                          |
| `Reproduction()`, `Dispersion()`, `TopShare(of=0.8)` | Estimands. Each takes the distribution of total infections per case                                                                     |
| `negative_binomial`                                  | Maximum likelihood for `R` and `k`, with standard errors on the log scale                                                               |

`Experiment` accepts any cell with `draw(generator)`, `truth()`, `recorded()` and `groups`. `Cell` gains these and keeps its behavior.

## Implementation order

|     | Milestone                                                                               | Done when                                                        |
| --- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| 1   | Runner accepts other kinds of cell                                                      | Every existing estimate and manifest checksum is bit-identical   |
| 2   | Infections per case, tracing, and the estimands                                         | The checks under "Exact" below pass                              |
| 3   | The COVID-19 study                                                                      | It reports what each kind of tracing does to published estimates |
| 4   | Chains: each new case infects others, and a missed case hides who infected its contacts | Chain sizes match the closed form                                |
| 5   | Documentation and the v1 plan                                                           |                                                                  |

Milestone 4 comes after the study because the main question does not need chains. If the study shows that missed cases matter, chains tell how they distort the links.

## Testing strategy

**Exact**

| Claim                                                   | Checked against                                                                                                                      |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Losing links at random divides `R` and leaves `k` alone | A negative binomial thinned at random is negative binomial with the same `k`                                                         |
| Estimates and standard errors                           | `statsmodels` negative binomial regression                                                                                           |
| Share of cases behind 80% of spread                     | Hong Kong: published `R` 0.58 and `k` 0.45 should give about the published 19%                                                       |
| Chain sizes below `R` = 1                               | The formula of [Blumberg and Lloyd-Smith (2013)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3642075/), and mean size `1 / (1 - R)` |

**Against another simulation.** [Bayly and others (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10793487) used the Covasim simulator, with household links fully traced and 25% of others. With superspreading, `R` fell from 4.0 to 1.5 and `k` rose from 0.45 to 1.8. The study should agree on the direction and on `k` passing 1 in some plausible settings. It should not be tuned to match the size, because their model has finite households and a contact network. Theirs is a preprint.

### Feasibility checks already run

- Random loss of links: `R` 4, 2 and 1 at 100%, 50% and 25% traced. `k` is 0.45 every time.
- Tracing 25% of non-household links and every household one: `k` rises in all 12 combinations of settings tried, by a factor of 1.5 to 3.7.
- Hong Kong's `R` and `k` give 19.5%. Computed from each case's *expected* infections instead of actual ones, it would be 30%.
- 400,000 simulated chains at `R` 0.58 and `k` 0.45 match the closed form to within 0.001 at sizes 1, 2, 3 and 5.
- Missing 60% of cases that infected nobody: `k` goes from 0.45 to 1.29.

## The study

`research/superspreading/`, from published totals and estimates only. It asks:

1. How far could household-first tracing move `R`, `k` and the 80% share?
1. Would a study of Hong Kong's size notice?
1. How uneven would tracing have to be to hide superspreading, taken as an estimated `k` above 1?

Sources: Hong Kong's [preprint](https://www.researchsquare.com/article/rs-29548/v1) and [published](https://pubmed.ncbi.nlm.nih.gov/32943787/) estimates, and `k` by setting from [Chen and others (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12215501): about 1.1 in households and 0.05 in retail. Before use, check the final figures in the published paper, because so far `R` and `k` come from the preprint.

## Risks and Gaps

| Risk                                                                                 | Resolution                                                                                                                  |
| ------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| **Not identifiable:** few traced links and little true spread look the same          | Say so. `R` alone cannot be recovered from link data without knowing `q`. Show the pairs of worlds that match               |
| Settings are not independent: someone very infectious infects more people everywhere | Assumed away at first and stated. Add a shared factor if the study's answer is sensitive to it, which milestone 3 must test |
| Households are small, so their counts cannot be negative binomial with a long tail   | Check a capped household count beside it                                                                                    |
| `k` has no finite estimate when counts vary no more than chance                      | Counted as a failure, and the count is reported. Dropping it silently would make `k` look smaller                           |
| "80% of spread" has two definitions                                                  | Use actual infections, as Hong Kong did, and name the choice. The two differ, 19.5% against 30%                             |
| Changing `Experiment` breaks saved results                                           | Milestone 1 is separate, with a bit-identical check                                                                         |
| `R` above 1 makes chains endless                                                     | `chains=True` needs `R` below 1 or a limit on generations, and refuses otherwise                                            |
| The answer is already known                                                          | Yes, in direction. The new part is an exact answer for any mix of settings, and how uneven tracing has to be                |
| Hong Kong's case files are public but show no license                                | Do not copy them. Use published figures                                                                                     |
| Truncated distributions lose rare large counts                                       | `N` is chosen so that less than 1e-9 is lost, and the lost share is checked                                                 |

## When to use Rust

Not yet. Infections per case are vectorized. Chains are too, one generation at a time. The first condition in [design.md](../design.md) would be met by a contact network, which is out of scope.

## Assumptions

- A negative binomial describes infections per case. It is the usual choice, not a fact.
- Tracing a link does not depend on how many others the case has. `cases` relaxes this only for the case as a whole.
- Published estimates are themselves from incomplete tracing. The study treats them as a starting truth and does not claim that they are right.

## Review

Changed in the first review: networks and timing were cut, because the question needs neither. The recorded distribution became exact instead of simulated. The runner change became its own milestone.

Changed in the second: chains moved after the study. The two definitions of the 80% share were separated, after a check showed that they give 19.5% and 30%. The comparison with Bayly and others was limited to direction, because fitting the size would mean tuning.

## Results (2026-12-30)

Commits: runner `acaccb4`, outbreaks and chains `29a65d3`. The study and documentation follow in the next commit.

**Corrected:**

- **"`k` rises in all 12 combinations" does not hold in general.** Every combination tried had households less uneven than other settings. With both settings equally uneven, `k` falls. With unevenness that belongs to the person, it does not move.
- **Random loss keeps `k` only for one negative binomial.** For a sum of two different ones it drifts, from 0.54 to 0.41 at 25% traced.
- **`k` by setting from Chen and others (2025) was not used.** It is per cluster, not per case. The study works out dispersion by setting from the preprint's averages instead.
- **The comparison with Bayly and others** agrees in direction when settings differ. When people differ, `k` stays put, so their result depends on more than which links are traced.

**Added:** `Outbreak.person`, for unevenness that belongs to the person, `Outbreak.most`, for settings with few people, and `ClusterReproduction`.

**Changed from the interfaces above:** `ChainCell` is separate from `OutbreakCell`, because its records are cluster sizes. The estimators are one for each question, built on `fit_negative_binomial`.

**Chains came before the study,** because their theory needed no new assumptions. If a case is in the data with a chance that depends on its own traced infections, each recorded cluster is still a chain of the recorded kind. Simulation agrees, with links and cases both missed.

**Checks:** estimates match `statsmodels`. Hong Kong's published mean and dispersion give the published 19%. Chain sizes match Blumberg and Lloyd-Smith's formula and the Borel distribution. All earlier estimates and manifest checksums are bit-identical.

**Not done:** a shared person factor and different settings together have not been fitted to Hong Kong. Its overlap of about 10 cases that infected people in both settings suggests some of each.

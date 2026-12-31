# SocialSim contact networks and incomplete observation

**Status:** ⏳ Partially implemented (2026-12-31). Milestones 1 to 5 are built, and milestone 6 is built and run: the scoring check passes on the five invented worlds, and the held-out comparison ran on the Copenhagen Networks Study under milestone 6a's frozen rules, where pair history is credited and persistence is not. It is still not run on i-Bird, whose release holds observed contacts only, and whose archive of admission dates and staff schedules answered 503 to every request. Two of milestone 6's secondary checks are not built: the simulated degree distributions and the role-specific results.

_Original status: 📋 Not started (2026-12-31). Revised after review against [main at 83dddae](https://github.com/edwardpyang/behavior-modeling/tree/83dddae), which includes the timing work._

## Goal

Measure how much identifying both people in an encounter adds beyond group exposure, unequal individual activity and stable habits. Compare the reliability of mixing estimates in synthetic worlds and the accuracy of forecasts on later records.

## Scope

- Build a sparse daily contact model with persistent people at both ends, group membership, presence, repeated relationships and correlated gaps in recording. Report results by day and over the full observation period.
- Use `AggregateEngine` and `AgentEngine` as baselines for group summaries. Keep the existing one-sided habits model intact. Test group preferences in a small synthetic study before deciding whether to add them to the network API.
- Use the 2024 i-Bird contact study as a reference for network structure. Keep the 2015 release as a separate data audit. The first release needs neither external file.
- Leave spread through a population to a separate plan that builds on this network. This plan says who meets whom and how well that is recorded, and not how fast an infection spreads.
- Exclude clinical outcomes, swab or strain records, individual source attribution, disease dynamics, mobility simulation, inferred motives and changes to the subway analysis. A hospital encounter pattern cannot establish how riders encounter one another.
- Version one simulates binary daily contacts. Report duration sensitivity separately. Keep NumPy and SciPy as the only runtime dependencies.

## What the current code provides

The timing work is merged, so shared files can change in the milestone that needs them. The runner needs no change for this plan. `NetworkCell` implements `Condition`, and `SameGroupShare` keeps the default recorded value, because its expected records hold an answer. It does not set `needs_method`. Do not add a second runner or duplicate its scoring. No existing public signature changes, so no caller needs migration.

## Architecture

```text
src/socialsim/network.py               NEW  daily edges, schedules and synthetic pair model
src/socialsim/network_observation.py   NEW  endpoint visibility and observation adapter
src/socialsim/network_metrics.py       NEW  mixing share and graph summaries
tests/test_network.py                  NEW  accounting, presence and persistence
tests/test_network_observation.py      NEW  expected counts, dependence and invariants
tests/test_network_metrics.py          NEW  estimands and runner integration
research/contact_networks/             NEW  audit.py, comparisons.py, benchmark.py, speed.py, forecast.py, README.md and tests
docs/plans/contact-networks-plan.md    NEW  this plan
src/socialsim/__init__.py              MOD  exports, milestone 4
pyproject.toml                         MOD  test path for the new study, in the first milestone that adds a study test
AGENTS.md                              MOD  invariant that network draws agree with expected records, milestone 2
docs/plans/socialsim-v1-plan.md        MOD  milestone 7 points here, milestone 1
docs/design.md, README.md, Makefile    MOD  milestone 4
```

A new `NetworkCell` implements `Condition`. The existing `Engine` protocol promises the expected counts of any supplied `World`. An undirected network instead imposes presence, forbids self-pairs and allows at most one edge per pair per day. Keep the existing engines unchanged. Use graph summaries outside the runner when their expected values cannot be calculated from a table of expected counts.

## Public interfaces

Proposed Python signatures. Array dimensions are days D, people N, groups G and pair-days E in each edge list. Use frozen, picklable dataclasses. Validate local invariants on construction and cross-check against the roster before analysis.

```python
DailyEdges(day: Array, left: Array, right: Array, *, n_days: int, n_people: int)
NetworkDraw(latent: DailyEdges, recorded: DailyEdges, visible: Array, valid_day: Array)
Network(groups: tuple[str, ...], group: Array, present: Array,
        probability: Array, persistence: float = 0.0, *, activity: Array | None = None)
NetworkCell(network: Network, visibility: Array, pipeline: Pipeline = Pipeline())
NetworkCell.groups -> Groups                       # property
NetworkCell.truth(self) -> Array
NetworkCell.recorded(self) -> Array
NetworkCell.draw(self, generator: Generator) -> Array
NetworkCell.draw_edges(self, generator: Generator) -> NetworkDraw
SameGroupShare()
SameGroupShare.measure -> str                       # property
SameGroupShare.scale -> Scale                       # property
SameGroupShare.estimator -> Callable[[Fractions], Measurement]  # property
SameGroupShare.tables(self, counts: Array, groups: Groups) -> Fractions
SameGroupShare.value(self, expected: Array, groups: Groups) -> float
summarize_edges(edges: DailyEdges, group: Array, present: Array,
                visible: Array, valid_day: Array) -> dict[str, Array]
```

- `DailyEdges` stores three equal-length integer vectors [E] and explicit roster and calendar sizes. Require positive sizes, sorted unique triples, `0 <= day < n_days` and `0 <= left < right < n_people`. An empty list keeps its full dimensions. Validate against `present.shape` and reject synthetic contacts with an absent endpoint. Quarantine conflicting external rows in the audit.
- `group[N]` indexes unique names. `present[D,N]` is a known Boolean schedule in synthetic runs. `probability[G,G]` is symmetric with entries in [0,1]. `persistence` is in [0,1]. `visibility[D,N]` gives observation probabilities conditional on presence. Reject nonfinite probabilities, out-of-range values and mismatched shapes. Preserve isolated people in the roster.
- `activity[N]` contains fixed, finite, strictly positive weights, one per person. Omission means all ones. Check dimensions, reject invalid values and include weights in the existing manifest machinery. Pass the realized weights to the network. Expected counts condition on the same people in every repetition.
- `NetworkDraw` keeps the latent and recorded edges from one draw, the realized Boolean `visible[D,N]` and Boolean `valid_day[D]`. Draw visibility once per person-day and keep it even when no edge occurs. Recorded edges must be a subset of latent edges with both endpoints visible. For synthetic observations, mark a day invalid if people are scheduled and none are visible. Never use the edge count to set this flag. A valid day can have zero contacts.
- Only the recorded [D,G,G] counts reach the estimator. Split each edge equally between orientations, so a same-group edge contributes one to the diagonal. Use this projection only for symmetric summaries. Never count the halves as independent observations.
- Represent the two group axes with the same tuple of names. The primary quantity is the fraction of pair-days within the same group, pooled across days. Divide the sum of diagonal counts by the total. This weights days by observed volume. It differs from a mean of daily shares. Return a single pooled Fractions row [1,1] for the diagonal over the total, weight [1], part=True. Use a logit scale for interior values. Supply a point-only default estimate with unavailable error and p-value, since pair-days can be dependent. Compare against the existing standardized estimator as an explicitly naive diagnostic. The summary will then count every estimate as having no error, which is expected here. Return an unavailable estimate at unsupported boundaries, keep the raw share for descriptive output, and count failures.
- `summarize_edges` reports recorded degree [D,N], pair count and same-group share [D], plus returning counts, eligible prior counts and repeat shares [D−1]. For the coverage-verified summary, require known Boolean presence and visibility. Mark degree unavailable for absent or invisible people and all metrics unavailable on invalid days. Use zero degree for a visible isolate on a valid day.
- For each adjacent pair of valid calendar days, start with yesterday’s recorded pairs. Keep pairs with both endpoints present and visible on both days. Count how many appear today and divide by the retained count. Return an unavailable share for an empty denominator. Never bridge gaps. Compute latent recurrence separately using the true edges and the presence schedule, including days lost to recording.
- Keep unknown presence and unknown coverage as separate statuses in the study reader. Never turn either into a verified Boolean mask. With incomplete device logs, report schedule-based recorded recurrence separately. With no schedules, limit summaries to observed edges, including recurrence among yesterday’s recorded pairs and degree conditional on activity. A nonzero contact count cannot certify full-day coverage.

## Model and observation

Let b be the group-pair probability for two people with activity weights of one. For an unordered pair u, v use the fixed probability `p = expit(logit(b) + log(activity[u]) + log(activity[v]))`. Keep b = 0 and b = 1 exact. Use b directly when activity is omitted or all ones. Each weight multiplies the odds of a fresh contact. It has no effect on eligibility or visibility.

On the first eligible day draw a Bernoulli(p) state. On consecutive eligible days copy the previous state, including a non-contact, with probability h and otherwise draw afresh. Reset after an absence. Membership and p stay fixed. This gives marginal contact probability p and pair-specific latent next-day recurrence h + (1 − h)p. It isolates persistence without changing expected daily counts. Use an independent daily draw at h = 0 as the baseline.

Count possible pairs by group directly. For group size n there are n(n − 1)/2 within-group pairs. For distinct groups there are n × m. For unit activity multiply by b. Otherwise sum the individual pair probabilities within each eligible block for analytic truth and use the same probabilities in expected records. For pooled latent recurrence weight each eligible pair’s conditional return probability by its chance of contact yesterday. Iterate candidate pairs in bounded blocks. Store previous active edges only. Document quadratic candidate work and avoid a dense day-by-person-by-person array.

Use the generator supplied by the named experiment stream. Use exactly one uniform number per candidate pair per day, in a fixed pair order, and compare it with h × y + (1 − h)p, where y is yesterday’s state. A separate number for the decision to copy would make results depend on the block size. Draw the entire true edge list before sampling observation, so visibility cannot change later latent contacts. In study scripts use rng.stream with distinct component names for schedule, contacts and audit perturbations. Leave existing streams untouched.

Sample visibility once per person-day. Both endpoints must be visible in this synthetic model. Separately, evaluate pair reporting using the existing `Pipeline.kernel()`. Accept only symmetric, label-preserving retention in the first release. Reject asymmetric, relabeling or missing-label kernels until endpoint semantics are specified. Derive expected records from the sum over eligible pairs of p times both visibility probabilities times kernel retention. This assumes independent visibility across people, conditional on the supplied schedule. An outage can set a whole day to zero. A missing observation never resets the underlying tie.

A reporting rule requiring two visible endpoints is a scenario. Real sensors may record an encounter on just one device. Keep the observed-data definition separate.

For an eligible pair recorded yesterday with both endpoints visible today, independent pair retention q gives recorded recurrence `q × [h + (1 − h)p]`. If conditioning only on scheduled presence, multiply again by today's two independent visibility probabilities under the synthetic assumptions. In external records the fitted recurrence coefficient describes the recorded sequence. It can absorb stable differences in routines and recording quality.

## Implementation order

Each milestone is one reviewable change. Run `make check` at its end. Also run the touched tests alone after stream or parallel changes. Record pass counts, skipped tests, failures and reasons. Keep the dated status current, retaining the original status when it changes.

The synthetic work comes first and can be released alone after milestone 4. Milestones 5 and 6 depend on hospital data that may not be available, so nothing else waits for them.

### 1. Build persistent encounters ✅

Implement `Network` and `DailyEdges`. Start with an independent, constant-probability world and add persistence. Verify daily counts, pair identity and recurrence separately. Exercise absence and re-entry.

Generate uneven activity in the study with a named stream, using Gamma weights of shape k and scale 1/k, then freeze the roster. Compare all ones with k = 0.5. Smaller k increases activity dispersion, analogous to `AgentEngine.concentration`. The engines use the weights differently, so matching k alone cannot match their event distributions. For an activity-only contrast with constant presence, solve for each group pair’s baseline probability by bisection so the expected block totals match the uniform case. Keep structural zeros fixed and report unsupported blocks.

**Exit check.** Hand-enumerate all eligible pairs for a four-person, three-day fixture. Check h = 0 and h = 1, intermediate h against the recurrence formula, and invariance in distribution to permutations of people and group codes. Reject IDs equal to N, days equal to D, mismatched dimensions and absent endpoints. Include valid boundary indices, an empty edge list and an isolated last person. Verify identical draws for omitted and unit activity. With two people per group, weights (0.5, 2) in each group and b = 0.5 everywhere, the daily projected expectation is `[[0.5, 1], [1, 0.5]]`. Check that block sizes of one pair, a few pairs and all pairs give identical draws. Repeat the enumeration with an absence and unequal visibility in milestone 2. Run `make check`.

### 2. Separate contact from observation ✅

Implement the visibility and observation adapter. Keep synthetic truth accessible for evaluation but inaccessible to the estimator. Store unknown availability separately from known absence in the study reader.

Use three invented fixtures to test observation independently of the estimator.

1. **Missing versus zero.** Record one pair yesterday and no pair today. With both people visible today, recurrence is 0/1. With one offline, it is 0/0 and unavailable. Include a full outage and a separate verified day with no edges.
1. **Shared loss.** Give a center two guaranteed contacts and no edge between the leaves. When only the center has 50% visibility, observe zero or two edges with equal probability. With full visibility and independent 50% pair retention, exactly one edge appears half the time. Both scenarios average one edge.
1. **Recorded recurrence.** Set p = h = 0.5, full visibility and independent 50% pair retention. Check latent recurrence of 0.75 and recorded recurrence of 0.375 using their respective denominators.

**Exit check.** Perfect recording preserves the edge list. Check marginal means and the joint outcomes above. Changing only visibility must leave the entire latent history unchanged for the same seed. Verify that the masks belong to the same draw as the edges. Run `make check`.

### 3. Compare engines and test identifiability ✅

Implement the mixing estimator and graph summaries. Use the current runner unchanged. Compare complete observation, independent pair loss, correlated person-day loss and whole-day gaps. Report both unconditional failure counts and bias among successful repetitions. Keep an independent-edge interval only as an explicitly labeled benchmark. Use independent simulation replicates for Monte Carlo uncertainty.

#### What does tracking both people add?

Use `comparisons.py` for the following synthetic comparisons. Fix group labels and recording rules. Hold the roster fixed wherever the model represents one.

| Model                         | Vary                                                                  | Supported comparisons                                         |
| ----------------------------- | --------------------------------------------------------------------- | ------------------------------------------------------------- |
| `AggregateEngine`             | Independent Poisson events                                            | Group counts and mixing                                       |
| `AgentEngine`                 | Concentration ∞ or 0.5, habit 0 or 0.8, one persistent side at a time | Group counts, mixing and repeated group choices by one person |
| `NetworkCell`                 | Uniform or uneven activity crossed with h = 0 or 0.64                 | Group counts, mixing, degree and repeated pairs               |
| Study-only preference fixture | Stable preferences for a partner group, with h = 0 or 0.64            | Distinguish repeated group choices from repeated pairs        |

For each network setting, take its expected symmetric table M of shape [D,G,G]. Build the comparison `World` with unit daily intensities, unit actor and target vectors, `affinity=M` and one shared zone across days. Start with balanced, constant rosters and set `agents_per_group` to the roster size per group. Assert `World.expected() == M` within numerical tolerance. Check identical expected records under perfect observation and independent 80% retention. Reserve shared device outages for the network.

Compare daily and pooled same-group shares, logit bias, empirical spread, failures and coverage of the naive interval. Compare symmetric summaries only. Each original event counts once. Use the same pooled estimator on each table. At the known interior truth under perfect observation, report the nominal 5% two-sided Wald test’s false-positive rate via exclusion of the true share from the 95% interval. Give the estimable denominator and Monte Carlo error. The point-only estimator has no rejection rate. Under selective loss, separate the change in the expected recorded share from sampling error.

Matching expected counts leaves Poisson totals, binary pair limits and orientation rules different. Isolate the persistence effect by changing only h within a network. Isolate the habit effect within `AgentEngine`. Compare activity settings at matched expected totals.

**What uneven activity can show.** A frozen roster has the same contact probabilities in every repetition. If pairs are independent and the expected total for a pair of groups is fixed, unequal chances make that total’s daily count vary less, because the sum of the squared chances rises. That is a result about counts. It does not settle how a share, an estimate that sometimes fails, or records with shared losses behave, so the rates below are findings for these simulated settings only. `AgentEngine` with no habit also leaves group counts unchanged. A low false-positive rate in these settings does not mean that uneven activity is harmless. To ask about people in general, add a study-only comparison that draws new weights in every repetition and keeps the baseline probabilities fixed at values that match the totals on average. Do not match the totals again for each draw, because that hides the effect. Scratch simulations with 80 invented people, k = 0.5 and 14 days gave these false-positive rates for a nominal 5% test, over 1,500 repetitions each:

| Setting                                                | False-positive rate |
| ------------------------------------------------------ | ------------------: |
| Even activity, h = 0                                   |                4.8% |
| Uneven activity, frozen roster, h = 0                  |                2.5% |
| Uneven activity, new people, totals matched each time  |                1.5% |
| Uneven activity, new people, baseline fixed in advance |               37.8% |
| Even activity, h = 0.64                                |               30.7% |
| Uneven activity, frozen roster, h = 0.64               |               23.7% |

Reproduce these patterns in `comparisons.py`. Do not tune to the numbers.

Do not attribute the entire difference between engines to tracking both people.

#### Which mechanisms can produce the same observations?

**Test A · Indistinguishable records.** Construct two invented worlds with independent pair-days and full visibility. For one within-group pair type, use p = 0.2 with perfect reporting in world A and p = 0.4 with independent 50% retention in world B. Give the remaining types identical probabilities and full reporting in both worlds and include positive expected cross-group counts. Verify identical observed edge distributions and different true mixing shares.

**Test B · Two explanations for repeated encounters.** Add a study-only benchmark in `benchmark.py`. In one world each pair independently draws a fixed daily probability of 0.1 or 0.9 with equal probability, then draws contacts independently across days given that probability. In the other, every pair uses p = 0.5 and h = 0.64. Use constant presence, perfect recording and the same group composition. The values below are synthetic.

| Probability for a randomly selected pair      | Fixed pair differences | State persistence |
| --------------------------------------------- | ---------------------: | ----------------: |
| Contact on a given day                        |                    50% |               50% |
| Contact after a contact yesterday             |                    82% |               82% |
| Contact after contacts on both preceding days |                 89.02% |               82% |

For the first world, the last two rows are `E[p²] / E[p]` and `E[p³] / E[p²]`. In the second world only yesterday’s state enters the transition. Thus a model can match the entire two-day distribution and still miss longer runs. Keep the pair-specific probabilities private to the synthetic generator. No new public model parameter is needed.

**Test C · Habits without pair memory.** Check `AgentEngine` with one actor per zone, fixed equal target-group event rates and perfect recording. For the first two events in zones with at least two, the probability of the same target group is `(1 + habit²) / 2`, or 50% at zero and 82% at 0.8. This statistic concerns the other person’s group. The engine exposes no second person ID.

In a separate invented bipartite fixture, give each focal person a fixed preferred group among two equally sized groups. Balance the assignments. Set fresh contact probabilities to 0.9 for each member of that group and 0.1 for each other member. At h = 0 the pooled next-day pair recurrence is already 82%. Contrast with uniform p = 0.5 and h = 0.64 in Test B. Check three-day histories. For two distinct members of the same target group on one day, the probability a random focal person meets both is (0.9² + 0.1²)/2 = 0.41. Independent pair preferences from Test B give 0.25. This separates mechanisms even when a single pair’s history cannot. Repeat with the preference fixture held fixed and h = 0.64 to test coexistence. Apply the same persistence transition after assigning the fresh probability. Keep these preferences in study code. A general symmetric habit model would need a separate decision about how to combine both people’s preferences.

**Exit check.** Confirm that uneven activity raises the false-positive rate with new people and a fixed baseline, and does not with a frozen roster. Validate the matched tables and habit checks above. For Test B, enumerate all eight three-day histories independently of the sampler. Check the four two-day probabilities for equality and the three-day contrast above. Use pooled eligible counts across independent draws and report unsupported histories. Also verify that permuting person IDs leaves the comparison unchanged in distribution. Distinguishing these two examples does not identify a unique cause in real records. Run `make check`.

### 4. Release the synthetic network and decide whether Rust is justified ✅

**Decision: no Rust.** The representative workload took 0.29 of its 10 minutes and the large one 1.24, with at most 276 MiB for each process. [The study](../../research/contact_networks/README.md#speed-and-memory) has the measurements, hardware and settings.

Add the exports. Test pickling, standalone imports, named streams, worker-count invariance and identical existing results. Add documentation and a runnable synthetic example.

Set the runtime and memory budget with the target workload before timing. Profile one small and one larger invented network at fixed density and at fixed mean degree. Measure end-to-end time, peak memory, pair generation, recording and estimation. Try sparse or blocked NumPy improvements first. A Rust prototype is a separate decision if a representative run misses its stated budget and network work dominates. Require distributional agreement, a maintained NumPy reference and a demonstrated end-to-end benefit before adoption.

Run both existing engines on the matched group tables from milestone 3. Use the same days, groups, expected event volume, retention, estimator, repetitions, worker count and hardware. Report setup time separately, then median time per repetition and peak memory across repeated runs. Record actual event volumes and candidate pair counts. Compare the shared mixing task first. Time network-only edge histories, degree and recurrence separately. Explain which additional outputs justify any extra cost.

Vary group count G independently of population size. The current `Pipeline.kernel()` uses float64 arrays of shape [K,G,G,G+1,G+1], where K is 1 or D. Estimate `8 × K × G² × (G+1)²` bytes before allocation. At G = 100 this is about 778 MiB for K = 1 and 21.3 GiB for K = 28, before temporary arrays and workers. Document the small-group scope. Skip benchmark cases exceeding the declared budget and report the estimate. Test the budget check without allocating these large arrays.

**Budget, set on 2026-12-31 before any timing of these workloads.** All on two cores with two workers, and at most 1 GiB of memory for each process.

| Workload       | People | Groups | Days | Repetitions | Time allowed |
| -------------- | -----: | -----: | ---: | ----------: | -----------: |
| Representative |    400 |      8 |   28 |       1,000 |   10 minutes |
| Large          |  2,000 |      8 |   28 |         100 |   10 minutes |

The first is about the size of a hospital study. It decides about Rust. Only smaller networks, with 80 people on 14 days, had been run by then.

**Exit check.** Existing examples and saved configurations retain their behavior. Run `make check` plus standalone network tests with one and multiple workers. Publish a short benchmark decision with hardware and settings.

### 5. Establish the data audit and fallback ✅

**Built on 2026-12-31** as [`research/contact_networks/ibird.py`](../../research/contact_networks/ibird.py), with a
made-up fixture beside it and `test_ibird.py`. The reader takes external paths only, drops the unnamed row-name column
that R writes, refuses a day that is not a date and a reading of a person with themselves, removes exact duplicate rows
before grouping, quarantines two readings of one ordered pair-day that disagree, counts either direction of a pair-day
once, keeps the mean of the readings with the smallest and largest beside it, and accounts for every input row. It
classifies every calendar day of the span as recorded, a known outage, a verified zero-contact day or an unresolved
gap, and refuses to write its run manifest anywhere inside this repository. The
[study page](../../research/contact_networks/README.md#what-a-real-set-of-hospital-records-can-answer) documents it.

**What the audit established about access, which settles the fallback.**

- The Pasteur archive served nothing. Its host was first refused by the environment's network policy, and once
  allowed it answered `503 Service Unavailable` from its load balancer for every request on 2026-12-31: the project
  page, the REST API, `git ls-remote` over HTTPS and its own front page, with an ordinary browser user agent as well.
  So its contact resolution, schedules, admission dates and reuse terms are all still unverified, and nothing was
  assumed about them. **Retry it first**: the obstacle is now the archive itself, not the network policy.
- The authors' public copy states in its own README that the admission, discharge and staff-schedule files are not
  there and live in that archive. So the public copy cannot supply the roster either.
- The 2015 Figshare release was audited instead, as the fallback allows. It states no license at all, which is why no
  row and no derived count of it is in this repository. It holds observed contacts and nothing else: there is no
  admission date, no discharge date and no schedule in it, so it cannot say who could have met whom on a day.
- Several whole days inside its span carry no reading at all. Nothing in the release says whether a sensor failed or
  nobody met, so every one of them is recorded as unresolved rather than as a zero.
- The residual gap against the 85,025 published daily interactions is real and is not closed. The run manifest holds
  it with its terms: period, participants, the edge definition above and the filtering. No count was tuned toward it.
  The likeliest remaining term, untested, is that the paper counted separate contact episodes within a day while the
  release aggregates each pair-day into one row.

Build the study reader and a small invented fixture. Accept external paths only. Save source version, file hashes, date coverage, row-count reconciliation and exclusion reasons in a private run manifest. Verify terms separately for every source. Keep all external rows, unpublished counts and manifests containing those results outside the public repository.

- **Access comes first.** The public GitHub copy holds synthetic networks and not the observed contacts, admissions or schedules. Its README points to the Pasteur archive for those. Whether anyone can download them there is not confirmed. If they cannot, use the fallback below and do not start milestone 6 on real data.
- First try the [Pasteur archive](https://gitlab.pasteur.fr/qleclerc/network_algorithm) referenced by the [authors’ README](https://github.com/qleclerc/network_algorithm). Verify contact resolution, date span, schedules, admission dates, ID compatibility and reuse terms. Do not assume the IDs line up across releases.
- Require a dated roster independent of recorded contacts for forecasting. Include scheduled people with no recorded edges. Verify that removing all evaluation-week contact rows leaves the roster and training inputs identical. Use the published 413 people with recorded contacts only as a descriptive cross-check. Record the evidence for calendar gaps and distinguish a known outage, an unresolved empty date and a verified zero-contact day.
- If schedules cannot be verified, fall back to the [Figshare contact release](https://doi.org/10.6084/m9.figshare.1290932) for observed-only descriptions. If neither is available, run only synthetic tests and label empirical work pending. Keep externally generated synthetic examples separate from real observations.
- Audit directed rows, distinct ordered pair-days, reciprocal pairs, single-direction observations, inconsistent durations, distinct people and whole-day gaps. Identify exact duplicates before grouping. Quarantine unexplained duplicate directions. For binary contacts, count either direction once. Compare reciprocal-only results. For paired durations report the mean of both tallies as a convention, with minimum and maximum sensitivities. Never add the two directions.
- Reconcile the 2015 paper’s published 85,025 daily interactions against the release by period, participants, edge definition and filtering. Document any residual gap. No tuning to match totals. Totals from the preliminary review are unverified and stay outside the public plan.

**Exit check.** Reversing input order leaves an invented fixture unchanged. Include a unilateral reading, conflicting reciprocal durations, a missing day and an isolated person. The audit accounts for every input row. External data absence is explicit. Run `make check`.

### 6. Evaluate on held-out observations ⏳

**Built on 2026-12-31: the scoring check only.** `forecasts.py` runs the five invented worlds below, and its tests
cover the by-hand Brier score and return fraction, later records leaving earlier forecasts unchanged, partner swaps
that keep every person's counts by group, group pairs that never or always met, ties and worker-count invariance.

**Not run on the i-Bird records, by this plan's own rule.** Milestone 5 established that no dated roster is available
for them. Using those contact records to say which pairs were eligible would put the outcome into the denominator of
its own score. The i-Bird rules below stand unchanged for the day the archive returns.

#### 6a. The same comparison on the Copenhagen Networks Study

**Amended on 2026-12-31, before any fitting, and frozen here.** A search of the French, German, Spanish, Chinese,
Japanese and Korean literature found no public study that publishes contacts together with an independent roster: a
roster names identifiable staff and patients, so studies withhold it. Two came close and neither can be read — one
French multi-ward study of 2020 releases its data "from the corresponding author on reasonable request", and
TILES-2018 (212 hospital workers, ten weeks, shifts) is behind an access agreement on a host this environment does not
allow, with proximity measured against room hubs rather than between people. A one-week intensive-care study with
ultra-wideband badges, role labels and stationary anchors ([figshare
28826414](https://doi.org/10.6084/m9.figshare.28826414)) has the better instrument and the better setting, and holds
16 shifts, too few for any 21-and-7 split; it is a candidate for a separate short-horizon study, not for this one.

So this milestone runs on the [Copenhagen Networks Study interaction
data](https://doi.org/10.6084/m9.figshare.7267433) (Sapiezynski et al, *Scientific Data*, 2019). What it brings is the
thing i-Bird lacks: its `bt_symmetric.README` states that an empty Bluetooth scan is written as `user_b = -1`, so the
file records that a device was scanning and saw nobody. Coverage is therefore evidence about a person, not a
by-product of whom they met, and a person covered with no contact stays in the denominator instead of vanishing.

**What this is not.** University students on a campus, not patients and staff in a hospital. The 2024 i-Bird
comparison points no longer apply, nothing about this population transfers to a ward, and the estimand changes: the
only attribute released with the contacts is gender, so the same-group share here is the **same-gender share**. The
figshare record states no license, as i-Bird's does, so no row and no descriptive count of it enters this repository;
the audit counts go to a private run manifest, and the forecast scores, which are this study's own result rather than
the data, may be reported beside the citation, as `research/presymptomatic` already does for a published file.

**Frozen rules, fixed before the first fit.**

- **Unit of time** is the day, `timestamp // 86400`, over the 28 days the release covers.
- **Split**: days 0 to 20 fit, days 21 to 27 test. This is the plan's 21-and-7 on the dataset's own calendar; the
  July and August dates above belong to i-Bird and do not apply here.
- **A contact** is a pair-day in which the pair appears in at least one five-minute scan. The release documents no
  mapping from signal strength to distance, so inventing a distance cut is not allowed: the primary rule takes any
  recorded scan, and a stricter signal cut is reported beside it as a sensitivity, never as the headline.
- **Coverage, the eligibility rule.** A person is covered on a day if their device produced at least one scan row that
  day, of any kind. A pair is eligible on a day when both are covered, and a test day is scored for the pairs eligible
  on it and on the day before. Because a real-pair row also proves coverage, the same comparison is repeated with
  coverage taken from empty and non-participant scans alone, which cannot depend on which participant was met.
- **Population**: participants with a gender and at least one scan. Those without a gender are excluded and counted as
  an exclusion reason, because every group model needs both endpoints' groups and all models must score one common
  set of pairs.
- **Models, score and the rule for ties** are the ones already fixed above and already checked in the five invented
  worlds. Nothing in them is refitted for this dataset, and no threshold is chosen after seeing a score.
- **One study.** There is one dataset here, so the daily differences are reported and a small one is not a win.

**What was weighed and rejected while freezing these rules.** Coverage from empty scans alone as the primary rule: it
would drop the busiest people, whose devices always saw somebody, so it is the sensitivity instead. Keeping the
participants without a gender in the pair models only: it would score different models on different pairs, which the
rules above forbid. Treating shifts as days to rescue the intensive-care dataset: 16 units cannot carry a 21-and-7
split, and consecutive shifts are not the independent units the tie rule assumes. A phone that is switched off
records nothing, so coverage is not fully independent of behavior; that is weaker than reading eligibility off the
contacts, and it is the reason the sensitivity is run and reported.

**Eligibility and split.** Use July 27–August 16, 2009 for fitting and August 17–23, 2009 for testing, matching the 28-day window studied in 2024. Treat the split as retrospective. Freeze roster rules, scoring and model choices before fitting. Require an independent schedule including isolates. If it is unavailable, keep observed-network descriptions in the private audit and run the forecast tests on invented data.

Use scheduled presence as the primary eligibility rule for recorded contacts. Exclude confirmed full outages and unresolved missing dates. Report a separate coverage-verified comparison where device logs permit it, using the same coverage rule in training and testing. Keep verified zero-contact dates. For each comparison, fix one common set of supported pairs for all models. Report all exclusions by reason. In the coverage check, use target-day device logs only to determine which forecasts can be scored.

**Fit once.** For each unordered group pair, estimate p as recorded pair-days divided by eligible pair-days on training dates. Exclude group pairs without training exposure from all models. Fit a common h in [0,1] by least squares against group-specific recorded recurrence `h + (1 − h)p`, weighting by eligible prior contacts. Omit groups without prior contacts from that fit. If no informative group has p below one, mark the persistence comparison unavailable. Do not apply further recording loss to fitted rates.

**One-day forecasts.** Freeze parameters at the training cutoff. Use only information through yesterday plus the target day’s schedule. For a pair eligible on both days let y equal one if it was recorded yesterday and zero otherwise.

| Model                      | Predicted probability today                                                            |
| -------------------------- | -------------------------------------------------------------------------------------- |
| Independent group rates    | p                                                                                      |
| Persistence                | h × y + (1 − h)p                                                                       |
| Carry forward yesterday    | y                                                                                      |
| Stable pair differences    | (c + 2p) / (n + 2), where c and n count the pair’s recorded and eligible training days |
| Individual group histories | Combine the two endpoint rates defined below on the odds scale                         |
| Fitted activity            | Logistic regression on people and group pairs, defined below                           |

For person u facing group B, count training contacts c(u,B) and eligible pair-days n(u,B) with all members of B, excluding self. Use `(c(u,B) + 2p) / (n(u,B) + 2)`. Write r(u) for this rate and r(v) for that of person v facing u’s group. The forecast is `expit(logit(r(u)) + logit(r(v)) − logit(p))`, and it stays exactly 0 or 1 when p is. Do not average the two rates. That underestimates contact between two active people, whose odds multiply in this plan’s own activity model, and it then credits pair history for what activity explains. This baseline uses each person’s activity and group mix without looking up a pair’s history. Each term uses one person’s history with a group. Combining terms requires both identities. Neither existing engine is itself a fitted pair forecaster.

**Fitted activity.** Combining two marginal rates leaves an error that can be predicted, because the odds of a person’s overall rate are not their activity. So also fit a logistic model to the training days, with one intercept for each unordered pair of groups and one effect for each person, added for the two people. It has no term for the pair and none for yesterday. Penalize 0.5 times the sum of the squared person effects, and not the intercepts. The fit uses only each person’s total contacts and each group pair’s total, so it cannot learn who met whom.

Both history baselines shrink sparse histories toward the group rate with two eligible pair-days of prior weight, fixed in advance. This is a forecasting convention. Keep the exact two-probability mixture in Test B separate. Use p in every model for a new or returning pair with no eligible previous day. After a gap restart from p and skip that transition for recurrence. Do not use test-week contacts to refit any parameter.

**Primary score.** For each valid test day, take the mean squared probability error (Brier score) over all pairs eligible on both days, whether or not they met yesterday. Average the days equally. Score August 17 against August 16 when eligible. Skip a day if either day is invalid or no pair is eligible. Report each denominator, the number of scored days out of seven and the excluded dates. With no valid days, report the comparison as unavailable. Averaging errors across simulated draws would additionally penalize forecast variability, so score the probabilities directly.

**Incremental value.** On the same days and pairs, subtract each pair model’s daily score from that of every forecast that does not use pair identity: the group rates, the individual group histories and the fitted activity. Report the paired daily differences and their average, with positive values favoring the pair model. Credit tracking both people only if a pair model beats all three. A win shows predictive value over these alternatives. It does not show a mechanism between two people. With uniform contacts, the individual histories add noise and lose to anything simpler. Show persistence and stable pair differences separately. These are comparisons of complete forecasting rules. Use persistence versus independent group rates to isolate the addition of yesterday’s pair state.

**Return fraction, as a description only.** Among yesterday’s recorded pairs, compare the average predicted probability with the fraction that returned. Do not use this to rank models. The persistence model is fitted to nearly this number in the training weeks, so it wins almost by construction, even in worlds where pairs have no memory. Show one constant return rate from the training weeks beside it. That constant knows nothing about which pair is which, and if it does as well, the score shows nothing about pairs. In the primary score a constant for yesterday’s pairs does use pair identity, so do not count it there as a baseline without it.

**Built and run on 2026-12-31.** `research/contact_networks/copenhagen.py` reads a copy of the release from outside
this repository, derives coverage and pair-days under the rules above, and scores every forecast; `test_copenhagen.py`
checks them on made-up scans, including that an empty scan keeps a person in the denominator with no contact, that an
absent person is eligible on neither the day nor the day after, that the signal cut changes the contacts but not the
coverage, that reading the rows in another order changes nothing, and that a manifest may not be written into this
repository. `forecasts.py` grew a `Layout` and per-pair exposure so the same estimators run on unequal groups with
people missing; the five invented worlds reproduce their numbers above digit for digit after that change, which is
what the existing tests gate.

**Result, Brier x 1,000 on the seven test days** (the README holds the full table and the citation): group rates
36.006, individual histories 35.191, fitted activity 35.294, persistence 35.274, pair history 32.372, carry forward
62.173, constant return 35.271. Pair history beats all three forecasts without pair identity, by 3.63, 2.82 and 2.92,
ahead on 5 of 7 days against each, so tracking both people is credited. Persistence beats group rates by 0.73 but not
the activity forecasts (-0.08 and +0.02), so it is not: this population behaves like the fourth invented world, not
the fifth. Both declared sensitivities keep the ordering — coverage from non-contact scans alone gives 32.64 against
35.47 to 36.32, and a -75 dBm cut leaves pair history ahead by 1.25 to 1.37. The return fraction again fails to
separate persistence (0.079) from the constant return rate (0.078), as the five invented worlds predicted.

**Secondary checks: two of five built.** Pairs recorded on both preceding days (pair history 164.7, persistence 296.0,
group rates 391.0) and pairs with no contact yesterday (29.4 against 31.0) are built and run, and the pooled
same-gender share is compared with each forecast's. The simulated degree distributions and the role-specific results
are not built; roles do not exist in this dataset, and the degree check needs draws from each forecast, which is a
piece of work of its own.

**Check the scoring first.** `research/contact_networks/forecasts.py` runs the score in five invented worlds where the answer is known, and needs no external data. It states every parameter and names its random streams. Each study has 120 people in four groups, 21 training days and seven test days. Brier scores times 1,000 over 60 studies, where lower is better:

| World                                        | Group rates | Individual histories | Fitted activity | Persistence | Pair history | Credited         |
| -------------------------------------------- | ----------: | -------------------: | --------------: | ----------: | -----------: | ---------------- |
| Uniform, no pair memory                      |       47.90 |                48.05 |           47.95 |       47.90 |        49.81 | Neither          |
| Uneven activity, no pair memory              |       47.94 |                38.07 |           37.60 |       45.67 |        39.10 | Neither          |
| A few very active people, no pair memory     |       47.40 |                28.49 |           25.88 |       37.56 |        26.98 | Neither          |
| Lasting differences between pairs, no memory |       47.87 |                47.31 |           47.56 |       46.01 |        40.02 | Both             |
| Pair memory, h = 0.5                         |       47.65 |                47.98 |           47.77 |       35.70 |        51.76 | Persistence only |

The third world is a deliberate stress test. Without the fitted activity, pair history would win there in every study, although no pair remembers or prefers anyone. The error in the return fraction could not have told persistence from the constant return rate in any of the five.

**Rule for ties, fixed in advance.** Compare two forecasts by the difference of their scores within each study. Studies are the independent units. A difference counts only beyond three simulation errors. Anything less is a tie, and a tie earns no credit. For real data there is one study, so report the daily differences and do not call a small one a win.

**Secondary checks.** Repeat the comparison for pairs recorded on both preceding days with three consecutive eligible days. Apply the same scoring rule to eligible pairs with no recorded contact yesterday. This checks how well each model predicts the appearance of ties. Compare pooled same-group shares and group-pair proportions computed from summed predicted probabilities against observed shares. For daily degree distributions, simulate independent pair draws conditional on each model’s forecast probabilities and compare the mean cumulative distribution function (CDF) with the observed CDF on the same roster and report the maximum distance. Separate recorded degrees among all scheduled people from degrees conditional on recorded activity. Show daily and role-specific results, data treatments and simulation uncertainty. Seven test days support a limited predictive comparison.

**Exit check.** In an invented fixture, four returns among five eligible prior ties and five predictions of 0.8 must give zero error in the return fraction and a Brier score of 0.16 over those five ties. The five invented worlds above must credit the stated forecasts. Those two checks, and the one that later records leave earlier forecasts unchanged, are already built and run without external data. Check a missing target day, a missing prior day, an empty denominator, unsupported groups and a scheduled isolate. Swap partner identities within groups while preserving every person’s training counts by group and keeping the schedule fixed. Keep yesterday fixed and swap earlier training edges only. The individual group baseline must stay unchanged while the pair-history forecasts can differ. Changing future records must leave earlier forecasts and training inputs unchanged. Report negative results and ties. Run `make check`.

## What changed while building

- **`Network` has two public methods, `expected` and `draw`.** The interface list left them out, but milestone 1 has to state and draw contacts before `NetworkCell` exists.
- **One formula for expected contacts.** The library adds up every pair, with or without activity weights. The shorter formula for equal activity, pairs times probability, is the test instead of a second code path.
- **Absent people use random numbers too.** Each pair takes one number each day whether or not both are there. Changing one person's schedule then leaves every other pair's contacts as they were.
- **`summarize_edges` came in milestone 2**, because two of the three fixtures there need recurrence.
- **Unknown availability waits for milestone 5.** Milestone 2 asks the study reader to keep it apart from known absence, but that reader is built in milestone 5. Until then `summarize_edges` refuses schedules and visibility that are not True or False.
- **The summary has six entries:** `degree`, `contacts`, `same_group_share`, `prior`, `returned` and `repeat_share`. The eligible prior contacts are `prior`. NaN means that the records cannot say.
- **The preference fixture is in `benchmark.py` only.** Its groups differ from those of the matched comparison, so its rates could not be compared with the others. It answers what the table of models asks of it: whether repeated group choices look like repeated pairs.
- **"Daily shares" are the share on one day.** One day shows whether dependence between days matters. An average of daily shares would be another question.
- **The baseline for new people is calculated, not simulated.** An integral over two random weights gives the average chance exactly, so no set of people has to be drawn to calibrate it.
- **Timing has its own file, `speed.py`.** `benchmark.py` holds the comparisons of mechanisms, as milestone 3 says. The two have different reasons to change.
- **The scoring check of milestone 6 is built**, because it needs no external data. The rest of that milestone is not.
- **The memory check counts two kernels.** Applying a stage makes a second one while the first exists. At 100 groups a process reached 1,655 MiB, twice the 778 MiB of one kernel, so a check of one kernel would have let it pass the budget.

### What the comparisons found

The six false-positive rates in milestone 3 were reproduced within simulation error, with new code and other random numbers, from 4,000 repetitions each (±1.5 points or less):

| Setting                                                | Planned | Built |
| ------------------------------------------------------ | ------: | ----: |
| Even activity, h = 0                                   |    4.8% |  4.0% |
| Uneven activity, frozen roster, h = 0                  |    2.5% |  2.7% |
| Uneven activity, new people, totals matched each time  |    1.5% |  2.2% |
| Uneven activity, new people, baseline fixed in advance |   37.8% | 38.3% |
| Even activity, h = 0.64                                |   30.7% | 31.0% |
| Uneven activity, frozen roster, h = 0.64               |   23.7% | 25.6% |

Two things were not expected. Losing whole person-days made no measurable difference to the naive interval, compared with losing as many contacts one by one. And uneven activity alone raised the share of pairs that meet again from 8% to 27%, with no persistence.

### Testing the tests

42 deliberate mistakes were made one at a time in the library and the study, and the new tests run against each. They caught 40, including swapping the persistence formula, counting contacts twice, letting visibility change who meets, ignoring absence, and starting pairs afresh after a day without records. Two in the study survived at first: engines that always repeated the same side, and a time in the wrong unit. Each now has a test that catches it.

## Testing strategy

Use closed-form checks independent of the implementation and exact enumeration for tiny networks. For each stochastic check preselect seeds and repetition counts. Compare the mean to the analytic target within five Monte Carlo standard errors, with an explicit numerical tolerance for deterministic cases. For synthetic probability checks, pool eligible counts and use independent repetitions as sampling units. For the held-out forecast score, weight valid days equally as specified in milestone 5. Report denominators, simulation error for every estimated bias and rejection rate, and the number of undefined results.

## Risks and Gaps

| Risk                                              | Resolution                                                                                             |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| Hospital data cannot be downloaded or used        | Release the synthetic work after milestone 4. Run the forecast code on invented data only.             |
| The score credits pairs for sociable people       | Combine individual rates on the odds scale, and check the scoring in worlds without pair memory.       |
| A frozen roster makes uneven activity look safe   | Say so beside the result, and add the comparison that draws new people.                                |
| Co-presence is mistaken for a working sensor      | Keep documented presence, evidence of recording and unknown status distinct.                           |
| Schedule and contact releases differ              | Match only documented identifiers within a compatible release. Keep unpublished discrepancies private. |
| Matching one number is mistaken for equivalence   | Distinguish equal expectations, equal summaries and identical data distributions.                      |
| Stable pair differences mimic persistence         | Compare a fixed pair baseline and three-day histories. Interpret h as predictive.                      |
| Matching means hides different sampling rules     | Use within-model contrasts for mechanisms. Check group-level expectations separately.                  |
| Individual habits are mistaken for repeated pairs | Use the group preference fixture and the individual group forecast before crediting pair history.      |
| Future contacts select the roster                 | Require independent schedules and test that withholding later contacts preserves prior forecasts.      |
| Dense kernels dominate sparse edges               | Check group count and memory across workers before benchmarking.                                       |
| Daily aggregation hides encounter order           | Restrict claims to daily pair-days. Do not infer within-day sequences.                                 |
| A hospital model is generalized to riders         | Require a separate exposure model and independent validation for any transit study.                    |

## Assumptions and sources

- [Obadia et al. (2015)](https://doi.org/10.1371/journal.pcbi.1004170) report 590 participants and 85,025 daily proximity interactions. The published analysis and the available files may use different inclusion rules.
- [Duval et al. (2024)](https://doi.org/10.1371/journal.pcbi.1012227) used 28 days between battery changes, including 200 patients and 213 staff with recorded contacts. Their reported missingness uses patient-days and staff-hours. Daily totals alone cannot replicate the hourly calculation. These are comparison points, never target parameters.
- The authors list presence files separately, and their public GitHub copy does not hold them. **Checked on 2026-12-31**, when milestone 5 ran: that copy's README states the admission, discharge and staff-schedule files are in the Pasteur archive alone, and that archive answered every request with `503 Service Unavailable` once its host was allowed. So file availability there, cross-release compatibility and redistribution rights are all still unverified, and the 2015 Figshare release, which states no license, holds contacts without any presence file. Public CI uses only invented fixtures.
- The core synthetic assumptions are fixed groups, binary undirected contacts, scheduled presence, stable pair probabilities and independent pair innovations. Activity can vary by person. The core model omits capacity constraints, spatial movement, social influence and personal preferences for groups. Study fixtures add fixed differences between pairs or preferences for groups separately.

## Review and release decision

First review exposed two issues. Scoring a network as a generic World would violate the engine contract, and daily sensor totals cannot validate hourly schedules. The revised design uses a separate condition and makes hourly checks conditional on a compatible release.

Second review separated scheduled presence from device coverage, specified one-day-ahead evaluation without future activity, and isolated the timing branch's shared files. The synthetic suite can ship on its own. Label the study as descriptive until compatible inputs support evaluation. Claim predictive improvement only for the held-out comparisons actually won. Keep the Rust decision independent of those findings.

The independent review added explicit edge bounds, realized visibility masks, shared-loss tests, a common forecast denominator and a memory check. The added three-day benchmark tests whether persistent pair differences alone can explain apparent recurrence. That review came before the build, when all six milestones were planned.

The engine comparison uses existing [event generators](../../src/socialsim/engine.py) and the [repeat-people study](../../research/repeat_people/README.md) as references. Keep the general habit extension deferred. Revisit it only if the study shows a specific limitation of the simpler models. Report when tracking individual pairs adds little or no predictive value.

Third review, after the timing merge, simulated the plan before any code was written. It confirmed the worked numbers: the three-day histories, the habit formula, the four-person fixture, the matched tables and the kernel memory. It changed four things. The main score had favored pair models in worlds without pair memory. The data audit had blocked work that does not need it. The comparison of uneven activity could not show an effect. Two random numbers per pair would have tied results to the block size. The rules for working beside the timing branch are gone.

Fourth review, of the build, reproduced three faults and all are fixed. A network accepted chances that were almost symmetric, which strong activity could turn into a large error. Records could belong to another number of people than the contacts. The share of returning pairs averaged ratios over draws and was compared with a ratio of averages. It also showed that the revised score still credited pair history in a world with a few very active people, which led to the fitted activity, the committed worlds and the rule for ties. The claim about uneven activity was too broad and now covers counts only.

As of this review, milestones 1 to 4 and the scoring check are built. Milestone 5 and the rest of milestone 6 wait for hospital data.

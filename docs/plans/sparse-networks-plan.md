# Sparse generation of daily social contacts

**Status:** 📋 Not started (2026-12-31). Follows [PR #3](https://github.com/edwardpyang/behavior-modeling/pull/3), reviewed at [26b6498](https://github.com/edwardpyang/behavior-modeling/tree/26b649871eac5b6cf92eb9a41e7ee79d3f654982).

## Goal

Use graph-tool to accelerate daily contact generation while preserving the distribution of histories and records produced by `Network`. Decide whether to ship the optional backend by timing complete SocialSim experiments, including exact expected counts.

## Scope and decision

- Keep NumPy's `Network` as the default, reference and replay path. Offer one explicit accelerator, `SparseNetwork`, backed by graph-tool. Existing installs, configurations and saved results stay usable without graph-tool.
- Give graph-tool one job, sampling fresh binary, undirected proposals. SocialSim owns attendance, persistence of both contacts and noncontacts, reproducibility, expected counts, observation and scoring.
- Defer a second sparse sampler, automatic backend selection, Rust, GPU acceleration and changes to the observation kernel. Continue independently of the [contact network plan](contact-networks-plan.md)'s external data audit and forecasts. Use synthetic fixtures only.

### Why graph-tool?

The scratch prototype used graph-tool 4.8 on one CPU thread. It included changing attendance, run tracking and conversion to sorted `DailyEdges`. All fixtures below were invented, with eight groups, 28 days and persistence 0.64. Times are medians of three fresh-process draws and memory is the highest process peak across those draws, except for the last row, which has one draw. Timings exclude interpreter startup, imports, observation and expectations.

|  People | Attendance and activity | Backend     |    Draw | Peak RSS |
| ------: | ----------------------- | ----------- | ------: | -------: |
|   2,000 | 70%, Gamma              | Dense NumPy | 3.748 s |  124 MiB |
|   2,000 | 70%, Gamma              | graph-tool  | 0.192 s |  125 MiB |
|  10,000 | Full, unit              | graph-tool  | 0.547 s |  196 MiB |
|  10,000 | 70%, Gamma              | graph-tool  | 0.555 s |  162 MiB |
| 100,000 | Full, unit              | graph-tool  | 5.850 s |  873 MiB |
| 100,000 | 70%, Gamma              | graph-tool  | 9.302 s |  536 MiB |

For 2,000 people, the within-group and between-group probabilities were 0.016 and 0.004. Larger cases used a 4:1 ratio calibrated to ten expected contacts per person per day with full attendance and unit weights. The weighted cases kept those base probabilities, drew fixed Gamma activity (shape 0.5, scale 2) and sampled attendance independently by person and day. Actual output sizes differ.

At 2,000 people the dense median divided by the graph-tool median was 19.5×. A custom NumPy prototype was faster with full attendance and unit weights at 100,000 people (5.08 s), but covered only uniform activity. Choose graph-tool to cover both cases with one sampler. Recheck the choice after integration.

In a separate 10,000-person weighted run with one full-day recording outage and 80% retention, drawing, recording and aggregating took 0.76 s. `truth()` took 10.61 s and `recorded()` took 9.51 s. The [runner](../../src/socialsim/experiment.py) computes those expectations once per cell per run. Their cost matters most for short experiments. The 100,000-person memory result covers generation alone. None of these exploratory results meets the release gate by itself.

## Architecture

```text
src/socialsim/sparse_network.py                NEW  SparseNetwork, schedule, runs and exact class totals
src/socialsim/_graph_tool.py                   NEW  lazy import, version checks, seeding and proposal conversion
src/socialsim/network.py                       MOD  share the existing pair-probability calculation
src/socialsim/__init__.py                      MOD  export after validation
tests/test_sparse_network.py                   NEW  reference, distribution, schedules, expectations and replay
tests/test_graph_tool.py                       NEW  dependency isolation, native sampler and seed checks
tests/test_network_observation.py              MOD  add sparse cases to the observation checks
tests/test_network_metrics.py                  MOD  experiment, scoring and worker checks
.github/workflows/ci.yml                       MOD  separate pinned graph-tool job alongside base tests
research/contact_networks/sparse_speed.py      NEW  paired performance comparisons
research/contact_networks/test_sparse_speed.py NEW  workload definitions, memory limits and reporting
research/contact_networks/README.md            MOD  measurements and reproduction command
docs/design.md, README.md, AGENTS.md            MOD  optional installation, guarantees and limits
docs/plans/sparse-networks-plan.md              MOD  milestone status and validation record
```

## Public interfaces

Use one frozen dataclass `SparseNetwork(Network)` with the inherited constructor and these overrides. Keep it a drop-in input to `NetworkCell`, which already calls `network.draw` and `network.expected`. This is a generation strategy for the same model. No new `Engine`, runner, pipeline or scoring implementation.

```python
SparseNetwork(groups: tuple[str, ...], group: Array, present: Array,
              probability: Array, persistence: float = 0.0, *,
              activity: Array | None = None)
SparseNetwork.draw(self, generator: Generator, block: int = BLOCK_PAIRS) -> DailyEdges
SparseNetwork.expected(self, visibility: Array | None = None) -> Array
```

- `group[N]`, `present[D,N]`, `probability[G,G]`, optional `activity[N]` and optional `visibility[D,N]` keep their existing meanings. Expected counts have shape [D,G,G]. Edge arrays have length E and retain D and N. Split each cross-group contact evenly between orientations.

- Existing public signatures and all callers stay unchanged. Use frozen `init=False` fields for the sparse algorithm version and tested graph-tool version so the [manifest serializer](../../src/socialsim/manifest.py) records them. Verify the installed version against the recorded version in each process. Keep native objects out of dataclass fields and pickle payloads. Test `dataclasses.replace` and existing dense checksums.

- Extract the weighted probability calculation into a private NumPy helper for dense pairs, sparse run lengths and class expectations. Preserve endpoint evaluation order, exact zero and one, and the all-ones shortcut. Verify old draws and subsequent generator state.

- Validate a positive `block`. It can limit SocialSim's processing chunks. graph-tool builds a whole day's proposal graph, so document that `block` cannot bound its memory. Chunking must leave results unchanged.

- Keep `NetworkCell.draw_edges` responsible for sampling visibility and retention after the full latent history. It already validates coverage and uses `Pipeline.kernel()`. Never use recorded edges to decide which latent pairs return.

## Sampling design

### 1. Sample one fresh graph per day

Load graph-tool lazily on explicit sparse use. Support a pinned, tested Linux environment first. Document the exact installation source, native requirements and version. Verify the environment in a dedicated job using the real package. Keep NumPy and SciPy as the only required runtime dependencies. Base imports, tests and dense runs must work with graph-tool absent. A missing, incompatible or unloadable installation must give an actionable error explaining how to use `Network` or install the tested backend. Never silently switch algorithms.

For each day, call [generate_maxent_sbm](https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.generation.generate_maxent_sbm.html) on the **full roster** in stable person order. Set `directed=False`, `multigraph=False`, `self_loops=False`, `parallel=False` and `probs=False`. Pass the group vector as `b` and fixed activity as `out_theta` (omit for unit activity). Use the same weights on both ends. Do not fit degrees or normalize the weights.

For a base probability q strictly between zero and one, pass group odds q/(1−q) as `mrs`. With endpoint weights a and b, the resulting edge probability is abq/(1−q+abq), exactly the model's fresh probability p in real arithmetic. Verify against independent log-odds calculations and the pinned package. Do not pass q itself as odds or combine `probs=True` with activity.

- Set entries for q = 0 and q = 1 to zero in the native matrix. Emit all distinct pairs for q = 1 in bounded chunks separately. Include those proposals in the canonical ordering. Skip an entirely zero native matrix. Never form infinite odds or clip an extreme weight to force a fit.
- Check numeric range before native calls using group extrema, including intermediate products and odds. Reject unsafe cases with guidance to use the dense reference. Test extreme but finite values, zero and one, near-boundary probabilities, empty groups and singletons. Preserve every original person ID and group index.
- Extract endpoints from the graph, order each pair by ID and sort by pair code. Fail on duplicates, loops or invalid IDs. Use checked 64-bit arithmetic for pair and day codes, including the 100,000-person case. Keep isolates and empty days. Discard native graphs before generating the next day. Store only the current proposals, active runs and the output being assembled.

### 2. Keep pair history across days

Let p be the pair's fixed fresh probability and h be persistence. Preserve the transition law from `Network.draw`.

| State before today                           | Contact probability today |
| -------------------------------------------- | ------------------------: |
| Either person absent today                   |                         0 |
| First eligible day or back after absence     |                         p |
| Both present both days, no contact yesterday |                  (1 − h)p |
| Both present both days, contact yesterday    |              h + (1 − h)p |

Use proposals at probability p over the **full roster**, independent of attendance. For each proposal, generate an independent start mark and a run length before inspecting eligibility. Iterate days in order. Track only active pairs and the end of each run.

1. On absence discard the run. On first eligibility accept a proposal directly. For a pair that was eligible yesterday but did not meet, accept a proposal with independent probability 1 − h.
1. For a pair that met yesterday, ignore today's proposal even if its run has just expired. Continue the run if its end has not been reached. A run starting on day t with length L covers days t through t + L − 1. If still present, the pair must miss day t + L and can restart on day t + L + 1.
1. A run includes its start day. Its length is geometric with stop probability (1 − h)(1 − p), capped at the calendar end. A zero stop probability lasts until absence or the end of the calendar. A day without observation leaves the latent run untouched.

A run survives one more eligible day with probability h + (1 − h)p. The geometric distribution is memoryless, so knowing the run's age gives no additional predictive information. Allowing a second attempt on the expiry day would inflate this probability. The extra start mark preserves persistent **noncontacts**, including when h = 1.

### 3. Reproducibility and process isolation

The [dense implementation](../../src/socialsim/network.py) consumes one uniform per pair-day. Preserve that contract for `Network`. Require agreement in distribution between backends. Within a pinned backend require exact replay.

1. Draw four unsigned 32-bit words once from the supplied generator and pack them in little-endian word order. The parent already encodes repetition and scope. Use that key with `rng.stream`, repetition zero and separate versioned names for proposals, starts and durations. Draw a fixed vector of D native seeds from the proposal stream before consulting attendance.
1. Use positive native seeds from 1 through 2³²−1 inclusive. For example, draw in `[0, 2**32 - 1)` and add one as a Python integer. Preserve user seed zero at SocialSim's boundary. [seed_rng(0)](https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.seed_rng.html) uses system entropy. In the tested 4.8 build, positive seeds differing by 2³² produced identical samples. Draw each day’s seed separately so a single seed collision does not force matching proposals on all subsequent days. Document the finite native seed space.
1. Reseed immediately before each serial native call. graph-tool uses shared RNG state within a process. Serialize the seed and sample together in the adapter, document the side effect for external graph-tool users and support process workers. Avoid concurrent third-party graph-tool work in the same process. Import and initialize in each worker. Do not share graphs, locks or native RNG objects through a cell.
1. Consume start and duration marks in sorted proposal order, including ignored and absent pairs. Use a fixed draw layout independent of `block`, prior runs, schedule and recording rules. Changing one schedule must leave every unrelated latent pair bit-identical. Changing visibility or retention must leave all latent pairs bit-identical.
1. Pin versions and record serial sampling and the seed scheme with the algorithm version. Verify worker counts, reordered cells and common random numbers on and off within each mode. Across backends, matching user seeds do not imply matching edge lists.

### 4. Expected counts

For unit activity, aggregate weights w = presence × visibility (visibility defaults to one). Let S be the sum of w in a group on a day. For two groups a and b, write p × S_a × S_b / 2 into each orientation. For a diagonal use p × sum of w_i × w_j over i < j. Compute the latter with a running prefix sum to avoid cancellation. This takes O(D(N + G²)) work. Test the equivalent identity (S² − sum of w²)/2 independently.

For repeated equal weights, apply the same calculation to exact (group, activity) classes and sum into the original groups. Two different activity classes from one group contribute their entire cross total to its diagonal. Use the shared probability helper for their exact p. Never round or bin distinct weights to speed up this calculation.

Let K count nonempty exact classes. Use class aggregation when K² ≤ N + G². Otherwise retain the exact blocked pair sum from `Network.expected`. Report which path ran. Avoid any dense N × N allocation. This fallback can still be quadratic. Time `truth()` and `recorded()` separately from draws and include them in full-study measurements. No approximate truth in the runner.

## Implementation order

Each milestone ends with `make check`. Run affected network tests separately after stream or worker changes. Record pass counts, failures and skips with reasons. Update the dated status in the same change as each implementation milestone and retain the original line in italics. All timing fixtures use invented people.

### Milestone 1. Protect dense replay and isolate the dependency

Freeze dense outputs, generator state and manifest checksums. Extract the shared probability helper. Add a private adapter, version check and installation instructions. Provision a pinned graph-tool 4.8 job on Linux with Python 3.12, testing the actual installation path in a clean environment. Verify the normal environment still installs and runs without native graph dependencies. Keep the new class private.

**Exit check.** Test missing imports, shared-library load failures and unsupported versions. Require the native job to fail if the package is missing or required integration tests are skipped. While this PR targets a feature branch, run the same checks explicitly because the current workflow triggers only on main. Compare dense fixtures with and without the optional package. Run `make check`.

### Milestone 2. Validate fresh proposals

Implement the odds mapping, exact boundaries, numeric checks, native seed derivation and canonical conversion. Test unit, repeated and continuous weights before adding persistence. Check against direct probabilities on small, unbalanced and interleaved groups and independently enumerate deterministic edges.

**Exit check.** Verify empirical marginals and joint outcomes, including two edges sharing a person. Check absent group codes, isolates, zero edges, certain edges, seed zero at the public boundary, native seed limits and pair codes above 2³¹. Verify seeded replay after unrelated native draws. Run `make check`.

### Milestone 3. Integrate schedules, persistence and recording

Implement the frozen sparse subclass and full-roster run tracking with inherited dense expectations initially. Reuse the existing recording fixtures. Test partial observation, independent pair retention and whole-day outages, including a day when nobody is present.

**Exit check.** Compare all five-day histories with the reference law below. Test a proposal on an expiry day, re-entry at h = 1, one changed schedule, identical latent histories under different recording rules and replay with block sizes 1, 7 and the default. Verify pickling, worker counts, cell order and manifests with an actual `Experiment`. Run `make check`.

### Milestone 4. Reduce expectation and output costs

Implement exact aggregation for equal activity classes. Keep blocked exact expectations for distinct weights. Measure `truth()` and `recorded()` separately and report the number of repetitions over which their cost is shared. Profile the overlapping allocations when converting proposals to `DailyEdges`, validating records and retaining both histories. Release temporary buffers promptly. Use compact staging arrays only after checking the ID range and preserve the output dtype and validation.

**Exit check.** Compare every expected cell against direct enumeration and the dense model. Include repeated levels within a group, zero exposure, one visible person and unequal visibility weights. Verify the equal-weight path avoids pair enumeration. Preflight output memory and test refusal of oversized benchmark cases. Run `make check`.

### Milestone 5. Measure the crossover and decide on release

Add the benchmark and its small CI tests. Reuse the existing [speed study](../../research/contact_networks/speed.py) for comparable cases. Record hardware, dependency versions, seed, process and worker counts, input sizes, expected degree, exact class count, expectation method, proposal counts, eligible proposals, latent and recorded edges, elapsed time and peak resident memory. Run large cases manually in fresh processes. Keep CI small and free of wall-clock assertions.

|             People | Workload                                                              | Purpose                                     |
| -----------------: | --------------------------------------------------------------------- | ------------------------------------------- |
|      400 and 2,000 | Eight groups, 28 days, h = 0.64, within 0.08, between 0.02            | Compare with the dense benchmark            |
|              2,000 | Same design with both probabilities divided by five                   | Primary sparse workload                     |
| 10,000 and 100,000 | Eight groups, 28 days, mean degree 10                                 | Check scaling at constant output per person |
|   2,000 and 10,000 | Fixed activity levels, continuous Gamma weights, absences and outages | Identify proposal and expected-count costs  |
|            100,000 | 70% attendance, Gamma weights, one draw if within budget              | Stress-test weighted generation separately  |

Use Gamma shape 0.5 and scale 2 and independent 70% attendance for the weighted comparison. Use full attendance and unit activity in the primary 2,000-person comparison. For fixed mean degree use the same 4:1 within-to-between probability ratio and solve for the common scale from eligible pair counts. Keep constant presence and unit weights for the primary scaling run. Vary h over 0, 0.64 and 1 at the smaller sizes. Include a high-density control. Count latent draws and recorded results separately.

- Use one warm-up and at least seven paired timed runs per feasible comparison. Report the single weighted 100,000-person stress draw separately, without a speedup estimate. For the primary end-to-end case use 10 repetitions per run, two workers and 80% independent pair retention with `SameGroupShare`. For scaling cases use one repetition per run. Alternate backend order. Report median and interquartile range, median paired dense-to-sparse time ratio and a 95% percentile interval from 10,000 bootstrap resamples of whole timing pairs. Keep setup, draws, observation, aggregation, expected counts and scoring visible. Also measure an end-to-end `Experiment` with the same estimator, worker count and number of repetitions. Include the dense baseline wherever feasible.
- Start with one worker and repeat the primary case with two. Use a proposed 1 GiB peak per process and ten minutes per benchmark case, consistent with the earlier study's resource limits. Preflight native graphs, sorted proposals, output and validation copies, both latent and recorded histories, both kernel copies and process overhead. Measure peak RSS in fresh processes including workers. Label generation-only runs separately when a complete run does not fit. Stop or skip cases that exceed the limit, report why and give no speedup for unmeasured baselines. At 100,000 people there are 4,999,950,000 possible pairs each day. Do not allocate a dense pair index or time a full dense run just to fill a table.
- Proposed release criterion for the opt-in implementation is a median paired end-to-end speedup of at least 2× on the primary sparse workload, with the paired 95% interval for speedup above one, the primary memory check passing, verified optional installation, unchanged dense replay and all statistical checks passing. If it misses, keep the benchmark results and defer the public export. Keep the dense default regardless of the result.
- If runtime still exceeds the study budget, profile the dominant operation. Consider Rust for irregular index or merge work and GPU batching for large independent numerical workloads. Include transfer and allocation costs in any later comparison. A separate decision is required before adding a backend.

**Exit check.** Publish the exact environment, command, results, skips, limitations and decision. If the criteria pass, export `SparseNetwork`, document a runnable example and verify existing examples remain unchanged. Run `make check`.

## Testing strategy

**An independent reference.** Compare a direct two-state transition enumeration with an enumeration of possible start and end days. For p in {0, 0.1, 0.4, 1}, h in {0, 0.64, 1} and all 32 five-day eligibility masks, compare probability mass for every binary history using rational arithmetic. A scratch check agreed on all 384 parameter and schedule combinations. This verifies the proposed law. The implemented sampler must also pass statistical tests.

**Sampling checks.** Preselect the seed and sample sizes. Start with 10,000 independent repetitions on tiny fixtures for the main moment checks. Use exact assertions for deterministic outcomes. For nondegenerate moments require agreement with analytic values within five Monte Carlo standard errors plus a documented floating-point tolerance. Use an exact binomial check for rare events where the normal approximation is unreliable. Report simulation error and failures. Investigate discrepancies before changing thresholds.

**Dependence checks.** Confirm independence of latent pairs sharing one endpoint when activity is fixed, and correlated recording loss when the shared endpoint is hidden. Verify that h changes return frequencies while leaving daily marginal counts unchanged. Pool return numerators and eligible prior counts across draws, compute ratio uncertainty using independent repetitions, and count empty denominators. Compare same-group estimates, undefined results and naive interval exclusion rates against the dense reference with simulation uncertainty.

**Replay checks.** Require bit-identical sparse draws for each permitted block size, fixed-seed reruns and worker settings within a pinned environment. Compare probability laws across backends using independent named streams. Confirm dense fixtures and saved configuration checksums stay unchanged.

## Risks and Gaps

| Risk                                                        | Resolution                                                                                                         |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Optional native dependencies break the base installation    | Keep imports lazy. Test clean base and pinned accelerated environments separately.                                 |
| Raw probabilities or normalized weights give the wrong law  | Use group odds and untouched activity. Check analytic pair probabilities and deterministic blocks.                 |
| Global native RNG state makes results depend on scheduling  | Seed each serial call inside the process lock. Test zero, intervening calls, reordered cells and multiple workers. |
| A second chance on an expiry day biases persistence         | Reserve that day as a noncontact and test complete histories.                                                      |
| Attendance shifts draws for unrelated pairs                 | Generate and mark proposals before testing eligibility. Measure wasted work at low attendance.                     |
| Exact expectations dominate short runs                      | Aggregate repeated classes and report the cost of the quadratic fallback for continuous weights.                   |
| Whole-day graphs, output copies and recording exceed memory | Preflight each stage, monitor actual peaks, stop oversized trials and separate generation from full-run claims.    |
| Dense blocks or extreme activity defeat acceleration        | Include a dense control and numerical guards. Keep the reference explicitly selectable.                            |
| Native versions change replay                               | Record and verify versions, preserve existing dense manifests and test replay in a pinned environment.             |

## Assumptions and sources

- Group membership, activity and probabilities stay fixed during a draw. Attendance is known. The model has no capacity constraint, distance rule or influence between pairs. These are the assumptions of the [current network](../../src/socialsim/network.py).

- The [graph-tool model documentation](https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.generation.generate_maxent_sbm.html) describes independent Bernoulli edges for the simple graph. The prototype used the 4.8 build on Linux x86-64 with Python 3.12 and serial sampling. Verify the [installation route](https://graph-tool.skewed.de/installation.html) and behavior of the pinned build before expanding platform support.

- Timing evidence comes from scratch simulations only. The prototype used one native seed per draw. The proposed daily reseeding, version checks and memory controls need fresh measurements. Fixed density still gives quadratic expected output. The experiment can also spend quadratic time in exact expectations.

- These experiments check a generator under known inputs. They cannot distinguish two underlying mechanisms with the same recorded distribution.

## Review notes

The first proposal implemented geometric skipping and activity buckets in NumPy. The revised design delegates fresh proposals to graph-tool and keeps temporal logic in SocialSim. A second review identified the zero-seed behavior, repeated native samples for some wide seeds, and the need to separate generation memory from full experiment memory. The tests and release criteria above cover these issues. The run-length construction still reserves the expiry day and draws marks before consulting attendance.

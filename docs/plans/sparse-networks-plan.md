# Sparse generation of daily social contacts

**Status:** 📋 Not started (2026-12-31). Follows [PR #3](https://github.com/edwardpyang/behavior-modeling/pull/3), reviewed at [26b6498](https://github.com/edwardpyang/behavior-modeling/tree/26b649871eac5b6cf92eb9a41e7ee79d3f654982).

## Goal

Implement an opt-in NumPy sampler for sparse social contacts, preserving the probability law of `Network`. A future Rust or CuPy implementation should be able to generate a whole history without changing `NetworkCell`, the recording pipeline or scoring.

## Scope and decision

- Keep dense `Network` as the default and replay reference. Use `SparseNetwork` explicitly. Keep NumPy and SciPy as the only runtime dependencies.
- Own the weighted proposal sampler and the temporal model. Keep graph-tool as an optional external comparison for synthetic benchmarks. No graph-tool installation, global seeding or native import belongs in the library.
- Defer automatic selection, a backend registry, native builds, GPU transfers and changes to the recording kernel. Profile each stage first. Work independently of the [contact network plan](contact-networks-plan.md)'s external data audit and forecasts.
- `Epidemic` will not get faster from this. It never calls `Network.draw`, because it draws only pairs with an infected person. It uses `Network.chance`, whose results must stay the same.

### Earlier prototype measurements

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

At 2,000 people the dense median divided by the graph-tool median was 19.5×. A custom NumPy prototype was faster with full attendance and unit weights at 100,000 people (5.08 s), but covered only uniform activity. The main outstanding question is how fast NumPy can sample unequal activity. Compare the new implementation against the dense reference before drawing conclusions from those historical timings.

In a separate 10,000-person weighted run with one full-day recording outage and 80% retention, drawing, recording and aggregating took 0.76 s. `truth()` took 10.61 s and `recorded()` took 9.51 s. The [runner](../../src/socialsim/experiment.py) computes those expectations once per cell per run. Their cost matters most for short experiments. The 100,000-person memory result covers generation alone. None of these exploratory results meets the release gate by itself.

## Architecture

```text
src/socialsim/sparse_network.py                NEW  SparseNetwork, backend boundary and exact class expectations
src/socialsim/_sparse_numpy.py                 NEW  sampling, thinning, temporal state and output packing
src/socialsim/network.py                       MOD  share the existing pair-probability calculation
src/socialsim/__init__.py                      MOD  export after validation
tests/test_sparse_network.py                   NEW  distributions, schedules, expectations, backend contract and replay
tests/test_network_observation.py              MOD  add sparse cases to the observation checks
tests/test_network_metrics.py                  MOD  experiment, scoring and worker checks
research/contact_networks/sparse_speed.py      NEW  paired performance comparisons
research/contact_networks/test_sparse_speed.py NEW  workload definitions, memory limits and reporting
research/contact_networks/README.md            MOD  measurements and reproduction command
docs/design.md, README.md, AGENTS.md            MOD  selection, replay guarantees and limits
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

- No existing public signature changes. No caller needs migration. Include backend identity and algorithm version in sparse manifests and keep dense configuration checksums unchanged. Exercise dataclass replacement, pickling and worker replay.

- Validate positive block sizes and check that all day and pair codes fit in signed 64 bits. A block controls temporary processing chunks. It cannot limit the size of the returned history.

- Leave recording entirely to `NetworkCell.draw_edges`. Use `Pipeline.kernel()` for retention, even when an outage hides every contact.

### Backend boundary for NumPy, Rust and CuPy

Use a private protocol for a whole draw. Pass contiguous group IDs [N], attendance [D,N], base probabilities [G,G], optional fixed weights [N], persistence, a draw key and a positive block size. Return three host integer arrays of length E ordered by day and endpoints. Wrap those arrays in `DailyEdges` exactly once. A worker carries a small immutable backend descriptor. Avoid live device contexts, foreign pointers and Python callbacks across this boundary.

Use this private contract with NumPy as its only initial implementation.

```python
_Sampler.draw(self, group: Array, present: Array, probability: Array,
              persistence: float, activity: Array | None, key: int,
              block: int) -> tuple[Array, Array, Array]
```

Use read-only inputs in C order. Specify int64 IDs, boolean presence and float64 probabilities. Preserve the reference arithmetic for activity weights and test dtype conversions explicitly. Pack the key as a 128-bit unsigned little-endian integer. A native wrapper can pass the same four words without truncation. Return owned arrays for day, left and right, with left < right, no duplicates, and no invalid or absent endpoints. The caller retains D and N even for an empty result. Use the existing `check_seen` against attendance to reject contacts involving absent people. Include validation in timings.

Store a frozen sampler descriptor with the backend name and algorithm version as a non-init dataclass field on `SparseNetwork`. Use the existing manifest serializer. Changing the algorithm version must change the sparse checksum while leaving dense configurations unchanged.

### Future acceleration decisions

| Path          | When to revisit                                                                     | Requirements before adoption                                                                                                                                                                                                                                             |
| ------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Rust via PyO3 | Profiling points to rank selection, irregular branching, merging or sorting on CPU. | Borrow contiguous inputs for one draw, release the GIL while working on owned or safely borrowed data, return owned buffers and translate errors to Python exceptions. Include conversion, build and wheel costs.                                                        |
| CuPy          | Large batches of independent numerical work dominate and fit device memory.         | Upload inputs once per draw, keep proposals, masks and active runs on device, and return only the final arrays. Include host transfers, allocation, synchronization and peak device memory. Avoid per-day Python callbacks and device-to-host scalar reads in hot loops. |

Keep exact expectations behind the separate `expected` method. If the distinct-weight fallback dominates, profile that calculation before porting the draw. A future backend must pass the same distribution, recording and replay tests, report versions and precision, and beat the measured NumPy baseline end to end on its target workload. Require no Rust or GPU tooling to install or test NumPy. No hardware backend is part of these milestones.

## Sampling design

### 1. Sample exchangeable blocks

Partition people by group and base-two activity exponent. Keep stable IDs within each bucket. Each pair of buckets has a rectangle of possible pairs, or an upper triangle within a bucket. Index each unordered pair once. Avoid enumerating all pairs, even for many different activity levels. Batch bucket combinations where necessary.

For each block of M possible pairs, compute an upper bound U on their contact probabilities using the largest activity in each bucket. For a base probability q strictly between zero and one, use the reference calculation `expit(logit(q) + log(activity_i) + log(activity_j))`. Take the larger result of both endpoint orders, round outward, preserve exact zero and one, and check the bound before thinning. Larger bounds add work but leave the law intact.

Draw K from Binomial(M, U) and choose K distinct ranks uniformly without replacement. For any particular subset of size k, the binomial mass divided by the number of subsets is U^k(1−U)^(M−k). Thus proposal indicators are independent Bernoulli draws even though the ranks are distinct. Decode by division and remainder or triangular row starts. Accept each candidate with probability p/U using its exact endpoint probability p. Skip U = 0, and enumerate U = 1 in chunks. Batch singleton selections and decode multiple blocks together to avoid a Python loop for every pair. Bound temporary memory for rank selection as well as decoding. Sort accepted pairs by stable IDs. Never assume the bound itself is the pair probability.

**Bound rank selection before decoding.** Even a sparse result can exhaust memory if selection builds a permutation of all M ranks. Partition oversized rank ranges into fixed, disjoint intervals before drawing counts. For each interval draw an independent binomial count using its own length and the same U, select distinct local ranks and add its starting offset. Independence across intervals preserves the Bernoulli law. Assigning equal quotas to intervals would distort the distribution.

Fix the maximum interval size and number of intervals processed together in the algorithm version. Budget for selection scratch space even when every rank is chosen. Use the caller's `block` only to slice work within this fixed layout. Process accepted pairs in canonical order before assigning temporal marks. Report interval and candidate counts alongside runtime.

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

### 3. Reproducibility

Validate the inputs before advancing the parent stream. For each valid draw take exactly 16 bytes once via `generator.bytes(16)` and interpret them as a little-endian unsigned integer. Do this even for seed zero, a calendar with nobody present or a model with zero possible contacts. The parent stream already identifies the repetition and scope. Use this key with `rng.stream` at repetition zero and separate versioned names for proposals, thinning, starts and durations. Keep all draws independent of worker ID, block size and recording. Consume marks before filtering on attendance or history. Changing one person's schedule must leave every unrelated latent pair bit-identical.

The [recording code](../../src/socialsim/network_observation.py) reuses the parent generator for visibility and retention. Extra draws from that generator can change the records even when the latent contacts match. Compare the next parent values against an independent copy advanced by exactly 16 bytes. With two test samplers that return identical edges but consume different amounts of private randomness, require identical visibility and recorded edges. When the latent histories differ, recorded edges need not align.

Freeze the ordering of bucket pairs and the random batch layout within a backend version. Use no global RNG. Require exact replay within a pinned environment, including when workers or cell ordering change. Require statistical agreement across different backends. Keep the existing dense random stream unchanged.

### 4. Expected counts

For unit activity, aggregate weights w = presence × visibility (visibility defaults to one). Let S be the sum of w in a group on a day. For two groups a and b, write p × S_a × S_b / 2 into each orientation. For a diagonal use p × sum of w_i × w_j over i < j. Compute the latter with a running prefix sum to avoid cancellation. This takes O(D(N + G²)) work. Test the equivalent identity (S² − sum of w²)/2 independently.

For repeated equal weights, apply the same calculation to exact (group, activity) classes and sum into the original groups. Two different activity classes from one group contribute their entire cross total to its diagonal. Use the shared probability helper for their exact p. Never round or bin distinct weights to speed up this calculation.

Let K count nonempty exact classes. Use class aggregation when K² ≤ N + G². Otherwise retain the exact blocked pair sum from `Network.expected`. Report which path ran. Avoid any dense N × N allocation. This fallback can still be quadratic. Time `truth()` and `recorded()` separately from draws and include them in full-study measurements. No approximate truth in the runner.

## Implementation order

Each milestone ends with `make check`. Run affected network tests separately after stream or worker changes. Record pass counts, failures and skips with reasons. Update the dated status in the same change as each implementation milestone and retain the original line in italics. All timing fixtures use invented people.

### Milestone 1. Preserve the reference and define the boundary

Freeze dense output, generator state and manifests. Use `Network.chance` for the chance of a contact between two people; it is the shared probability helper. Do not write a second one. Define the whole-history adapter. Keep the new path internal until validated.

**Exit check.** Use a test sampler to verify a single call for a full history, noncontiguous input handling, input immutability, key byte order and output ownership. Exercise empty results, repeated pairs, unsorted edges, absent endpoints and unequal lengths. Check dense fixtures, manifest checksums, invalid block sizes and overflow guards. Run `make check`.

### Milestone 2. Generate weighted proposals

Implement bucket construction, rank sampling and thinning. Include interleaved groups, empty groups, singleton buckets, unit activity, continuous weights, extreme odds and deterministic blocks.

**Exit check.** Compare rank decoding with exhaustive small examples and high ranks above 2³¹. Test sizes just below, at and above the interval limit, the last partial interval and U equal to zero or one. Check upper bounds, distinct pairs, analytic marginals and joint outcomes within and across intervals, including pairs sharing an endpoint. Run `make check`.

### Milestone 3. Integrate schedules, persistence and recording

Add run tracking, independent marks and observation checks. Derive the draw key once at the boundary. Keep all other sampling decisions inside the backend.

**Exit check.** Compare the history law below, including expiry, re-entry, h = 1 and outages. Check parent stream advancement, blocks 1, 7 and the default, independent schedule changes and altered recording. Compare one and multiple workers with reordered cells in each mode of `common_random_numbers`. Run `make check`.

### Milestone 4. Reduce expectation and output costs

Implement exact aggregation for equal activity classes. Apply the class-count cutoff even when some activity levels repeat. Measure `truth()` and `recorded()` separately and report the number of repetitions over which their cost is shared. Profile the overlapping allocations when converting proposals to `DailyEdges`, validating records and retaining both histories. Release temporary buffers promptly. Use compact staging arrays only after checking the ID range and preserve the output dtype and validation.

**Exit check.** Compare every expected cell against direct enumeration and the dense model. Include repeated levels within a group, zero exposure, one visible person and unequal visibility weights. Verify the equal-weight path avoids pair enumeration. Test both sides of the cutoff. For example, 40 people, 3 groups and 8 occupied classes give 64 > 49, so a repeated-weight fixture can legitimately take the pair path. Preflight output memory and test refusal of oversized benchmark cases. Run `make check`.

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
- Start with one worker and repeat the primary case with two. Use a proposed 1 GiB peak per process and ten minutes per benchmark case, consistent with the earlier study's resource limits. Preflight bucket tables, sorted proposals, output and validation copies, both latent and recorded histories, both kernel copies and process overhead. Measure parent and largest individual worker peak RSS separately in fresh processes. A parent-only reading cannot pass a multi-worker memory check. Report combined peak memory separately if measured concurrently. Label generation-only runs separately when a complete run does not fit. Stop or skip cases that exceed the limit, report why and give no speedup for unmeasured baselines. At 100,000 people there are 4,999,950,000 possible pairs each day. Do not allocate a dense pair index or time a full dense run just to fill a table.
- Proposed release criterion for the opt-in implementation is a median paired end-to-end speedup of at least 2× on the primary sparse workload, with the paired 95% interval for speedup above one, the primary memory check passing, unchanged dense replay and all statistical checks passing. If it misses, keep the benchmark results and defer the public export. Keep the dense default regardless of the result.
- If runtime still exceeds the study budget, profile the dominant operation. Consider Rust for irregular index or merge work and GPU batching for large independent numerical workloads. Include transfer and allocation costs in any later comparison. A separate decision is required before adding a backend.

**Exit check.** Publish the exact environment, command, results, skips, limitations and decision. If the criteria pass, export `SparseNetwork`, document a runnable example and verify existing examples remain unchanged. Run `make check`.

## Testing strategy

**An independent reference.** Compare a direct two-state transition enumeration with an enumeration of possible start and end days. For p in {0, 0.1, 0.4, 1}, h in {0, 0.64, 1} and all 32 five-day eligibility masks, compare probability mass for every binary history using rational arithmetic. A scratch check agreed on all 384 parameter and schedule combinations. This verifies the proposed law. The implemented sampler must also pass statistical tests.

**Sampling checks.** Preselect the seed and sample sizes. Start with 10,000 independent repetitions on tiny fixtures for the main moment checks. Use exact assertions for deterministic outcomes. For nondegenerate moments require agreement with analytic values within five Monte Carlo standard errors plus a documented floating-point tolerance. Use an exact binomial check for rare events where the normal approximation is unreliable. Report simulation error and failures. Investigate discrepancies before changing thresholds.

**Dependence checks.** Confirm independence of latent pairs sharing one endpoint when activity is fixed, and correlated recording loss when the shared endpoint is hidden. Verify that h changes return frequencies while leaving daily marginal counts unchanged. Pool return numerators and eligible prior counts across draws, compute ratio uncertainty using independent repetitions, and count empty denominators. Compare same-group estimates, undefined results and naive interval exclusion rates against the dense reference with simulation uncertainty.

**Replay checks.** Require bit-identical sparse draws for each permitted block size, fixed-seed reruns and worker settings within a pinned environment. Compare probability laws across backends using independent named streams. Confirm dense fixtures and saved configuration checksums stay unchanged.

## Risks and Gaps

| Risk                                                 | Resolution                                                                             |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Activity rounding breaks thinning                    | Use both endpoint orders, check the bound and test extreme weights.                    |
| A pair restarts on the expiry day                    | Reserve that day as a noncontact and test complete histories.                          |
| Absences shift unrelated draws                       | Sample and mark the full roster before eligibility checks.                             |
| Too many buckets or a dense graph erases speed gains | Benchmark uneven activity and dense controls. Retain explicit dense selection.         |
| Exact expectations dominate short runs               | Aggregate repeated classes and expose the quadratic fallback.                          |
| Output and observation exceed the generation budget  | Check each phase separately and skip oversized trials with a reason.                   |
| Native code or device transfers change semantics     | Test the same contract and include all transfer costs before adopting another backend. |

## Assumptions and sources

- Group membership, activity and probabilities stay fixed during a draw. Attendance is known. The model has no capacity constraint, distance rule or influence between pairs. These are the assumptions of the [current network](../../src/socialsim/network.py).

- Earlier graph-tool measurements used version 4.8 on Linux x86-64, Python 3.12 and serial sampling. They document an alternative, without setting a performance guarantee for NumPy.

- Fixed density can yield quadratic output. Continuous distinct weights can require quadratic exact expectations. The synthetic checks address correctness under a known model. They cannot identify the mechanism behind observed contacts.

## Review notes

The design moves the entire draw across the backend boundary to avoid a Python round trip for each bucket or day. A second review separated the deterministic random layout from physical chunk sizes and kept the contact-free expiry day. Exact enumeration and tests of schedule changes cover distinct failure modes.

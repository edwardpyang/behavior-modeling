# Sparse generation of daily social contacts

**Status:** 📋 Not started (2026-12-31). Follows [PR #3](https://github.com/edwardpyang/behavior-modeling/pull/3), reviewed at [e38d38e](https://github.com/edwardpyang/behavior-modeling/tree/e38d38e6897659261a3c86fb285ca3de4d4feb1f).

## Goal

Generate the same distribution of daily social contacts as `Network` while skipping most pairs that never meet. Measure when this improves an entire experiment, including expected counts, observation, scoring and memory.

## Scope and decision

- Add an opt-in NumPy implementation. Keep `Network` as the default, reference and replay path for existing studies. No new dependencies, automatic backend selection or changes to existing saved configurations.
- Cover binary undirected contacts, persistence of contacts and noncontacts, known attendance, fixed activity weights and the existing observation pipeline. Keep group labels, isolated people, days with no contacts and sorted unique edges.
- Use invented fixtures only. Forecast fitting, spatial restrictions, a new behavioral model, changes to the recording kernel, Rust and GPU code are outside this change. Evaluate hardware options after measuring the remaining cost.
- Start from the [contact network plan](contact-networks-plan.md). This work can proceed independently of its external data audit and forecasts.

### Why measure this now?

A scratch NumPy prototype generated contacts on invented eight-group rosters with 28 days, constant presence, unit activity and persistence 0.64. The first two rows use within-group probability 0.08 and between-group probability 0.02. The last row divides both by five.

| People | Density  | Current draw | Prototype draw | Ratio of medians |
| -----: | -------- | -----------: | -------------: | ---------------: |
|    400 | Original |      51.1 ms |        37.8 ms |            1.35× |
|  2,000 | Original |   1,696.1 ms |       307.7 ms |             5.5× |
|  2,000 | Lower    |   1,987.7 ms |       111.6 ms |            17.8× |

These are exploratory medians of five timed draws after one warm-up on the same CPU environment. They exclude observation and scoring. The prototype sampled returning pairs directly and relied on everybody being present. The schedule-independent design below adds work. Remeasure it from scratch and publish regressions as well as improvements.

## Architecture

```text
src/socialsim/sparse_network.py               NEW  SparseNetwork, sparse draws and expected counts
src/socialsim/network.py                      MOD  share the existing pair-probability calculation
src/socialsim/__init__.py                     MOD  export after validation
tests/test_sparse_network.py                  NEW  distribution, schedules, indexing and replay
tests/test_network_observation.py             MOD  add sparse cases to the observation checks
tests/test_network_metrics.py                 MOD  experiment, scoring and worker checks
research/contact_networks/sparse_speed.py     NEW  paired performance comparisons
research/contact_networks/test_sparse_speed.py NEW  workload definitions, memory limits and reporting
research/contact_networks/README.md            MOD  measurements and reproduction command
docs/design.md, README.md, AGENTS.md           MOD  backend guarantees and limits
docs/plans/sparse-networks-plan.md             NEW  this plan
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
- Existing public signatures changed and callers requiring migration both total zero. Keep the type name and a frozen, non-init `algorithm_version` field on the sparse class in the manifest. Verify `dataclasses.replace`, pickling and the generic manifest serializer. Do not add a default field to `Network`.
- Extract the weight calculation into one private helper used by dense draws, sparse acceptance and expectation checks. Preserve argument order, exact zero and one and the all-ones shortcut. Test old draws, generator state after a draw and checksums before and after extraction.
- Keep `NetworkCell.draw_edges` responsible for sampling visibility and retention after the full latent history. It already validates coverage and uses `Pipeline.kernel()`. Never use recorded edges to decide which latent pairs return.

## Sampling design

### 1. Skip failures in blocks of equal probability

Group people by their stable group codes and order by person ID within a group. Visit each unordered group pair once. A rectangle has m × n slots. A within-group triangle has n(n−1)/2 slots. Map selected ranks back to endpoints with division and remainder or integer row starts and search. Normalize endpoint order and sort final edges by day, left and right. Never allocate an m × n array just to enumerate ranks.

For proposal probability U, start the rank at −1 and advance by independent geometric gaps on {1, 2, …} with success probability U. Stop at the first rank outside the block. The geometric waiting law yields exactly the successes of independent Bernoulli trials. Skip U = 0 and enumerate U = 1 in bounded chunks. Test empty, singleton and last-rank cases.

Limit each gap to the remaining range plus a stop sentinel before adding it. Use checked integer arithmetic for ranks, offsets, edge codes and cumulative sums. Use a stable, capped inverse CDF with `log1p` or an equivalent safe sampler for extremely small probabilities. A saturated integer must never wrap around into a valid rank. Reject dimensions that cannot be encoded safely before allocation.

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

### 3. Bound and thin candidates for uneven activity

Within each group, bucket positive activity by powers of two, using floating-point exponents so extreme finite weights remain valid. Visit only nonempty buckets. For a pair of buckets compute U from their maximum weights and the group probability, using the same monotone log-odds formula as the dense model. A same-bucket upper bound may use the maximum twice. For interleaved IDs take the larger bound from both endpoint evaluation orders and round outward at the last bit, capped at one. Avoid forming a product that can overflow.

Generate candidates at U. Independently keep each with probability p/U using its exact endpoint weights. This gives proposal probability p. Use separate random marks for thinning, starting and run duration. Keep bucket boundaries out of the model itself. Verify p ≤ U including rounding at bucket edges. Handle exact zeros and ones explicitly. Raise on an invalid bound rather than silently clipping an erroneous probability.

A factor-of-two bucket bounds the ratio of the largest to smallest pair odds by four in exact arithmetic. This controls excess proposals inside a block. It does not bound the number of bucket pairs, the cost of sorting or the effect of low attendance. Measure all three.

### 4. Reproducibility

The existing [dense implementation](../../src/socialsim/network.py) consumes a uniform for every pair-day. Keep that contract unchanged. Update the wording in `AGENTS.md` and `docs/design.md` when adding the sparse path. Sparse and dense draws should agree in distribution. Their edge lists for the same seed can differ.

- Draw four 32-bit words once from the supplied generator, pack them into one integer in a documented order, and use it as the seed for `rng.stream` with repetition zero and distinct names for gaps, thinning, start marks and durations. The parent generator already identifies the experiment repetition. Keep the seed and component names independent of the schedule, worker, physical block size and recording settings. Never use the clock, Python hash values or a worker ID.
- Define a canonical order of days, unordered bucket pairs and ranks. Fix random batch boundaries and overshoot handling in the versioned algorithm, independently of `block`. A fixed internal random buffer may be consumed in smaller processing slices. Require a positive block size. No variable-length draws after testing attendance or a previous run.
- Draw marks for all proposals, including absent people and ignored proposals. A changed schedule for one person must leave all unrelated latent pairs bit-identical. A changed recording rule must leave every latent pair unchanged. Verify equal results with one and multiple workers, reordered cells, and common random numbers on and off within each mode.
- Document that common random numbers across different backends or different bucket layouts do not guarantee pairwise alignment. Preserve old manifests and dense replay. Pin dependency versions for exact sparse replay.

### 5. Expected counts

For unit activity, aggregate weights w = presence × visibility (visibility defaults to one). Let S be the sum of w in a group on a day. For two groups a and b, write p × S_a × S_b / 2 into each orientation. For a diagonal use p × sum of w_i × w_j over i < j. Compute the latter with a running prefix sum to avoid cancellation. This takes O(D(N + G²)) work. Test the equivalent identity (S² − sum of w²)/2 independently.

For repeated equal weights, apply the same calculation to exact (group, activity) classes and sum into the original groups. Two different activity classes from one group contribute their entire cross total to its diagonal. Use the shared probability helper for their exact p. Never substitute bucket maxima or centers for true weights.

Let K count nonempty exact classes. Use class aggregation when K² ≤ N + G². Otherwise retain the exact blocked pair sum from `Network.expected`. Report which path ran. Avoid any dense N × N allocation. This fallback can still be quadratic. Time `truth()` and `recorded()` separately from draws and include them in full-study measurements. No approximate truth in the runner.

## Implementation order

Each milestone ends with `make check`. Run affected network tests separately after stream or worker changes. Record pass counts, failures and skips with reasons. Update the dated status in the same change as each implementation milestone and retain the original line in italics. All timing fixtures use invented people.

### Milestone 1. Establish the reference and indexing tests

Freeze small dense outputs, the subsequent generator state and manifest checksums at the implementation base. Extract the common probability helper. Add private rank mapping, gap generation and numeric guards. Keep sparse code private until its supported inputs are tested.

**Exit check.** Enumerate all pairs by hand for small, unbalanced and interleaved groups. Compare the rank mapping exhaustively and check first and last ranks above 2³¹ without materializing the population of pairs. Test zero, one, tiny and near-one probabilities, invalid block sizes and the old dense fixtures. Run `make check`.

### Milestone 2. Generate unit-activity histories

Implement the sparse class, canonical random streams, run tracking and attendance reset. Keep the dense expectation calculation initially. Until milestone 3, explicitly reject unequal activity on the private sparse path. Run the observation fixtures with both backends.

**Exit check.** Compare all five-day histories with the reference law below. Check an expiring run with a same-day proposal, re-entry at h = 1, an isolate, an empty day and a device outage. Verify the exact replay invariants for block sizes 1, 7 and the default. Run `make check`.

### Milestone 3. Support heterogeneous activity and observation

Add the bucket bounds and independent thinning. Exercise deterministic weights, highly uneven weights, Gamma weights with shape 0.5 and scale 2, and unit weights. Verify the existing group projections, shared endpoint losses, pair recording and recurrence denominators without changing their implementations.

**Exit check.** Check bound validity for every pair in small adversarial fixtures, including weights spanning several orders of magnitude. Compare empirical pair probabilities, two-pair joint outcomes and expected recorded counts with independent formulas. Exercise both attendance and observation gaps in the same draw. Run `make check`.

### Milestone 4. Remove avoidable work from expectations

Implement exact aggregation for equal activity classes, with a blocked fallback for distinct weights. Verify outputs for truth, partial visibility and asymmetric attendance. Preserve analytic expectations even when the output is empty.

**Exit check.** Check every cell against direct enumeration and the dense implementation. Include repeated levels inside one group, zero exposure, a group with one visible person and two extremely different visibility weights. Confirm the equal-weight path never calls the dense pair iterator. Verify pickling and `Experiment` from start to finish. Run `make check`.

### Milestone 5. Measure the crossover and decide on release

Add the benchmark and its small CI tests. Reuse the existing [speed study](../../research/contact_networks/speed.py) for comparable cases. Record hardware, dependency versions, seed, process and worker counts, input sizes, expected degree, bucket counts, candidate counts, retained edges, elapsed time and peak resident memory. Run large cases manually in fresh processes. Keep CI small and free of wall-clock assertions.

|             People | Workload                                                              | Purpose                                     |
| -----------------: | --------------------------------------------------------------------- | ------------------------------------------- |
|      400 and 2,000 | Eight groups, 28 days, h = 0.64, original probabilities               | Compare with the dense benchmark            |
|              2,000 | Same design with both probabilities divided by five                   | Primary sparse workload                     |
| 10,000 and 100,000 | Eight groups, 28 days, mean degree 10                                 | Check scaling at constant output per person |
|   2,000 and 10,000 | Fixed activity levels, continuous Gamma weights, absences and outages | Identify proposal and expected-count costs  |

For fixed mean degree use the same 4:1 within-to-between probability ratio and solve for the common scale from eligible pair counts. Keep constant presence and unit weights for the primary scaling run. Vary h over 0, 0.64 and 1 at the smaller sizes. Include a high-density control. Count latent draws and recorded results separately.

- Use one warm-up and at least seven paired timed runs per feasible case. For the primary end-to-end case use 10 repetitions per run, two workers and 80% independent pair retention with `SameGroupShare`. For scaling cases use one repetition per run. Alternate backend order. Report median and interquartile range, median paired dense-to-sparse time ratio and a 95% percentile interval from 10,000 bootstrap resamples of whole timing pairs. Keep setup, draws, observation, aggregation, expected counts and scoring visible. Also measure an end-to-end `Experiment` with the same estimator, worker count and number of repetitions. Include the dense baseline wherever feasible.
- Start with one worker and repeat the primary case with two. Use a proposed 1 GiB peak per process and ten minutes per benchmark case, consistent with the earlier study's resource limits. Preflight output storage, buffers, both kernel copies and process overhead. Stop or skip cases that exceed the limit, report why and give no speedup for unmeasured baselines. At 100,000 people there are 4,999,950,000 possible pairs each day. Do not allocate a dense pair index or time a full dense run just to fill a table.
- Proposed release criterion for the opt-in implementation is a median paired end-to-end speedup of at least 2× on the primary sparse workload, with the paired 95% interval for speedup above one, the memory check passing and all statistical checks passing. If it misses, keep the benchmark results and defer the public export. Keep the dense default regardless of the result.
- If runtime still exceeds the study budget, profile the dominant operation. Consider Rust for irregular index or merge work and GPU batching for large independent numerical workloads. Include transfer and allocation costs in any later comparison. A separate decision is required before adding a backend.

**Exit check.** Publish the command, results, limitations and decision. If the criteria pass, export `SparseNetwork`, document a runnable example and verify existing examples remain unchanged. Run `make check`.

## Testing strategy

**An independent reference.** Compare a direct two-state transition enumeration with an enumeration of possible start and end days. For p in {0, 0.1, 0.4, 1}, h in {0, 0.64, 1} and all 32 five-day eligibility masks, compare probability mass for every binary history using rational arithmetic. A scratch check agreed on all 384 parameter and schedule combinations. This verifies the proposed law. The implemented sampler must also pass statistical tests.

**Sampling checks.** Preselect the seed and sample sizes. Start with 10,000 independent repetitions on tiny fixtures for the main moment checks. Use exact assertions for deterministic outcomes. For nondegenerate moments require agreement with analytic values within five Monte Carlo standard errors plus a documented floating-point tolerance. Use an exact binomial check for rare events where the normal approximation is unreliable. Report simulation error and failures. Investigate discrepancies before changing thresholds.

**Dependence checks.** Confirm independence of latent pairs sharing one endpoint when activity is fixed, and correlated recording loss when the shared endpoint is hidden. Verify that h changes return frequencies while leaving daily marginal counts unchanged. Pool return numerators and eligible prior counts across draws, compute ratio uncertainty using independent repetitions, and count empty denominators. Compare same-group estimates, undefined results and naive interval exclusion rates against the dense reference with simulation uncertainty.

**Replay checks.** Require bit-identical sparse draws for each permitted block size, fixed-seed reruns and worker settings within a pinned environment. Compare probability laws across backends using independent named streams. Confirm dense fixtures and saved configuration checksums stay unchanged.

## Risks and Gaps

| Risk                                                                 | Mitigation                                                                                                      |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| A second chance on the first day after a run ends biases persistence | Reserve that day as a noncontact and test complete histories.                                                   |
| Attendance changes shift random draws for unrelated pairs            | Generate full-roster proposals and marks independently of eligibility.                                          |
| Heavy activity or dense blocks make skipping slower                  | Measure rejection and sorting costs. Retain the selectable dense reference.                                     |
| Thin attendance wastes proposals                                     | Report the ratio of proposed to eligible pairs. Evaluate schedule-aware shortcuts only if they preserve replay. |
| Sparse sampling hides expensive expectations                         | Time both exact expectation paths and disclose the quadratic fallback.                                          |
| Many groups exhaust memory in the existing recording kernel          | Keep the existing memory guard in benchmarks and report skipped cases.                                          |
| A new backend silently changes old studies                           | Preserve dense defaults, distinguish manifests and test old replay.                                             |
| Large rank arithmetic overflows                                      | Use checked 64-bit indexing and test boundaries without giant allocations.                                      |

## Assumptions and sources

- Group membership, activity and probabilities stay fixed during a draw. Attendance is known. The model has no capacity constraint, distance rule or influence between pairs. These are the assumptions of the [current network](../../src/socialsim/network.py).
- [Batagelj and Brandes (2005)](https://doi.org/10.1103/PhysRevE.71.036113) describe geometric skipping for independent edges. [Miller and Hagberg (2011)](https://doi.org/10.1007/978-3-642-21286-4_10) motivate upper-bound sampling for heterogeneous probabilities. The attendance and persistence treatment here is a project-specific proposal.
- Expected work for a uniform block's proposal scan scales with the number of successes plus a stopping draw. The entire implementation also pays for group and bucket combinations, marks, active runs, output ordering and observation. Fixed density still gives quadratic expected output as the population grows. No linear-time claim applies to the whole pipeline.

## Review notes

The first design drew returns for yesterday's surviving pairs. A schedule change could then shift later random numbers for unrelated pairs. The revised design draws run lengths before consulting the schedule. Reviewing that change exposed a second issue, a possible immediate restart on the expiry day. The explicit transition rule and five-day enumeration cover both persistence and re-entry. A separate schedule-perturbation test verifies replay for unrelated pairs. The performance gate includes expectations because optimizing generation alone can leave the main cost untouched.

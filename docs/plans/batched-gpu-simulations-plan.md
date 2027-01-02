# Batch independent Monte Carlo simulations on a GPU

**Status:** 📋 Not started (2027-01-01). Planning only. Benchmark the NumPy implementation first; no GPU dependency or release is approved by this plan.

_Original status: 📋 Not started (2027-01-01)._

## Goal

Determine whether executing many independent Monte Carlo repetitions together on one GPU reduces the time to a scored study, not just the time in a draw. Preserve the model, statistical checks and reproducibility of the current Python implementation.

## Scope

- Complement [PR #6](https://github.com/edwardpyang/behavior-modeling/pull/6), which accelerates a single sparse contact history. This plan accelerates the repetition dimension and does not depend on PR #6 being implemented or merged. Reuse its proposed optional Rust/PyO3 extension and CUDA ownership conventions if they exist; do not create two production native packages or two GPU runtimes.
- Use a synthetic Detective Game workload based on [PR #17](https://github.com/edwardpyang/behavior-modeling/pull/17) as the first target: many small, time-dependent games in each repetition, followed by CPU fits. The plan can be merged independently of that PR. Reconcile its current interfaces and model with the merged or accepted reference before implementation. No published game records, derived private results, or causal claims are needed.
- Compare the same model on serial NumPy, the existing multicore Python runner, a batched CPU implementation and a batched GPU implementation. Pilot a dense tensor approach with JAX as an optional research prototype, and evaluate CubeCL and cudarc as Rust/CUDA candidates. Choose at most one production GPU stack on measured results; Rust is a candidate, not a prerequisite for the experiment.
- Initially accelerate generation only. Retain CPU estimation, observation, scoring, exact expectations and summaries. Consider GPU fitting in a separate plan only if measured costs justify it. No change to the model, definitions of exposure, null hypotheses or inference; resolve correctness issues in the reference separately before qualifying an accelerated version.
- Keep Python-only installation, imports and existing behavior with NumPy and SciPy. No automatic GPU selection, generic compiler for arbitrary Python callables, multi-GPU scheduler, or GPU dependency in the root environment. No migration of all existing studies.

## Architecture

The first implementation is private and study-specific. Extract a small reusable batch boundary only after at least one real workload warrants it; general integration into `Experiment` or `run_outbreaks` is not part of the first release.

```text
research/detective_game/benchmark_batches.py        NEW  synthetic fixtures, phase timings, benchmark
research/detective_game/batched.py                  NEW  fixed-shape reference and adapter
research/detective_game/detective_game.py           MOD  explicit experimental batch selection
research/detective_game/test_batched.py             NEW  independent oracle, parity and failure tests
src/socialsim/_batch.py                            NEW  private bounded repetition iterator if justified
tests/test_batch.py                                 NEW  ordering, keys, and bounded work tests
native/{Cargo.toml,pyproject.toml,src/...}           NEW/MOD only if Rust candidate qualifies; reuse PR #6
native/tests/                                       NEW/MOD native invariants and replay if selected
research/detective_game/README.md                    MOD  measured results and limits
docs/design.md, README.md, Makefile                 MOD  optional support and checks if released
docs/plans/batched-gpu-simulations-plan.md           MOD  decisions, measurements and dated status
```

### What changes, and what stays unchanged

- `repeat.repeat(work, repetitions, workers)` currently calls one complete repetition at a time and returns results in order. Its process pool gives each worker the callable once. `Experiment.run` calls it once, and `run_outbreaks` calls it once. Neither caller nor signature changes in this plan.
- At PR #17 head `f7f7baa`, `detective_game.py` calls `repeat` three times: the null test (`Again`), parameter matching (`Match`) and exposure-worth analysis (`Worth`). `Again` calls `play` then `estimate`; `Worth` calls `simulate` then two `fit` calls. These are the two candidate call sites. `Match` and `tune` run adaptive rounds whose next parameters depend on the preceding fit; leave those loops on CPU initially. The scalar functions and their existing callers stay valid.
- `play` and `simulate` keep arrays of people, clues and neighbors, advance 480 seconds in order, and use variable-length `nonzero` selections. A batched kernel should replace those selections with masked fixed-shape updates, not try to execute an arbitrary Python callback on the device. The three neighbor histories can be gathered and sorted with a fixed-width operation.
- Each repetition must own all of its state. In particular, `play` currently computes preference quintiles across the games and clues **within one repetition**. Batch over repetitions without pooling those quantiles or normalizations across repetitions; do not partition games unless every repetition-level operation is first computed exactly. Games may advance concurrently after those quantities are established. Apply masks for padded clues, initial holdings and eligible pairs exactly as in the accepted scalar model.
- Preserve synchronous tick semantics: gather the old state, generate decisions from that state, apply the updates, then expose the new state to the next tick. No within-tick cascades unless the accepted model explicitly implements them. Keep all ticks for a batch on device, not a round trip per second.

## Public interfaces

No existing public signatures change. A proposed experimental study-specific interface, not an export from `socialsim`; the CLI and the adapter remain private until the gates pass:

```python
@dataclass(frozen=True)
class BatchOptions:
    backend: Literal["numpy", "cuda"]
    batch_size: int = 16
    device: int = 0
    max_device_bytes: int = 4 * 1024**3
    workers: int = 1  # CPU estimators; never separate CUDA contexts
    precision: Literal["float64", "float32"] = "float64"


def play_many(places: World, truth: Player, keys: Array, options: BatchOptions) -> list[Decisions]: ...


def simulate_many(places: World, truth: Fit, keys: Array, options: BatchOptions, *, private: float = 0.0) -> list[Cases]: ...


def batches(repetitions: int, batch_size: int) -> Iterator[tuple[int, ...]]: ...
```

Extending the study CLI with an explicit backend and batch size is sufficient for the pilot. The scalar path remains the default and uses the original generator. The batched NumPy path is a separate versioned implementation, not a replacement for saved scalar draws. Set `workers` for the CPU fitting pool only. The owner process alone constructs the optional backend and uploads immutable parameters; settings contain no live driver context, native handles or executors.

For B repetitions, G games, P players, C clues and K neighbors, inputs are `neighbors[G,P,K]` (int64), `begins[G,P,C]` (bool), `linked[G]` and `clustered[G]` (bool), fitted parameter arrays and `keys[B,2]` (uint64, little-endian 128-bit keys). Dynamic state is `[B,G,P,C]` (times, flags, random effects) and `seen[B,G,P,C,K]` (times). K is three in the Detective Game. Validate shapes, finite parameters, neighbor IDs, allocation sizes and noncontiguous host inputs at the boundary. Timestamp sentinels and dtype conversion must preserve ordering and validity.

Return one owned, canonical `Decisions` or `Cases` per repetition, with the same fields, local person/clue numbering and masks as the reference. Transfer packed valid rows or bounded dense arrays once per batch, whichever measures better. Never combine different repetitions into one fitted dataset. CPU fitting receives owned host arrays, not device pointers. Release or reuse a slot only after the transfer and all consumers are done.

### Randomness and replay

- Derive each 128-bit repetition key from `rng.stream(seed, repetition, component, scope).bytes(16)`, not the number of batches, worker identity, or device index. Preserve the named `Again` condition scope. In PR #17, `Worth` actually uses `str(which)` as scope and `Match` uses `str(number)`; both are positional. Give the new optional path immutable, unique world IDs (for example, an explicitly named equal-worth/private-variance cell versus the fitted-worth cell), independent of tuple order or display label. Pin the IDs in the manifest and use copy number and world ID for `Worth`; group batches by fixed world and parameters. Do not change the default scalar generator or its consumption. This is a new, versioned seed mapping, not a promise of bitwise compatibility with old draws. Reject duplicate IDs unless an intentionally shared stream is explicitly requested; preserve the empty scope in common-random-number comparisons. Paired condition outcomes are not independent.
- Calibration remains on the CPU. The replay guarantee for the optional path initially holds conditional on the same fixed calibrated truth, its checksum and stable world ID. The existing positional `Match` can change those truths after insertion or reordering; either freeze and look up calibration results by stable ID, or introduce a separately versioned named calibration path (including round IDs) and test it before claiming whole-study reorder invariance. Never claim the old positional calibration is reorder-invariant. Test insertion, removal and reordering of unrelated conditions at fixed truth, not only batch permutations.
- Specify and pin a versioned counter/key mapping scoped by the logical repetition key, purpose and the coordinates actually needed by that variate. Shared latent effects must stay shared, rather than drawing a fresh person or clue effect for every person-clue pair. The Detective Game's scalar code defines these domains; reconcile them with the accepted reference before coding:
  - Repetition and game: independent game roots within each repetition, subject to the reference's repetition-level preference quantile calculation.
  - Repetition, game and person: one speed/liking effect per person in `play`, reused across all clues; one person susceptibility/acceptance factor in `simulate`. Reuse the same common standard normal for the correlated speed and preference effects and generate a distinct residual normal.
  - Repetition, game and clue: one speed/liking effect per clue, reused across all people; analogous clue factor in `simulate`. The person and clue streams have distinct purposes.
  - Repetition, game, person and clue: the private opinion/heterogeneity draw, shared over ticks where the reference keeps it fixed.
  - Repetition, game, person, clue, tick and purpose: separate decision, reconsideration, within-tick-time and other event draws, as applicable in the reference.
- For rejection-based random variates, give each logical coordinate its own counter stream so a variable number of retries cannot perturb other coordinates. Validate the distribution transforms, including gamma draws and the correlated effects in `play`. Check collisions, overflow, and high-bit keys. Do not allocate random tensors for all 480 ticks.
- Require exact replay for any supported batch size, execution order, worker count and unrelated added condition at the same fixed calibrated truth and scope **within the same pinned backend, precision and hardware configuration**. Cross-backend comparisons require distributional equivalence, not bitwise equality with the existing NumPy scalar draws; publish separate backend and algorithm versions in the run manifest. For deterministic test kernels inject small fixed random inputs and compare state transitions exactly where arithmetic permits.
- Keep parameter-dependent reductions and sorting deterministic. Use 64-bit/reference precision initially; explicitly evaluate lower precision as a distinct candidate with tail-probability, boundary and numerical checks. Do not silently use a different precision or fast math to meet speed goals.

## Implementation order

At every milestone update this plan's dated status, retain the original status, record commands and every failure and skip by name, and stop on failed checks. Run the affected random-stream and multiprocessing tests separately before the full `make check`.

### 1. Freeze the benchmark and establish the ceiling

Build a synthetic fixture matching the shape of PR #17, with no need for its external records: 120 games, 20 players, 80 unique clues per game, four starting clues per player, three neighbors, 480 steps; use both clustered and non-clustered neighbor layouts and linked/separate labels. Fix synthetic parameters from documented test fixtures, not a fit to unpublished records. Include the null and a specified non-null for correctness.

Measure NumPy serial and the existing process runner with one, two, and four allocated physical cores. Time setup and calibration, draws, conversion/compaction, fitting (`fit`, `keeping`, `minds`), scoring, and the full study or repeat phase, separately. Do not sum CPU worker times as a wall-time profile. Report the full study and the fixed-calibration repeated phase, with its setup included once. For each of `Again` and `Worth`, separately measure the fastest eligible CPU scoring-only critical path on prepared in-memory host records with generation removed, the same core budget and no replay-specific disk, conversion or transfer overhead. Include unavoidable fitting, scoring and output costs. This gives an optimistic generation-only speedup bound: current fastest eligible total wall time divided by the ideal scoring-only wall time (for an entirely serial run, Amdahl's ceiling is 1/(1 - f), where f is the generation fraction). Separately time a realistic replay and transfer path including copies and overlap; it is an empirical scenario, not a hard ceiling, since GPU staging might eliminate or hide some replay costs. Stop release work on a target only if the optimistic bound, with timing uncertainty, cannot reach its own end-to-end gate. If fitting dominates, document that separate problem rather than assuming a GPU draw will solve it; keep work on the other target if its bound permits. Run `make check`.

### 2. Prove the batch algorithm on CPU

Implement an independent tiny scalar step oracle driven by fixed random inputs, and a masked batched NumPy reference. Keep the scalar implementation untouched. Match the accepted model's tick order, clipping, missing timestamps, active/withdrawn exposure definition and all eligibility rules. Contrast one batch with separate batches, split tails and permuted repetition IDs. Check values before and after packing; the same keys produce the same records independent of batch boundaries. Run a statistical agreement suite with the scalar CPU reference and verify estimator failures are counted. Benchmark the batched CPU implementation alongside the process runner; it may be the best solution by itself. Run `make check`.

### 3. Prototype GPU execution and choose a candidate

Implement only a representative fixed-shape kernel and full tick loop in isolated, opt-in scratch experiments. Compare:

- JAX: compiled fixed-shape control flow and a vectorized repetition dimension. Make the benchmark dtype explicit, include compile and device transfers, and synchronize the measured result.
- Rust / CubeCL: CUDA compute kernels in the shared optional extension architecture.
- Rust / cudarc: explicit CUDA context, device buffers and kernels. Reuse the same mathematical operations and supplied test vectors as the other candidates.

Include an explicit hybrid staging variant if the latent transforms are difficult or slow on GPU: generate the person/clue effects, correlated gamma inverse-CDF transforms and fixed preference strata on CPU using the versioned keys, then transfer the bounded latent arrays to a GPU tick loop and score back on CPU. Compare the same stochastic law and include latent generation, transfers, memory and synchronization in the benchmark.

Where PR #6 already selected a viable runtime, test that first and retain it if it also meets this plan's requirements; a competing prototype is only a benchmark. Compare output validation, ease of preserving random streams, kernel launches, memory, precision, deployment and synchronized end-to-end time on a target NVIDIA GPU (e.g. RTX 5080). Verify installed toolchain/device support; an unbuildable prototype cannot qualify. Choose at most one production runtime, or none, and record the decision. Run `make check`.

### 4. Add bounded execution and CPU scoring

Keep immutable inputs resident on the GPU and process chunks of repetitions as memory allows. A single float64 state tensor for B=16 and the primary shape takes 23.4 MiB; the three-neighbor tensor takes 70.3 MiB, before masks, temporary arrays, RNG and host copies. Measure peak live and reserved device memory; never assume the whole 2,000-repetition run fits. Preflight against the smaller of the configured budget and available device memory; choose explicit batch sizes before timing. Permit an incomplete final batch and return nothing for zero repetitions. Fail explicitly on OOM or invalid output, with an actionable retry using a smaller batch and the same logical keys; no silent fallback, dropped IDs or results averaged across partial runs.

Start with one GPU-owner process, no concurrent CUDA owners, and a serial CPU scorer. Add bounded overlap only after profiling: start spawn-based CPU workers before CUDA initialization, keep at most two batches in flight (or fewer under the host memory cap), pass host-only records to estimators, and put each result back by logical repetition ID. Count no-estimate results separately from infrastructure failures; the latter fail the run with the failed IDs. One failed repetition may not become an extreme p-value. Compare against serial scoring and test fresh-process startup, cancellation, cleanup and recovery with a timeout. Preserve default CPU-only runs and manifests. Run `make check`.

### 5. Run statistical and performance gates

Compare the selected backend against the fastest validated CPU implementation on the same machine and resource budget. Run the full checks below on actual hardware, including the synthetic null and alternative, sparse or undefined estimator cases, precision, and an unchanged CPU pipeline. Recalculate the optimistic bound for each target once its CPU baseline improves. Apply separate correctness, memory and speed gates to `Again` and `Worth`. If one fails, retain its scalar path and continue the other only if it independently qualifies; stop if neither can qualify. If estimation rather than generation now dominates, record the measured bottleneck and propose a separate optimization. Run `make check`.

### 6. Decide and document

Publish a rerunnable synthetic benchmark, supported environment, measured memory/time and a separate CPU-batch/GPU go/no-go decision for each target. Report the actual end-to-end study with the selected mixed paths, not an extrapolation from accelerated draws. If qualified, document explicit selection, installation and feature limits; verify clean Python-only installation and optional native checks where applicable. Do not expose a general GPU backend for `Experiment` or `run_outbreaks` until a second distinct workload passes its own end-to-end gate and proves the abstraction useful. If neither qualifies, retain findings without adding runtime dependencies. Run `make check`.

## Testing strategy

### Correctness and statistical parity

- Deterministic oracle: tiny independent loop with hand-driven decisions, exact timestamps at bin boundaries, simultaneous decisions, initially held clues, first/second/third exposures, every relevant withdrawal/re-exposure transition in the accepted model, end-of-game censoring, and no reachable clues. Verify no cross-game or cross-repetition propagation. Test masking and stable numbering for variable rows and padded inputs.
- RNG: deterministic replay for B=1, 7, 16, non-divisible tails and shuffled IDs; insert, remove and reorder unrelated conditions at fixed calibrated truth and add workers. Verify distinct streams between copies and preserve explicitly paired common random numbers. Test zero/high-bit keys, named scope invariance and pinned RNG reference vectors. Beyond replay and marginal uniform/gamma laws, verify person effects are shared across clues and clue effects across people, their specified within-effect speed/liking correlation, and private effects' independence where the reference requires it. With predeclared margins and independent seeds test cross-repetition and cross-game covariance of latent draws and complete-repetition summaries, and batch-position/tail effects (including adjacent lanes and different batch sizes). Account for repetition-level reductions when judging game outcomes; they need not be marginally independent. Use intentionally shared-stream and broadcast-bug fixtures to prove the checks can detect incorrect dependence. Report sample sizes, intervals and Monte Carlo error.
- Statistical equivalence: predeclare fixtures (null, specified alternative, heterogeneous preferences, unequal activity, small and extreme hazards) and metrics (exposure counts by turn, take-up/rejection/reconsideration probabilities, event time distributions, joint outcomes among neighbors, and fitted statistics). For deterministic or analytically simplified cases check exact values or analytic probabilities. For stochastic comparisons use independent seeds and enough repetitions to bound meaningful discrepancies; start with 2,000 independent repetitions per main condition for scored tests and 10,000 tiny draws for distribution checks. Freeze practical equivalence margins and the required interval precision before candidate validation (proposed starting margins: 1 percentage point for common probabilities, 0.02 for log-odds and log-rate ratios, 2 seconds for mean event times; use explicitly justified rare-event margins). Use confidence intervals for differences and exact binomial intervals for rare counts; if intervals are too wide increase simulations rather than treating nonsignificance as agreement. Report Monte Carlo error, failure counts, and results separated by fixture; do not tune the candidate to pass on the validation seeds.
- Scored-test distributions: the Detective Game computes an observed-statistic exceedance rank against the simulated null, so matching means is not enough. Compare complete-repetition distributions of the keeping coefficients, changed-mind ratio (on its defined scale) and exposure-worth estimates, including dispersion (standard deviations or variance ratios), CDF/tail probabilities and quantiles in the tails used by the tests (for example, the 95th, 99th and 99.5th percentiles for upper-tail tests). Predeclare statistic cutoffs using independent CPU calibration simulations, not the validation draws. Compare exceedance probabilities at those fixed cutoffs with intervals for CPU/GPU differences. Test the actual corrected Monte Carlo p-value calculation and empirical rejection rates under synthetic null and alternative at the accepted nominal levels (including approximately 0.005 and 0.05, and any prespecified multiple-testing threshold). Use independent outer repetitions or account for dependence from a shared null pool; the independent sampling unit is an entire simulated set of games, not an individual game, player or clue row. Include failure counts, tie handling and estimates of power, with uncertainty, and ensure invalid estimates are not significant.
- Freeze practical tail/dispersion/quantile equivalence margins and sample sizes before validation; proposed starting margins are 0.002 absolute probability at a tail near 0.005 and 0.005 near 0.05, and a standard-deviation ratio between 0.90 and 1.10. Predeclare quantile margins on the statistic's scale and power or confidence-interval precision to justify sample sizes. At a tail probability of 0.005, 2,000 independent null draws produce about ten exceedances and a single-estimate Monte Carlo standard error near 0.0016; they are a screening run, not proof of tail equivalence. Size final runs for confidence intervals inside the margins (including uncertainty in both backends); predeclare any staged sample-size increases, stopping rules and cost cap. If precision cannot be achieved at that cap, mark the scored target unqualified, not equivalent. Do not use a failure to reject difference as evidence of equivalence.
- A GPU port must reproduce the **accepted model**, not establish that its causal interpretation is true. Before qualifying the null test, separately resolve or explicitly document the current PR #17 distinction between cumulative exposure and simultaneous endorsement, preference-stratum calibration, and undefined-estimate handling. Benchmarking synthetic generation need not wait for those fixes, but a scored release must not validate against a known-invalid statistic. For the Detective Game, compare both a null without persuasion and a known alternative, and retain reference-model limitations. Do not accelerate away withdrawals, existing heterogeneity, or failure handling to meet a timing threshold.
- Run existing tests for `Experiment`, `run_outbreaks`, settings, random streams and the Detective Game. Check saved CPU results bit for bit. Verify CPU-only installation/import with no driver; missing wheel, incompatible driver, no GPU, invalid shapes, memory limit, failed transfer, and failed estimation. Hardware skips may be legitimate for ordinary CI but cannot qualify a GPU release.

### Performance and release gates

- Two independently qualifying primary benchmarks on the synthetic 120-game fixture at fixed calibration: (1) 200 independent `Again` (`play` + CPU estimate) repetitions; (2) 200 independent `Worth` (`simulate` + both CPU fits) repetitions, grouped by predeclared named fixed world/parameters with the CPU baseline using the identical workload. Include the full study timing separately, including calibration. Benchmark 20 and 120 games, 1/16/200/2,000 repetitions (the largest case can use a predeclared time cap and report a capacity-only diagnostic if scoring is infeasible), and GPU batch sizes 1/4/8/16/32/64 subject to memory for both targets. The small cases expose launch overhead; the large ones test scaling. Freeze parameters, seeds and statistical metrics before timing. Use fixture seed 1729, timing repetition seeds 1001-1007, independent of validation.
- Use a warm-up and seven paired trials alternating candidate order. Measure synchronized wall clock from host inputs through returned scored results; separate cold initialization/compilation, transfer, kernel, packing, CPU fitting and total. Report median, interquartile range and a 95% paired-bootstrap interval for the median speed ratio. Report throughput, peak device live/reserved bytes and host RSS by process, not just CUDA kernel time.
- Compare against the fastest eligible CPU path on the same machine (original scalar, process pool and batched CPU). Use four physical cores total, bound BLAS/native threads and CPU scorer workers; select and freeze configuration on separate calibration seeds. Compare at least a matched one-worker baseline as well. GPU owner and CPU scorers share that budget. Start with 4 GiB or half installed VRAM, whichever is less, plus 1 GiB host peak per process for the primary case; explicitly measure queued output copies. Use a per-trial time cap set after baseline calibration and before candidate timing, and report timed-out/failed cases; never infer speedups from them.
- Proposed release gate, independently for each target: correctness (including the relevant scored-distribution parity), deterministic replay, memory and packaging checks pass, and at least 2x median end-to-end speedup for its 200-repetition scored primary benchmark relative to its fastest eligible CPU baseline, with the paired interval's lower endpoint above 1x. Both may qualify, only one may qualify, or neither may. Keep the reference CPU path for any target that does not pass or cannot finish validation. Measure actual full-study speedup including calibration and the resulting CPU/GPU mix; the full-study result must improve and not regress beyond timing uncertainty. No production release justified only by draw speed, and even both study-specific targets passing does not justify general APIs without a second distinct study. The thresholds are decisions to test, not claims about hardware performance.

## Risks and Gaps

| Risk                                                                             | Resolution                                                                                                           |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| CPU fitting dominates after GPU generation                                       | Measure each target's optimistic scoring-only bound separately from replay costs; scope fitting separately.          |
| A global quantile or reduction mixes repetitions or changes eligibility          | Use per-repetition axes and an independent transition oracle; compare packed records and scores.                     |
| Batch capacity or positional world IDs change random draws                       | Version stable logical keys; hold calibration fixed or separately version it; require replay across shape/order.     |
| Latent random effects are broadcast across repetitions or redrawn across clues   | Define hierarchical RNG domains and test within-game dependence and cross-repetition independence.                   |
| Marginal statistics agree but null p-values differ                               | Validate complete-repetition tails, dispersion and rejection rates at predeclared precision.                         |
| Consumer GPU has slow float64 or a candidate defaults to float32                 | Measure reference precision first and qualify lower precision separately.                                            |
| VRAM copies, padding and host scorer backlog dominate                            | Chunk, cap in-flight batches and measure live/reserved memory including transferred output.                          |
| CUDA context is inherited by a worker, or several workers oversubscribe a device | One device owner, spawn CPU workers, bounded host-only handoff and subprocess timeout tests.                         |
| PR #17 changes, or two native plans create incompatible interfaces               | Reconcile the accepted scalar reference and share the extension boundary with PR #6; neither must precede this plan. |
| GPU CI or installation support is unavailable                                    | Keep CPU-only CI and installation working; require recorded hardware checks before release.                          |
| Faster Monte Carlo is mistaken for better identification                         | Retain model limitations, count failures, and use statistical checks of the reference; no causal claim from speed.   |

## Assumptions and sources

- [Current repetition runner](../../src/socialsim/repeat.py), [experiment](../../src/socialsim/experiment.py), [named streams](../../src/socialsim/rng.py), [scenario runner](../../src/socialsim/scenarios.py), [runner tests](../../tests/test_scenarios.py), and [design](../design.md) are the current CPU contracts. Recheck against HEAD when starting implementation.
- [PR #17](https://github.com/edwardpyang/behavior-modeling/pull/17) describes a study run lasting over an hour on two cores; that is a motivation, not a profile or an independently measured result. Fixtures and timings in this plan are proposed and synthetic. Independence is across repetitions conditional on fixed configuration; adaptive calibration rounds and intentionally paired conditions are not independent.
- [PR #6](https://github.com/edwardpyang/behavior-modeling/pull/6) proposes sparse whole-history acceleration and a separately installed `socialsim_native` extension. Its native performance and compatibility have not been established.
- [JAX benchmarking guidance](https://docs.jax.dev/en/latest/benchmarking.html) documents JIT warm-up, synchronization and precision; [CubeCL](https://github.com/tracel-ai/cubecl) documents Rust kernels and CUDA support; [cudarc driver API](https://docs.rs/cudarc/latest/cudarc/driver/index.html) documents context, streams and device/host buffers. These establish candidate capabilities, not compatibility or speed on a specific device. Pin dependencies and verify on hardware before selection.

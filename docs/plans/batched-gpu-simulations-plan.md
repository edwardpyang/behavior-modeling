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

def play_many(
    places: World, truth: Player, keys: Array, options: BatchOptions
) -> list[Decisions]: ...

def simulate_many(
    places: World, truth: Fit, keys: Array, options: BatchOptions, *, private: float = 0.0
) -> list[Cases]: ...

def batches(
    repetitions: int, batch_size: int
) -> Iterator[tuple[int, ...]]: ...
```

Extending the study CLI with an explicit backend and batch size is sufficient for the pilot. The scalar path remains the default and uses the original generator. The batched NumPy path is a separate versioned implementation, not a replacement for saved scalar draws. Set `workers` for the CPU fitting pool only. The owner process alone constructs the optional backend and uploads immutable parameters; settings contain no live driver context, native handles or executors.

For B repetitions, G games, P players, C clues and K neighbors, inputs are `neighbors[G,P,K]` (int64), `begins[G,P,C]` (bool), `linked[G]` and `clustered[G]` (bool), fitted parameter arrays and `keys[B,2]` (uint64, little-endian 128-bit keys). Dynamic state is `[B,G,P,C]` (times, flags, random effects) and `seen[B,G,P,C,K]` (times). K is three in the Detective Game. Validate shapes, finite parameters, neighbor IDs, allocation sizes and noncontiguous host inputs at the boundary. Timestamp sentinels and dtype conversion must preserve ordering and validity.

Return one owned, canonical `Decisions` or `Cases` per repetition, with the same fields, local person/clue numbering and masks as the reference. Transfer packed valid rows or bounded dense arrays once per batch, whichever measures better. Never combine different repetitions into one fitted dataset. CPU fitting receives owned host arrays, not device pointers. Release or reuse a slot only after the transfer and all consumers are done.

### Randomness and replay

- Derive each 128-bit repetition key from `rng.stream(seed, repetition, component, scope).bytes(16)`, not the number of batches, worker identity, or device index. For PR #17 retain the existing logical `Again` scope (condition name) and `Worth` keys (copy number and world name, not the flattened work index); group batches by fixed world/parameters. For future common-random-number comparisons preserve the empty scope explicitly. The scalar NumPy generator and its consumption remain unchanged. Explicitly declare whether each key is reused intentionally for a paired comparison or must differ; do not assume common random numbers make paired condition outcomes independent.
- Specify and pin a versioned counter/key mapping for independent draws by repetition key, game, player, clue, tick and purpose (initial effects, decision uniforms, within-tick times, reconsideration, etc.). For rejection-based random variates, give each logical coordinate its own counter stream so a variable number of retries cannot perturb other coordinates. Validate the distribution transforms, including gamma draws and the correlated effects in `play`. Check collisions, overflow, and high-bit keys. Do not allocate random tensors for all 480 ticks.
- Require exact replay for any supported batch size, execution order, worker count and unrelated added condition **within the same pinned backend, precision and hardware configuration**. Cross-backend comparisons require distributional equivalence, not bitwise equality with the existing NumPy scalar draws; publish separate backend and algorithm versions in the run manifest. For deterministic test kernels inject small fixed random inputs and compare state transitions exactly where arithmetic permits.
- Keep parameter-dependent reductions and sorting deterministic. Use 64-bit/reference precision initially; explicitly evaluate lower precision as a distinct candidate with tail-probability, boundary and numerical checks. Do not silently use a different precision or fast math to meet speed goals.

## Implementation order

At every milestone update this plan's dated status, retain the original status, record commands and every failure and skip by name, and stop on failed checks. Run the affected random-stream and multiprocessing tests separately before the full `make check`.

### 1. Freeze the benchmark and establish the ceiling

Build a synthetic fixture matching the shape of PR #17, with no need for its external records: 120 games, 20 players, 80 unique clues per game, four starting clues per player, three neighbors, 480 steps; use both clustered and non-clustered neighbor layouts and linked/separate labels. Fix synthetic parameters from documented test fixtures, not a fit to unpublished records. Include the null and a specified non-null for correctness.

Measure NumPy serial and the existing process runner with one, two, and four allocated physical cores. Time setup and calibration, draws, conversion/compaction, fitting (`fit`, `keeping`, `minds`), scoring, and the full study or repeat phase, separately. Do not sum CPU worker times as a wall-time profile. Report the full study and the fixed-calibration repeated phase, with its setup included once. Use pre-generated synthetic records in a separate replay timing to find the limit of generation-only acceleration; include replay and transfer overhead and overlap. For serial fraction f, the ideal speedup ceiling is 1/(1 - f). Stop release work on a target if the fastest candidate cannot reach the end-to-end gate even with generation removed. If fitting dominates, document the separate fitting problem rather than assuming a GPU draw will solve it. Run `make check`.

### 2. Prove the batch algorithm on CPU

Implement an independent tiny scalar step oracle driven by fixed random inputs, and a masked batched NumPy reference. Keep the scalar implementation untouched. Match the accepted model's tick order, clipping, missing timestamps, active/withdrawn exposure definition and all eligibility rules. Contrast one batch with separate batches, split tails and permuted repetition IDs. Check values before and after packing; the same keys produce the same records independent of batch boundaries. Run a statistical agreement suite with the scalar CPU reference and verify estimator failures are counted. Benchmark the batched CPU implementation alongside the process runner; it may be the best solution by itself. Run `make check`.

### 3. Prototype GPU execution and choose a candidate

Implement only a representative fixed-shape kernel and full tick loop in isolated, opt-in scratch experiments. Compare:

- JAX: compiled fixed-shape control flow and a vectorized repetition dimension. Make the benchmark dtype explicit, include compile and device transfers, and synchronize the measured result.
- Rust / CubeCL: CUDA compute kernels in the shared optional extension architecture.
- Rust / cudarc: explicit CUDA context, device buffers and kernels. Reuse the same mathematical operations and supplied test vectors as the other candidates.

Where PR #6 already selected a viable runtime, test that first and retain it if it also meets this plan's requirements; a competing prototype is only a benchmark. Compare output validation, ease of preserving random streams, kernel launches, memory, precision, deployment and synchronized end-to-end time on a target NVIDIA GPU (e.g. RTX 5080). Verify installed toolchain/device support; an unbuildable prototype cannot qualify. Choose at most one production runtime, or none, and record the decision. Run `make check`.

### 4. Add bounded execution and CPU scoring

Keep immutable inputs resident on the GPU and process chunks of repetitions as memory allows. A single float64 state tensor for B=16 and the primary shape takes 23.4 MiB; the three-neighbor tensor takes 70.3 MiB, before masks, temporary arrays, RNG and host copies. Measure peak live and reserved device memory; never assume the whole 2,000-repetition run fits. Preflight against the smaller of the configured budget and available device memory; choose explicit batch sizes before timing. Permit an incomplete final batch and return nothing for zero repetitions. Fail explicitly on OOM or invalid output, with an actionable retry using a smaller batch and the same logical keys; no silent fallback, dropped IDs or results averaged across partial runs.

Start with one GPU-owner process, no concurrent CUDA owners, and a serial CPU scorer. Add bounded overlap only after profiling: start spawn-based CPU workers before CUDA initialization, keep at most two batches in flight (or fewer under the host memory cap), pass host-only records to estimators, and put each result back by logical repetition ID. Count no-estimate results separately from infrastructure failures; the latter fail the run with the failed IDs. One failed repetition may not become an extreme p-value. Compare against serial scoring and test fresh-process startup, cancellation, cleanup and recovery with a timeout. Preserve default CPU-only runs and manifests. Run `make check`.

### 5. Run statistical and performance gates

Compare the selected backend against the fastest validated CPU implementation on the same machine and resource budget. Run the full checks below on actual hardware, including the synthetic null and alternative, sparse or undefined estimator cases, precision, and an unchanged CPU pipeline. Recalculate the end-to-end ceiling once the CPU baseline improves. If the GPU fails any correctness, memory or speed gate, keep it private or stop. If estimation rather than generation now dominates, record the measured bottleneck and propose a separate optimization. Run `make check`.

### 6. Decide and document

Publish a rerunnable synthetic benchmark, supported environment, measured memory/time and separate CPU-batch and GPU decisions. If qualified, document explicit selection, installation and feature limits; verify clean Python-only installation and optional native checks where applicable. Do not expose a general GPU backend for `Experiment` or `run_outbreaks` until a second distinct workload passes its own end-to-end gate and proves the abstraction useful. If neither qualifies, retain findings without adding runtime dependencies. Run `make check`.

## Testing strategy

### Correctness and statistical parity

- Deterministic oracle: tiny independent loop with hand-driven decisions, exact timestamps at bin boundaries, simultaneous decisions, initially held clues, first/second/third exposures, every relevant withdrawal/re-exposure transition in the accepted model, end-of-game censoring, and no reachable clues. Verify no cross-game or cross-repetition propagation. Test masking and stable numbering for variable rows and padded inputs.
- RNG: deterministic replay for B=1, 7, 16, non-divisible tails and shuffled IDs; reorder unrelated conditions and add workers; verify no repeated streams between copies and preserve intentional common random numbers. Test zero/high-bit keys and pinned RNG reference vectors. Use independent checks of uniform, gamma and correlated effects; report sample sizes and standard errors.
- Statistical equivalence: predeclare fixtures (null, specified alternative, heterogeneous preferences, unequal activity, small and extreme hazards) and metrics (exposure counts by turn, take-up/rejection/reconsideration probabilities, event time distributions, joint outcomes among neighbors, and fitted statistics). For deterministic or analytically simplified cases check exact values or analytic probabilities. For stochastic comparisons use independent seeds and enough repetitions to bound meaningful discrepancies; start with 2,000 independent repetitions per main condition for scored tests and 10,000 tiny draws for distribution checks. Freeze practical equivalence margins and the required interval precision before candidate validation (proposed starting margins: 1 percentage point for common probabilities, 0.02 for log-odds and log-rate ratios, 2 seconds for mean event times; use explicitly justified rare-event margins). Use confidence intervals for differences and exact binomial intervals for rare counts; if intervals are too wide increase simulations rather than treating nonsignificance as agreement. Report Monte Carlo error, failure counts, and results separated by fixture; do not tune the candidate to pass on the validation seeds.
- A GPU port must reproduce the **accepted model**, not establish that its causal interpretation is true. Before qualifying the null test, separately resolve or explicitly document the current PR #17 distinction between cumulative exposure and simultaneous endorsement, preference-stratum calibration, and undefined-estimate handling. Benchmarking synthetic generation need not wait for those fixes, but a scored release must not validate against a known-invalid statistic. For the Detective Game, compare both a null without persuasion and a known alternative, and retain reference-model limitations. Do not accelerate away withdrawals, existing heterogeneity, or failure handling to meet a timing threshold.
- Run existing tests for `Experiment`, `run_outbreaks`, settings, random streams and the Detective Game. Check saved CPU results bit for bit. Verify CPU-only installation/import with no driver; missing wheel, incompatible driver, no GPU, invalid shapes, memory limit, failed transfer, and failed estimation. Hardware skips may be legitimate for ordinary CI but cannot qualify a GPU release.

### Performance and release gates

- Primary benchmark: the synthetic 120-game fixture, fixed calibration and 200 independent `play` + CPU estimate repetitions; include the full study timing separately. Also benchmark `simulate` + both fits, 20 and 120 games, 1/16/200/2,000 repetitions (the largest case can use a predeclared time cap and report a capacity-only diagnostic if scoring is infeasible), and GPU batch sizes 1/4/8/16/32/64 subject to memory. The small cases expose launch overhead; the large ones test scaling. Freeze parameters, seeds and statistical metrics before timing. Use fixture seed 1729, timing repetition seeds 1001-1007, independent of validation.
- Use a warm-up and seven paired trials alternating candidate order. Measure synchronized wall clock from host inputs through returned scored results; separate cold initialization/compilation, transfer, kernel, packing, CPU fitting and total. Report median, interquartile range and a 95% paired-bootstrap interval for the median speed ratio. Report throughput, peak device live/reserved bytes and host RSS by process, not just CUDA kernel time.
- Compare against the fastest eligible CPU path on the same machine (original scalar, process pool and batched CPU). Use four physical cores total, bound BLAS/native threads and CPU scorer workers; select and freeze configuration on separate calibration seeds. Compare at least a matched one-worker baseline as well. GPU owner and CPU scorers share that budget. Start with 4 GiB or half installed VRAM, whichever is less, plus 1 GiB host peak per process for the primary case; explicitly measure queued output copies. Use a per-trial time cap set after baseline calibration and before candidate timing, and report timed-out/failed cases; never infer speedups from them.
- Proposed release gate: correctness, deterministic replay, memory and packaging checks pass, and at least 2x median end-to-end speedup for the 200-repetition scored primary benchmark relative to the fastest eligible CPU baseline, with the paired interval's lower endpoint above 1x. Record the full study speedup including calibration even if it is smaller. The full-study result must also improve, not regress beyond timing uncertainty. No production release justified only by draw speed; do not expand general APIs until a second workload shows comparable benefit. The thresholds are decisions to test, not claims about hardware performance.

## Risks and Gaps

| Risk                                                                             | Resolution                                                                                                                    |
| -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| CPU fitting dominates after GPU generation                                       | Profile and measure replay ceiling before selecting a runtime; scope fitting separately.                                      |
| A global quantile or reduction mixes repetitions or changes eligibility          | Use per-repetition axes and an independent transition oracle; compare packed records and scores.                              |
| Batch capacity changes random draws or paired comparisons                        | Version logical keys; require replay across shape, order and worker counts.                                                   |
| Consumer GPU has slow float64 or a candidate defaults to float32                 | Measure reference precision first and qualify lower precision separately.                                                     |
| VRAM copies, padding and host scorer backlog dominate                            | Chunk, cap in-flight batches and measure live/reserved memory including transferred output.                                   |
| CUDA context is inherited by a worker, or several workers oversubscribe a device | One device owner, spawn CPU workers, bounded host-only handoff and subprocess timeout tests.                                  |
| PR #17 changes, or two native plans create incompatible interfaces               | Reconcile the accepted scalar reference and share the optional extension boundary with PR #6; neither must precede this plan. |
| GPU CI or installation support is unavailable                                    | Keep CPU-only CI and installation working; require recorded hardware checks before release.                                   |
| Faster Monte Carlo is mistaken for better identification                         | Retain model limitations, count failures, and use statistical checks of the reference; no causal claim from speed.            |

## Assumptions and sources

- [Current repetition runner](../../src/socialsim/repeat.py), [experiment](../../src/socialsim/experiment.py), [named streams](../../src/socialsim/rng.py), [scenario runner](../../src/socialsim/scenarios.py), [runner tests](../../tests/test_scenarios.py), and [design](../design.md) are the current CPU contracts. Recheck against HEAD when starting implementation.
- [PR #17](https://github.com/edwardpyang/behavior-modeling/pull/17) describes a study run lasting over an hour on two cores; that is a motivation, not a profile or an independently measured result. Fixtures and timings in this plan are proposed and synthetic. Independence is across repetitions conditional on fixed configuration; adaptive calibration rounds and intentionally paired conditions are not independent.
- [PR #6](https://github.com/edwardpyang/behavior-modeling/pull/6) proposes sparse whole-history acceleration and a separately installed `socialsim_native` extension. Its native performance and compatibility have not been established.
- [JAX benchmarking guidance](https://docs.jax.dev/en/latest/benchmarking.html) documents JIT warm-up, synchronization and precision; [CubeCL](https://github.com/tracel-ai/cubecl) documents Rust kernels and CUDA support; [cudarc driver API](https://docs.rs/cudarc/latest/cudarc/driver/index.html) documents context, streams and device/host buffers. These establish candidate capabilities, not compatibility or speed on a specific device. Pin dependencies and verify on hardware before selection.

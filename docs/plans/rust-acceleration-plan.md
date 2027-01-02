# Optional Rust CPU and GPU acceleration for sparse networks

**Status:** 📋 Not started (2026-12-31). Updated for the [revised sparse network plan](sparse-networks-plan.md), which draws contacts in another way. Waits for milestones 2 to 4 of that plan, and for a study that needs more speed than they give.

_Original status: 📋 Not started (2026-12-31)._

## Goal

Measure whether generating a full sparse contact history in Rust reduces the time to a scored experiment. Make separate release decisions for a multicore CPU sampler and an NVIDIA GPU sampler, preserving the model and reproducibility guarantees.

## Scope

- Depends on the [sparse network plan](sparse-networks-plan.md) from [PR #4](https://github.com/edwardpyang/behavior-modeling/pull/4), as revised in [PR #7](https://github.com/edwardpyang/behavior-modeling/pull/7). Both merged a design and no code. Wait for a tested NumPy sampler and measured baseline before native implementation. Reconcile the interfaces below with the delivered code first.
- Keep dense `Network` as the default and NumPy as the portable sparse reference. Keep installation and imports usable with NumPy and SciPy alone. Use only synthetic workloads.
- Accelerate latent generation only. Python retains exact expectations, observation through `NetworkCell.draw_edges` and `Pipeline.kernel()`, estimation, scoring and experiment scheduling. No automatic backend selection, new engine, CuPy dependency, changes to other models or inference claims.

## Architecture

Proposed files after the sparse implementation lands. Only this plan changes in the planning PR.

```text
native/pyproject.toml, native/Cargo.toml, native/Cargo.lock  NEW  standalone maturin build and locked dependencies
native/src/lib.rs, native/src/cpu.rs, native/src/random.rs   NEW  PyO3 boundary, Rayon sampler and keyed draws
native/src/cuda/                                            NEW  one GPU implementation if selected
native/tests/                                               NEW  native invariants and parity fixtures
src/socialsim/_native.py                                    NEW  lazy adapter, configuration and errors
src/socialsim/sparse_network.py, src/socialsim/__init__.py   MOD  optional type and export after gates
tests/test_native_network.py                                NEW  conformance, packaging and process replay
research/contact_networks/{speed.py,README.md}               MOD  paired measurements and decision record
Makefile                                                    MOD  explicit native checks when opted in
docs/design.md, README.md, docs/plans/rust-acceleration-plan.md  MOD  support matrix, usage and status
```

Use one separately installed extension, `socialsim_native`. Keep the root Python build intact. Compile the CPU path independently of the optional CUDA feature. A CUDA-enabled build must run CPU draws without loading a driver. If only CUDA qualifies, keep the CPU prototype private.

## Public interfaces

Proposed opt-in frozen dataclass after qualification. Expose only the backend names that pass. All existing signatures stay unchanged. No callers require migration.

```python
class NativeNetwork(SparseNetwork):
    def __init__(
        self,
        groups: tuple[str, ...],
        group: Array,
        present: Array,
        probability: Array,
        persistence: float = 0.0,
        *,
        activity: Array | None = None,
        backend: Literal["rust", "cuda"],
    ) -> None: ...
    def draw(self, generator: Generator, block: int = BLOCK_PAIRS) -> DailyEdges: ...
    def expected(self, visibility: Array | None = None) -> Array: ...


class _Sampler(Protocol):
    def draw(
        self, group: Array, present: Array, probability: Array, persistence: float, activity: Array | None, key: int, block: int
    ) -> tuple[Array, Array, Array]: ...
```

Reuse the sparse draw adapter and inherited `expected`. For G groups, N people and D days, pass C-contiguous read-only int64 group IDs [N], boolean attendance [D,N], float64 probabilities [G,G] and optional fixed positive float64 activity [N]. Optional visibility [D,N] stays in Python. Exact expected counts have shape [D,G,G].

One native call returns owned int64 day, left and right arrays [E], sorted lexicographically with unique edges, left < right and present endpoints. Validate via the existing wrapper including `check_seen`. Construct `DailyEdges` once, retaining D and N for E = 0. Reject invalid sizes and signed 64-bit overflow before allocation.

Keep only an immutable descriptor in the cell. Record the backend, algorithm version and extension build identity through `manifest.describe`. Log device, driver, compiler and thread settings with the run. Keep live pools, pointers and device handles out of pickle and manifests. Raise actionable errors for missing wheels, incompatible versions, unavailable devices or exhausted memory. Never switch algorithms on failure.

## Implementation order

At every milestone update the dated status here, retaining the original in italics. Record counts and name failures and skips. Include locked Rust tests in the opt-in native check from milestone 2 onward. Run affected stream and multiprocessing tests separately before the full check. Stop on failed checks.

### 1. Establish the baseline and a stopping rule

Freeze the benchmark below. Profile NumPy in `Experiment.run`. Measure setup, `truth()`, `recorded()`, generation, validation, observation, aggregation and scoring separately. Measure each expectation once per cell per run. Expected counts always add up classes of equal people. Report the number of classes, because the work is still quadratic if everyone has a different activity. Verify timing totals against wall time in a serial run.

A scratch NumPy prototype of the revised design gives a first idea. It is not reviewed code. On the primary case below, with one worker on an ARM core, ten repetitions took 6.0 s, and drawing took 92 to 93% of that. So the ceiling is about 13×, and the stopping rule does not end this plan. Within a draw of 0.56 s, choosing people by weight took about a third, merging and sorting contacts another third, and following runs about a quarter. Measure this again on the delivered sampler. Try cheaper ways of choosing and merging in NumPy first, because they need no new dependency.

Estimate the maximum gain from eliminating generation entirely. For a serial time fraction f spent in replaceable work the ceiling is 1/(1 − f). When f ≤ 0.5, stop for that target if repeated measurements confirm the limit. For concurrent baselines measure wall time with generation replaced by replay of precomputed edges, accounting for replay overhead and overlap. Do not sum worker times to infer the ceiling. Scope any optimization of exact expectations separately. Run `make check`.

### 2. Prove the extension boundary

Build a private test wheel and a deterministic fixture sampler. Check dtypes, bounds, finite inputs and ownership. Copy borrowed buffers before releasing Python with `Python::detach`. Keep worker threads free of Python objects. Include copies and conversion in measurements. Verify clean installs with and without the wheel, one call per history, invalid input errors, empty output and manifest round trips. Run `cargo test --locked` in `native/` and `make check`.

### 3. Implement and measure the Rust CPU candidate

Port the revised sampler first in serial: Poisson numbers of proposals for each pair of groups, both people chosen in proportion to activity, the chance log(1 + x) / x to keep a proposal, merged repeats, and persistent runs. Where a pair of groups expects more proposals than it has pairs, list its pairs in blocks, as the reference does. There are no activity buckets, upper bounds or ranks. Keep the sparse plan's treatment of absences, re-entry and expiry. Hold no table of all pairs. Then parallelize new contacts with a bounded local Rayon pool. Days are independent before runs are followed, so a day is the natural unit of work. If one day is too large, split the mean number of proposals into fixed parts, draw each part as its own Poisson number, and merge repeats across the parts. Draw the marks and lengths of runs only after merging, in canonical order, so that a pair has one of each. Follow the runs in order of days. Limit how many days are held at once, because each holds its own proposals. Merge by canonical keys, independent of task completion order. Default to one native thread per process. Read a positive `SOCIALSIM_NATIVE_THREADS` setting at initialization. Create pools locally after process startup and join them before returning. Budget workers × threads against the allocated cores.

Require the statistical and replay checks below in serial and parallel. Test process startup after a previous threaded draw, including a timeout for hangs. Measure the CPU gate. Reapply the ceiling check to the fastest eligible CPU baseline before GPU work, even if Rust misses its release threshold. Run native tests and `make check`.

### 4. Compare GPU approaches in a disposable prototype

Use the same synthetic proposals and random inputs for [CubeCL](https://github.com/tracel-ai/cubecl) Rust kernels and [cudarc](https://docs.rs/cudarc/latest/cudarc/) with CUDA kernels. Exercise choosing people by weight, keeping proposals, and sorting and merging repeats. Compare each with a scalar enumeration including extreme weights and large indices.

On one target GPU (for example, a GeForce RTX 5080) record build and driver requirements, supported precision, cold compilation, synchronized warm throughput, transfers, peak memory and maintenance burden. Reject incorrect or unbuildable options. Prefer the faster viable option if repeatable, breaking ties by fewer toolchain requirements. Choose at most one. If neither qualifies, record why and stop GPU work. Run `make check`.

### 5. Validate a full GPU history

Keep input arrays, proposals and active runs on device across days. Advance dependent days in order, batch the new contacts of several days, compact deterministically and transfer the final packed history back together. Bound scratch space and detect output overflow explicitly. Avoid per-day host reads or callbacks. Count all synchronization, allocation, transfers and sorting. Verify against the full test suite on real hardware.

Start with one process and one device. Initialize lazily in the owning process. Never inherit a live CUDA context through fork. Before export, demonstrate safe process startup, bounded per-device concurrency and replay with multiple workers. If the current runner cannot guarantee this, keep CUDA experimental and propose a separate runner change. Run native GPU tests and `make check`.

### 6. Decide and document

Publish commands, environment, measurements, skips and separate CPU and CUDA verdicts. For each passing backend verify wheels on each advertised Python, OS and device combination, demonstrate explicit selection and document limits. Verify a clean Python-only installation, untouched README examples and dense checksums. If neither qualifies, retain the benchmark findings and leave the API unchanged. Run `make check`.

## Testing strategy

### Model and stream checks

- Use the sparse plan's check of every possible history of a pair, computed from the table of transitions, for persistence of 0, 0.64 and 1, with absences and chances from 0 to 1. Check deterministic histories exactly. For stochastic cases predeclare seeds and 10,000 independent tiny histories per fixture. Check moments against analytic values within five Monte Carlo standard errors plus documented rounding tolerance. Use exact binomial checks for rare events.
- Compare joint outcomes for pairs sharing an endpoint, return frequencies and daily group counts with the analytic law. Check outages, retention and `SameGroupShare` against dense simulations with independent streams. Report simulation uncertainty, empty denominators and failures. A faster draw cannot correct observation bias.
- Consume exactly `generator.bytes(16)` once per valid draw, including empty output. Pass the full unsigned little-endian key. Define a versioned mapping to independent substreams by day, purpose and part of a day as applicable. Fix the parts independently of block size, attendance and execution order. Never seed from thread, process or device IDs.
- Require bitwise replay within each pinned backend for blocks 1, 7 and default, reordered cells, thread and worker counts and both common-random-number settings. Test zero and high-bit keys, unchanged continuation of the parent stream, unrelated pairs after a schedule change, pickle and dataclass replacement. Compare distributions across backends. Disable unsafe floating-point reassociation.
- Test pair codes above 2³¹, both sides of the switch from proposing to listing, days split into parts, repeats across parts, zero and saturated probabilities, very uneven activity, noncontiguous inputs, mutation, invalid outputs, missing drivers and bounded allocation failures. A skipped GPU job cannot qualify a GPU release. Run each native process test in a fresh subprocess with a 60-second timeout and capture stderr, exit status and start method.

### Proposed benchmark and release gates

- The primary synthetic case has 10,000 people equally split across eight groups, 28 days, persistence 0.64, within-to-between probability ratio 4:1 calibrated to mean degree ten at full attendance and unit activity. Cycle fixed weights 0.5, 1 and 1.5 within group. Use independent 70% attendance, 80% independent pair retention, `SameGroupShare` and ten repetitions per experiment. Freeze the roster and schedule across candidates. Use fixture seed 1729 and trial seeds 1001–1007, independent of the statistical tests.
- Include 400 and 2,000 people, full attendance, unit weights, high density and continuous Gamma activity (shape 0.5, scale 2) as diagnostics. Time 100,000 people for generation only. The prototype took 11 s, with a peak of 713 MiB with Gamma activity and 70% attendance, and 1,271 MiB with full attendance. Report output sizes. Keep stress cases separate from the primary decision.
- Use one warm-up and seven paired trials alternating backend order. Time a complete scored experiment including host copies, synchronization and exact expectations. Report cold start and first compilation separately. Report median, interquartile range and a 95% percentile interval for the median paired baseline/candidate time ratio using 10,000 resamples of whole timing pairs.
- Compare Rust with sparse NumPy and CUDA with the fastest validated CPU baseline on the same machine, including a correct private Rust prototype even if it missed 2×. Allow four physical cores, pin unrelated math pools to one thread and report one- and two-worker results. In separate calibration runs select the faster of those worker counts for each CPU baseline and Rust candidate, using four total Rust threads. Freeze those settings before timing. Use one GPU owner for the primary GPU run and report a matched one-worker CPU comparison alongside it. Preflight a 1 GiB host peak per process, ten minutes per case and a device budget of the smaller of 4 GiB or half the installed VRAM. Measure parent and each worker separately, plus peak device allocation. Report failures, timeouts and absent baselines without inferred speedups.
- On the primary case require at least 2× median end-to-end speedup with the lower interval endpoint above one, passing memory, correctness, reproducibility and installation checks. Keep the default unchanged. These are proposed thresholds. There are no native speed measurements yet.

## Risks and Gaps

| Risk                                                  | Resolution                                                                                  |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Sparse implementation diverges from this plan         | Recheck the actual contract and performance before adding dependencies.                     |
| Faster drawing is not needed                          | The NumPy prototype already runs the primary case in 6 s. Wait for a study that needs more. |
| A native part draws marks before repeats are merged   | A pair would get two marks. Draw them after merging, and test it with forced repeats.       |
| Irregular sparse work leaves GPU lanes idle           | Measure a complete history and experiment before export.                                    |
| An output buffer fills or a driver fails mid-draw     | Fail the draw explicitly. Test recovery on the next fresh run.                              |
| Parallel scheduling changes draws or hangs after fork | Use stable logical IDs, bounded pools and subprocess replay under a timeout.                |
| GPU coverage is unavailable in normal CI              | Require a recorded hardware run for each supported configuration.                           |

## Assumptions and sources

- [Design](../design.md), [runner](../../src/socialsim/experiment.py), [recording](../../src/socialsim/network_observation.py) and [manifest](../../src/socialsim/manifest.py) define the current boundaries. The [sparse plan](sparse-networks-plan.md) documents earlier exploratory timings and the proposed sampler law. Recheck those costs on the target machine.
- The [NVIDIA GPU list](https://developer.nvidia.com/cuda/gpus) identifies compute capability for device selection. Verify the chosen toolchain against the actual card before timing it.
- [PyO3 parallelism](https://pyo3.rs/main/parallelism), [Rayon local pools](https://docs.rs/rayon/latest/rayon/struct.ThreadPoolBuilder.html) and [maturin packaging](https://www.maturin.rs/tutorial.html) support the proposed approach. Pin tested versions at implementation. Neither packaging compatibility nor GPU speed is established for this project.

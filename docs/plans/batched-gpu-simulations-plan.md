# Play and score many simulated sets of games on a GPU

**Status:** 📋 Not started (2027-01-02). Rewritten after [PR #17](https://github.com/edwardpyang/behavior-modeling/pull/17) was merged and its code was measured. Milestones 1 and 2 are worth doing now. The others wait for the test in "When to build".

_Original status: 📋 Not started (2027-01-01). The first version moved only the simulation to a GPU, compared four runtimes, and was written against an earlier version of PR #17._

## Goal

Cut the time of a whole study of the [Detective Game](../../research/detective_game/README.md), not the time of one draw. Most of that time goes to `Again`: play 120 games once more, and ask the same questions, 3,200 times.

## Scope

**In:** `Again`, both `play` and the fits of `mixed` that score it. First on the processor, then, if it is worth it, on a GPU with [MLX](https://github.com/ml-explore/mlx), which runs the same Python code on Apple and on Nvidia hardware.

**Out:**

- `Worth`, `Match` and `Tune`. They repeat 72, 5 and 10 times. `Match` and `Tune` also go round by round, each depending on the last.
- `Experiment`, `run_outbreaks`, `Epidemic` and every public signature. One study does not show what a general interface needs.
- Rust, CubeCL, cudarc and JAX. They come back only if MLX passes milestone 3 on speed and then fails for another reason. [PR #6](https://github.com/edwardpyang/behavior-modeling/pull/6) is a separate question, and neither plan waits for the other.
- A new runtime dependency. `socialsim` needs only NumPy and SciPy, and so does the study without a GPU.

### What was measured

The merged code at `c90d488`, on one ARM Cortex-A78 core with one BLAS thread. Medians of three to five runs, in the shape of the experiment: 120 games, 20 people, up to 78 clues, 480 seconds.

| Work for one repetition |   Play |  Score | Most that faster play alone can give |
| ----------------------- | -----: | -----: | -----------------------------------: |
| `Again`                 | 1.32 s | 1.64 s |                                 1.8× |
| `Worth`                 | 4.24 s | 6.96 s |                                 1.6× |

- **Play alone is not enough.** Scoring stays, so even free play falls short of 2×.
- **Three quarters of the scoring is `mixed`.** With that and `play` gone, about 0.41 s is left, so the limit becomes 7×. Inverting its small matrices takes only about 4% of the scoring. Most of the rest adds up rows by person and by clue.
- **Batches do not help the processor.** One set takes 1.35 s to play alone and 1.65 s in a batch of eight, and 0.81 s against 0.96 s for one `answer`. The arrays are already large enough that calling NumPy costs little, and larger ones fit its caches less well.
- **Adding up rows with a sparse matrix does help.** One `answer` fell from 0.81 to 0.63 s, and in the one set compared, every answer was the same to the last digit.
- **32 bits are enough for the fits.** In 12 simulated sets, `mixed` with every array and sum in 32 bits settled in all 36 fits, and no coefficient moved by more than 0.05% of its standard error. The ratios moved by up to 0.0001. So a GPU without 64-bit numbers will do.

### What a GPU could give

These are estimates, not measurements. `play` keeps about 100 bytes for each of 187,200 pairs of a person and a clue and touches them 480 times, which is 9 GB a set. The fits touch about 4 GB. Both are limited by memory, so assume 60% of the published bandwidth: 410 GB/s for an M2 Max and 960 GB/s for an RTX 5080. What is left runs on eight cores, which are either as fast as the one measured or 2.5 times as fast. That factor is a guess.

|                                  | Eight cores alone | M2 Max GPU | RTX 5080 |
| -------------------------------- | ----------------: | ---------: | -------: |
| Play only, gain over eight cores |                1× |   1.3–1.5× | 1.5–1.7× |
| Play and fits, the same          |                1× |   2.0–3.6× | 3.5–5.0× |
| Play and fits, all 3,200 sets    |          8–20 min |    4–6 min |  2–4 min |

The RTX 5080 has 2.3 times the bandwidth of the M2 Max and about four times its arithmetic. So it should be two to four times as fast on the device, but only 1.4 to 1.7 times as fast for the whole study.

### When to build

Milestones 1 and 2 are small and stand alone. Go on to milestone 3 only if one of these holds after them:

- the study still takes more than 30 minutes on every core of the machine it runs on, or
- a planned study needs at least ten times as many sets, and is named here.

By the estimates above the present study will not pass. It would save minutes.

## Architecture

```text
research/detective_game/persuade.py                MOD  milestone 2: faster sums in `mixed`
research/detective_game/speed.py                   NEW  milestone 1: times each part on made-up games
research/detective_game/device.py                  NEW  milestone 4: `play` and `mixed` for a batch, with MLX
research/detective_game/detective_game.py          MOD  milestone 4: `--device`, off by default
research/detective_game/test_device.py             NEW  milestone 4
research/detective_game/README.md                  MOD  how long it takes, and on what
pyproject.toml                                     MOD  milestone 4: an optional group for MLX
```

The probe of milestone 3 is a scratch file in `.tmp/`, run with `uv run --with`.

**What runs where.** The device plays a batch of sets and fits the nine models of each: three for all games, and three for each kind of clues. The processor does the rest of `answer` and `facts`, which needs quantiles, counts and lists of varying length. One process owns the device, and the others get plain NumPy arrays.

**What changes shape.** `play` keeps lists of the showings that can still act. On the device these become one cell for each neighbor of each pair, with the second it began and what it is worth, and a mask. Clues are padded to the most in any game, as `Seats.exists` has it already. Episodes of showing and withdrawing get a fixed number of places, and a set that needs more fails by name.

**What stays within one set.** `play` and `answer` sort clues into fifths by quantiles over *all* games of a side. A batch must never pool sets for that.

## Public interfaces

None change. Inside the study:

```python
@dataclass(frozen=True)
class Batch:
    """Work for some repetitions of one world: what ``Again`` returns for each of them, in order."""

    places: Seats
    players: tuple[Player, ...]
    name: str

    def __call__(self, numbers: Array) -> list[tuple[list[list[float]], list[float]]]: ...


def play_many(places: Seats, player: Player, keys: Array) -> Record: ...


def mixed_many(answer: Array, design: Array, used: Array) -> Mixed: ...
```

Every field of the `Record` and of `Mixed` gets a first axis of sets, `[sets, games, people, clues, ...]`. `keys` is `[sets]`, 64-bit. `answer` and `used` are `[sets, games, people, clues]`, and `design` has one more axis of columns. `persuade.answer` gets an optional argument for fits made elsewhere, so there is one version of everything that stays on the processor.

**Random numbers.** The key of a set comes from `rng.stream(SEED, number, name, str(side))`, the same four names as now, and is then split by purpose and second. So a set does not depend on the size of its batch, its place in it, or the other worlds. The draws differ from those of the processor. Results from the two are never mixed in one world, and each is saved with the name of what drew it.

## Implementation order

Each milestone ends in `make check` and an updated status here.

1. **Measure on the machines that would run it.** `speed.py` times `play`, `mixed` and the rest of `answer` on made-up games, alone and with a worker on *every* physical core, at one BLAS thread each. Run it on the M2 Max and on the desktop, and put the results here in place of the estimates.
1. **Make the processor faster.** Add up rows in `mixed` with a sparse matrix. Saved results must not change by a digit, and `test_the_mixed_model_matches_a_plain_one` must still pass. Do not batch. Then apply "When to build". **Stop here unless it passes.**
1. **Probe MLX, for two days at most.** One scratch file with the 480 seconds of `play` and the steps of `mixed`, in 32 bits, for batches of 1, 8, 32 and 128 sets. The same file runs on both machines. Count compiling and copying, and wait for the device before reading the clock. The small inversions may need their own code, see "Assumptions". Together with the rest of `answer` on every core, the whole of `Again` must take at most half as long as milestone 2 on the same machine. **Stop if it does not.** A machine that fails is dropped, and the other can go on.
1. **Build `device.py`** and pass the tests below.
1. **Decide.** Run the whole study both ways on one machine. Release it, off by default, if it takes at most half as long and the answers agree. If not, keep the findings here and remove the code.

## Testing strategy

Matching the *distributions* of two programs is expensive. To show that a chance near 0.005 agrees within 0.002, with 90% power, takes about 27,000 sets from each, and one near 0.05 within 0.005 takes about 41,000. That is 22 to 34 hours of one core for each world, for a study of 2.6 in all. So compare the two on **the same random numbers** wherever possible, and leave only the numbers themselves to statistics.

| What                      | Checked against                                                                                                                                                                                                        | Why it is independent                                      |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| The rules of a second     | A plain loop over people and clues in the test, on tiny games. Both read each draw from a table by cell, second and purpose. Records must be equal, apart from draws within rounding of the chance, which are counted. | It shares no code, and nothing is left to chance.          |
| The rules of a whole game | `test_simulated_games_keep_to_the_rules`, `test_rates_are_those_that_were_asked_for` and `test_drifts_have_the_size_and_company_that_was_asked_for`, run on the device too.                                            | They check records by counting, and not by another `play`. |
| The fits                  | `mixed` on the same records, in 64 bits. Coefficients within 1% of a standard error, and the same fits marked as not estimable.                                                                                        | The processor's version is checked against a plain one.    |
| Batches                   | The same sets in batches of 1, 7 and 32, in another order, and next to another world. Records must be equal on one machine.                                                                                            | Any pooling or reuse of keys shows.                        |
| Random numbers            | Uniforms and gammas against their distributions; effects of people shared across clues, and of clues across people; no correlation between sets, or between neighbors in a batch.                                      | The laws are known.                                        |
| Everything together       | 2,000 sets of the steady world and of one that drifts, from each program. Compare means, spreads, and how often each question is called significant at 0.05, with intervals for the differences.                       | It looks for what the others missed. It is not the proof.  |
| Failures                  | Too many episodes, too little memory, no device, and records where nothing can be estimated.                                                                                                                           | Each must fail by name, or give NaN. Nothing is left out.  |

The last comparison can see a difference of about 1.4 points in a chance of 0.05, and no smaller one. Report that with the result.

Ordinary CI has no GPU, so `test_device.py` is skipped there by name. Nothing is released without a recorded run on each machine that is supported.

## Risks and Gaps

| Risk                                                                            | Resolution                                                                                                                                                    |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| It is built for a study that takes minutes.                                     | "When to build", and a stop after milestones 2 and 3.                                                                                                         |
| The estimates are wrong, for example because of many small steps on the device. | Nobody relies on them. Milestone 3 measures before anything is built.                                                                                         |
| A weak comparison flatters the GPU.                                             | Compare with milestone 2 on every core of the same machine, and time the whole of `Again`.                                                                    |
| 32 bits change an answer in a world not tried yet.                              | The test of the fits covers all five worlds and sparse records. If it fails, leave those fits on the processor, and apply the limit of 1.8×: that means stop. |
| Drawing with a key for each set is slow or wrong on a device.                   | It gave the right draws with MLX 0.33.0 on a processor. Check it first in milestone 3, or write the generator by hand.                                        |
| MLX behaves differently on Apple and on Nvidia hardware.                        | Run every test on both. Support only what passed.                                                                                                             |
| A batch does not fit in memory.                                                 | Measure the peak in milestone 3, and choose the size before the run. Fail if it does not fit, and do not fall back quietly.                                   |
| The model changes again and the two versions drift apart.                       | The comparison on the same random numbers breaks at once. If the model is still changing, do not start milestone 4.                                           |
| Faster is taken for better evidence.                                            | More sets narrow the error of the simulation. They do not answer what the study's README says it cannot.                                                      |

## Assumptions

- The times above come from one slow machine. The split between play and score may differ on others, and milestone 1 finds out.
- The study ran in about 80 minutes on two cores, which fits 3,200 sets of 3 s. Nobody has timed it on the M2 Max or the desktop.
- MLX has no 64-bit numbers on a GPU, on Apple or Nvidia hardware, by its [documentation](https://ml-explore.github.io/mlx/build/html/python/data_types.html). It [installs](https://ml-explore.github.io/mlx/build/html/install.html) on macOS 14 for Apple, and on Linux for Nvidia. A desktop that also starts Windows must run Linux for this.
- MLX could not invert matrices on a GPU in 2024, by [issue 1238](https://github.com/ml-explore/mlx/issues/1238). Nobody has checked version 0.33.0 on a device. Milestone 3 does.
- Bandwidths and arithmetic are published peaks: [RTX 5080](https://nanoreview.net/en/gpu-compare/geforce-rtx-5080-vs-apple-m5-ultra-gpu-80-core) and [M2 Max with 38 cores](https://hmc-tech.com/gpus/apple-38-core-m2-max-vs-apple-32-core-m5-max). The M2 Max with 30 cores has less arithmetic.
- The number of sets in "Testing strategy" is for two one-sided tests at 5% with no true difference.

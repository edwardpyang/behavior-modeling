# Agent Guide

Conventions for this repository: `socialsim`, a Python library that simulates a known world, passes it through imperfect observation, and scores how well statistics recover the truth. Studies that use it live in `research/`.

## Working rules

- Inspect the current branch and worktree before editing. Preserve unrelated user changes.
- Use code, tests and current documentation as the source of truth. Plans can become stale; verify them.
- Put disposable scripts and intermediate files in the gitignored `.tmp/` directory.
- **This repository is public.** Never commit records, unpublished counts, or unpublished results from another project. Load those from a path outside the repository. Studies may use made-up data, labeled as such, or published totals, with the source cited beside them.
- Write implementation plans to `docs/plans/<slug>-plan.md`. Each has a dated `**Status:**` line under its title, updated in the same change that moves the work. `.rules/plan-review.md` owns the lifecycle.

| Change area                                                | Required reading                                                  |
| ---------------------------------------------------------- | ----------------------------------------------------------------- |
| Any Python implementation                                  | `.rules/python-style.md`, `.rules/dry.md`, `.rules/solid.md`      |
| Worlds, engines, observation stages, estimators or studies | `.rules/statistical-honesty.md`, [docs/design.md](docs/design.md) |
| A feature plan or multi-milestone implementation           | `.rules/plan-review.md`, `.rules/testing-workflow.md`             |

| Task                                                  | Required skill                  |
| ----------------------------------------------------- | ------------------------------- |
| Plan a new feature, refactor, or architectural change | `.skills/plan-feature/SKILL.md` |

`.claude/skills` is a symlink to `.skills/`, and `CLAUDE.md` is a symlink to this file. Edit the originals.

## Tooling and verification

```bash
uv sync
make lint   # pyrefly + ruff check + ruff format --check + mdformat --check
make test   # tests/ and research/
make check  # both
```

- Every function signature needs type hints (ruff `ANN`); tests are exempt.
- Runtime dependencies are NumPy and SciPy only. `statsmodels` and `pandas` are references for tests.
- The Python examples in `README.md` are executed by `tests/test_readme.py`, which also compares their output.

| Change                       | Required completion check                                       |
| ---------------------------- | --------------------------------------------------------------- |
| Python code or configuration | `make check`                                                    |
| Documentation only           | `git diff --check` and `uv run mdformat --check <edited-files>` |

Never run `mdformat` on `.skills/**/SKILL.md`. It destroys the frontmatter.

## Invariants

Breaking one of these gives wrong answers without an error. [docs/design.md](docs/design.md) has the reasons.

- **One kernel.** Every engine takes its observation probabilities from `Pipeline.kernel()`.
- **Outbreak draws agree with expected records.** `tests/test_outbreak.py` checks both kinds of cell with links and cases missed.
- **Draws of pairs agree with expected records.** `tests/test_timing.py` checks each error in `Dates` alone and all together. Add new errors there.
- **Draws of networks agree with expected records.** `tests/test_network_observation.py` checks activity, persistence, absences, visibility and lost contacts, alone and together, for `Network` and `SparseNetwork`. Add new ones there. `tests/test_sparse_network.py` also checks the chance of every history of a pair.
- **Recording never changes who meets.** `NetworkCell` draws every contact before anything about recording, and each pair uses one random number a day. The block size then changes nothing. `SparseNetwork` takes 16 bytes from the generator for every draw, and no more.
- **Settings cannot change.** A dataclass that holds arrays and describes a condition inherits from `Settings` in `arrays.py`, and passes arrays through `own` if it has its own `__post_init__`. Add new ones to `tests/test_settings.py`.
- **Epidemics agree with a loop over every contact.** `tests/test_epidemic.py` checks persistence, activity, isolation, changing contacts, protection, arrivals and chosen first cases, alone and together, for every way in which `Epidemic` can draw them. Add new ones there, and new ways to `WAYS`. `Epidemic` relies on pairs that do not affect each other, so a network without that needs another way to draw.
- **Campaigns agree with a loop over every exposure.** `tests/test_campaign.py` checks each setting of `Campaign` alone and all at once. Add new ones there.
- **Early growth leaves out the infector.** Check any change to it with lasting pairs, where counting the infector shows.
- **Engines agree on expected counts.** Each must match `World.expected()` for every setting. `tests/test_engines.py` checks this; add new engines there.
- **Streams are named.** Get randomness from `rng.stream(seed, repetition, component, scope)`. Never seed from a worker, a loop position or the clock.
- **Results do not depend on worker count**, or on which other cells are in the experiment.
- **An experiment names its estimand.** Do not add a result that reports bias without saying bias in what.
- **Failures are counted.** An estimator returns `NOT_ESTIMABLE` on sparse data, and the summary reports how often.

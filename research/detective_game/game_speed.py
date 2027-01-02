"""How long does the study take with and without a GPU? This times made-up games of the same size, and needs no records.

``Again`` is almost all of the study: play all games once more, and ask the same questions.
"""

import argparse
import os
import time
from collections.abc import Callable
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # Before NumPy is loaded: each process is to use one core.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from again import GROUPS, Again, Found, ask, of_side, repeat_batches
from games import SIZE, Seats
from logs import encode, keys_of
from persuade import LIKED, QUESTIONS, filings, sight
from players import Drift, Player, play
from repeats import Fit

from socialsim.arrays import Array
from socialsim.repeat import repeat

DRIFTS = {"tastes stay the same": Drift(0.0, True), "the whole game drifts, by 1": Drift(1.0, True)}
RINGS = (1, -1, 10)  # Everyone sees the two beside them, and the one across.
SLOW = np.array([0.3, 0.1, 0.05, 0.04, 0.03, 0.03, 0.02])
# All of this is made up.
PLAYER = Player(
    Fit(
        np.array([1.0, 0.8, 0.8]),
        np.array([[0.05, 0.12, 0.25, 0.5, 0.75, 0.9, 0.9, 0.75, 0.5, 0.4, 0.2], [0.12, 1.0, 1.75, 1.25, 1.0, 0.75, 0.6, 0.5, 0.4, 0.25, 0.15]]),
        np.linspace(0.8, 1.2, 8),
        2.0,
        3.0,
        np.ones(1),
        np.ones(1),
        0,
    ),
    (0.8, 0.4),
    (0.1, 0.3),
    np.r_[0.2, np.full(8, 0.8)],
    (SLOW, np.linspace(0.5, 1.5, LIKED)),
    (np.stack([2 * SLOW, SLOW]), np.tile(np.linspace(1.5, 0.5, LIKED), (2, 1))),
    SLOW,
)


def made_up(games: int, clues: int = 80) -> Seats:
    """Return games in which everyone begins with the same number of clues, and half of which have linked ones."""
    near = np.sort((np.arange(SIZE)[:, None] + RINGS) % SIZE, axis=1)
    far = np.full((SIZE, 6), SIZE)
    for seat in range(SIZE):
        others = sorted(set(near[near[seat]].ravel()) - {seat, *near[seat]})
        far[seat, : len(others)] = others
    generator = np.random.default_rng(0)
    begins = np.zeros((games, SIZE, clues), bool)
    for game in begins:
        game[np.arange(clues) % SIZE, generator.permutation(clues)] = True
    return Seats(np.tile(near, (games, 1, 1)), np.tile(far, (games, 1, 1)), begins, np.arange(games) % 2 == 0, np.zeros(games, bool))


def seconds(work: Callable[[], Any], times: int = 1) -> float:
    """Return the median time that something takes."""
    taken = []
    for _ in range(times):
        begin = time.perf_counter()
        work()
        taken.append(time.perf_counter() - begin)
    return float(np.median(taken))


def breakdown(work: Again, batch: int) -> str:
    """Say how long the GPU takes for one batch, when nobody else is at work."""
    from device import mixed_many, play_many

    keys = [keys_of([work.stream(number, side) for number in range(batch)]) for side in range(2)]
    sides = list(zip(work.sides(), work.players, keys, strict=True))
    record = play(work.places, PLAYER, np.random.default_rng(1))
    codes = np.stack([encode(filings(work.places, record, sight(work.places, record)))] * batch)
    groups = [codes[:, of_side(work.places.linked, name)] for name in GROUPS]
    played = seconds(lambda: [play_many(places, player, key) for places, player, key in sides], 3) / batch
    fitted = seconds(lambda: [mixed_many(mine) for mine in groups], 3) / batch
    left = sum(fit is None for mine in groups for one in mixed_many(mine) for fit in one)
    return f"on the device: play {played:.4f} s a set, fits {fitted:.4f} s a set, {left} of {9 * batch} fits left to the processor"


def worlds(places: Seats) -> list[Again]:
    """Return two worlds in which answers are compared."""
    return [Again(places, (PLAYER._replace(drift=drift),) * 2, name) for name, drift in DRIFTS.items()]


def show_agreement(name: str, there: Array, here: Array) -> None:
    """Compare answers, [sets, QUESTIONS], in games that the processor played with those in games that a GPU played."""
    sets = len(here)
    print(f"\n{name}, {sets} sets each: processor, GPU, difference in standard errors, ratio of spreads, and how often above")
    print("the 95th percentile of the processor, which should be 5% give or take the standard error")
    for place, question in enumerate(QUESTIONS):
        one, two = there[:, place], here[:, place]
        error = np.sqrt((one.var(ddof=1) + two.var(ddof=1)) / sets)
        above, usual = (two > np.quantile(one, 0.95)).mean(), (2 * 0.05 * 0.95 / sets) ** 0.5
        print(
            f"  {question:48s}{one.mean():8.4f}{two.mean():8.4f}{(two.mean() - one.mean()) / error:7.2f}{two.std() / one.std():7.3f}"
            f"{above:8.1%} ({usual:.1%})"
        )


def answers(runs: list[Found]) -> Array:
    """Return the answers for all games, [sets, QUESTIONS]."""
    return np.array([one[0] for one, _ in runs])


def main(argv: list[str] | None = None) -> None:
    """Time both, and compare."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--sets", type=int, default=256, help="Repetitions to time. The study has 3,200.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="As many as there are physical cores.")
    parser.add_argument("--batches", type=int, nargs="*", default=[8, 16, 32], help="Repetitions to play at once on a GPU. Give none to skip it.")
    parser.add_argument("--agree", type=int, default=0, help="Also compare the answers in so many sets from each, 2000 for example.")
    args = parser.parse_args(argv)
    places = made_up(args.games)
    work = Again(places, (PLAYER, PLAYER), "speed")
    record = play(places, PLAYER, np.random.default_rng(1))
    print(f"{args.games} games, {np.isfinite(record.decided).sum():,} clues filed, {args.workers} workers")
    print(f"one core: play {seconds(lambda: play(places, PLAYER, np.random.default_rng(1)), 3):.2f} s", end=", ")
    print(f"score {seconds(lambda: ask(places, record), 3):.2f} s")
    usual = seconds(lambda: repeat(work, args.sets, args.workers)) / args.sets
    print(f"processor, {args.workers} workers: {usual:.3f} s a set, {usual * 3200 / 60:.1f} min for 3,200")
    if not args.batches:
        return
    # Everything without the GPU comes first: processes should not be copied once it is in use.
    there = [answers(repeat(one, args.agree, args.workers)) for one in worlds(places)] if args.agree else []
    import mlx.core as mx

    print("device:", mx.default_device(), mx.device_info().get("device_name", ""))
    for batch in args.batches:
        first = seconds(lambda batch=batch: repeat_batches(work, batch, args.workers, batch))
        mx.reset_peak_memory()
        taken = seconds(lambda batch=batch: repeat_batches(work, args.sets, args.workers, batch)) / args.sets
        print(
            f"batches of {batch}: {taken:.3f} s a set, {taken * 3200 / 60:.1f} min for 3,200, {usual / taken:.1f} times as fast, "
            f"{mx.get_peak_memory() / 2**30:.1f} GiB, first batch {first:.1f} s"
        )
        print("  " + breakdown(work, batch))
    for one, known in zip(worlds(places), there, strict=False):
        show_agreement(one.name, known, answers(repeat_batches(one, args.agree, args.workers, args.batches[-1])))


if __name__ == "__main__":
    main()

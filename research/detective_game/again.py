"""Play all games once more without persuasion, and ask the same questions: once, or many times on a GPU."""

import multiprocessing
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from games import SIDES, Record, Seats
from logs import Log, encode, keys_of, unpack
from persuade import LIKED, Answers, Mixed, answer, filings, sight
from players import Player, habits, play

from socialsim import rng
from socialsim.arrays import Array

SEED = 1
GROUPS = ("all", *SIDES.values())
NOT_FITTED = (None, None, None)
FACTS = (
    "clues shown by a neighbor",
    "share of them filed",
    "share of those kept",
    "share of rejected clues that another neighbor then shows",
    "starting clues withdrawn",
    "kept clues withdrawn",
    "withdrawn clues shown again",
    *(f"taken back in 100 minutes, {place} of {LIKED} by how well liked" for place in range(1, LIKED + 1)),
)
AHEAD = 2  # Batches that wait for the processor, at most.

type Found = tuple[list[list[float]], list[float]]  # Answers to each question by group, and FACTS.


def of_side(linked: Array, name: str) -> Array:
    """Say which games belong to a group."""
    mine: Array = np.ones(linked.size, bool) if name == "all" else linked == (name == SIDES["t"])
    return mine


def part(places: Seats, record: Record, mine: Array) -> tuple[Seats, Record]:
    """Return some of the games."""
    return Seats(*(column[mine] for column in places)), Record(*(column[mine] for column in record))


def facts(places: Seats, record: Record, found: Answers) -> list[float]:
    """Return what anybody can count in the records, real or simulated, in the order of FACTS."""
    habit = habits(places, record, found)
    filed, kept = habit.filed.sum(), habit.kept.sum()
    left = habit.leave[0].sum((1, 2))
    rates = 100 * habit.back[0].sum(1) / habit.back[1].sum(1)
    return [float(found.asked.sum()), filed / found.asked.sum(), kept / filed, found.again / (filed - kept), *left, habit.return_[0].sum(), *rates]


def ask(places: Seats, record: Record, fits: Sequence[Sequence[Mixed | None]] = (NOT_FITTED,) * 3) -> Found:
    """Ask every question of all games and of each kind of clues, and count the facts of all games. ``fits`` are for ``answer``, by group."""
    found = [answer(*part(places, record, of_side(places.linked, name)), made) for name, made in zip(GROUPS, fits, strict=True)]
    return [one.values.tolist() for one in found], facts(places, record, found[0])


@dataclass(frozen=True)
class Again:
    """Work for one repetition: play all games once more, and ask the same questions."""

    places: Seats
    players: tuple[Player, ...]
    name: str

    def __call__(self, number: int) -> Found:
        streams = (self.stream(number, side) for side in range(len(SIDES)))
        drawn = [play(places, player, stream) for places, player, stream in zip(self.sides(), self.players, streams, strict=True)]
        return ask(self.places, self.together(drawn))

    def stream(self, number: int, side: int) -> np.random.Generator:
        """Return the random numbers for one side of one repetition."""
        return rng.stream(SEED, number, self.name, str(side))

    def sides(self) -> list[Seats]:
        """Return the games of each side."""
        return [Seats(*(column[of_side(self.places.linked, name)] for column in self.places)) for name in GROUPS[1:]]

    def together(self, drawn: list[Record]) -> Record:
        """Put the games of each side back in their places."""
        return together([of_side(self.places.linked, name) for name in GROUPS[1:]], drawn)

    def replay(self, number: int, logs: Sequence[Log]) -> Record:
        """Turn what ``device.play_many`` played for one repetition into a record. ``logs`` are by side."""
        drawn = []
        for side, (places, log) in enumerate(zip(self.sides(), logs, strict=True)):
            stream = self.stream(number, side)
            keys_of([stream])  # These numbers were the key of the games.
            drawn.append(unpack(places, log, stream))
        return self.together(drawn)


def together(sides: list[Array], drawn: list[Record]) -> Record:
    """Put the games of each side back in their places. Records of fewer episodes get more that never happened."""
    columns = []
    for values in zip(*drawn, strict=True):
        most = max(value.shape[-1] for value in values)
        wide = [np.pad(value, [(0, 0)] * (value.ndim - 1) + [(0, most - value.shape[-1])], constant_values=np.inf) for value in values]
        whole = np.zeros((sides[0].size, *wide[0].shape[1:]), wide[0].dtype)
        for mine, value in zip(sides, wide, strict=True):
            whole[mine] = value
        columns.append(whole)
    return Record(*columns)


_again: Again | None = None  # What a worker process works for.


def _remember(work: Again) -> None:
    global _again
    _again = work


def _look(number: int, logs: Sequence[Log]) -> Array:
    """Return what the fits of one repetition need."""
    assert _again is not None
    record = _again.replay(number, logs)
    return encode(filings(_again.places, record, sight(_again.places, record)))


def _ask(number: int, logs: Sequence[Log], fits: Sequence[Sequence[Mixed | None]]) -> Found:
    """Ask every question of one repetition."""
    assert _again is not None
    return ask(_again.places, _again.replay(number, logs), fits)


def repeat_batches(work: Again, repetitions: int, workers: int, batch: int) -> list[Found]:
    """Return what ``repeat(work, repetitions, workers)`` does, but play and fit a ``batch`` of repetitions at once on a GPU.

    The games are others than without a GPU, though as likely. They do not depend on ``batch`` or ``workers``. Only this process
    uses the GPU. The others do the rest of the work, while the next batch is played.
    """
    found: list[Found] = []
    waiting: deque[list[Future[Found]]] = deque()
    # New processes, and not copies of this one, because a GPU in use cannot be copied.
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), _remember, (work,)) as pool:
        for asked in _batches(work, repetitions, batch, pool):
            waiting.append(asked)
            if len(waiting) > AHEAD:
                found.extend(one.result() for one in waiting.popleft())
        found.extend(one.result() for asked in waiting for one in asked)
    return found


def _batches(work: Again, repetitions: int, batch: int, pool: ProcessPoolExecutor) -> Iterator[list[Future[Found]]]:
    from device import mixed_many, play_many

    groups = [of_side(work.places.linked, name) for name in GROUPS]
    for begin in range(0, repetitions, batch):
        numbers = range(begin, min(begin + batch, repetitions))
        played = [
            play_many(places, player, keys_of([work.stream(number, side) for number in numbers]))
            for side, (places, player) in enumerate(zip(work.sides(), work.players, strict=True))
        ]
        logs = list(zip(*played, strict=True))
        codes = np.stack(list(pool.map(_look, numbers, logs)))
        fits = zip(*(mixed_many(codes[:, mine]) for mine in groups), strict=True)
        yield [pool.submit(_ask, *one) for one in zip(numbers, logs, fits, strict=True)]

"""Is a second or third neighbor who shows a clue worth as much as the first?

Each showing adds to the chance per minute that a person takes a clue up. What it adds rises within seconds and fades over
minutes. It is multiplied by how eager the person is, how appealing the clue is, and how busy that part of the game was:

    rate = person * clue * minute * (first showing + second * worth of a second + third * worth of a third)

If every showing is an independent chance, a second one is worth 1.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from games import LENGTH, Cases, Game
from scipy.optimize import root_scalar
from scipy.special import digamma

from socialsim.arrays import Array

SINCE = np.array([0, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, LENGTH])  # Seconds since a showing.
CLOCK = np.arange(0, LENGTH + 1, 60)  # Seconds of play.
SHOWINGS = 3
STEPS, TOLERANCE = 400, 1e-5
LARGEST_SHAPE = 1e4  # People or clues are then as good as alike.


class Showings(NamedTuple):
    """One row for each showing of a clue to a person who had not taken it up, in the order of cases.

    ``time``: minutes at risk, [rows, SINCE, CLOCK]. ``case``: whose. ``turn``: 0 for the first neighbor, and so on, or more
    kinds with gaps. ``later``: 1 if it came after the start, when 12 clues are shown at once. ``took``: whether the person
    took it up, and then ``since`` and ``clock`` are the intervals in which that was.
    """

    time: Array
    case: Array
    turn: Array
    later: Array
    took: Array
    since: Array
    clock: Array


@dataclass(frozen=True)
class Fit:
    """What was estimated. ``worth``, [3] or more with gaps, is that of each showing against the first. ``fades``, [2, SINCE], per minute.

    ``eager`` and ``appeal`` are the shapes of the gamma distributions of people and clues. A small shape is a large spread.
    """

    worth: Array
    fades: Array
    clock: Array
    eager: float
    appeal: float
    person: Array
    clue: Array
    steps: int


def showings(cases: Cases, gaps: tuple[float, ...] = ()) -> Showings:
    """List every showing and the time that the person then had to take the clue up. See ``fit`` for ``gaps``."""
    ends = np.minimum(cases.took, LENGTH)
    case, turn = np.nonzero(cases.seen < ends[:, None])
    at, end = cases.seen[case, turn], ends[case]
    if gaps:
        part = np.searchsorted(gaps, at - cases.seen[case, 0], side="right")
        turn = np.where(turn == 1, 1 + part, np.where(turn == 2, 2 + len(gaps), 0))
    begins = np.maximum((at[:, None] + SINCE[:-1])[:, :, None], CLOCK[:-1])
    stops = np.minimum(np.minimum((at[:, None] + SINCE[1:])[:, :, None], CLOCK[1:]), end[:, None, None])
    took = cases.took[case] <= LENGTH
    return Showings(
        np.clip(stops - begins, 0, None) / 60,
        case,
        turn,
        (at > 0).astype(int),
        took,
        np.clip(np.searchsorted(SINCE, end - at, side="left") - 1, 0, SINCE.size - 2),
        np.clip(np.searchsorted(CLOCK, end, side="left") - 1, 0, CLOCK.size - 2),
    )


def _shape(mean: Array, log_mean: Array) -> float:
    """Return the shape of a gamma distribution with mean 1 from the average of each effect and of its logarithm."""
    gap = float(np.mean(mean - log_mean)) - 1

    def slope(shape: float) -> float:
        return float(np.log(shape) - digamma(shape)) - gap

    return LARGEST_SHAPE if slope(LARGEST_SHAPE) > 0 else float(root_scalar(slope, bracket=(1e-3, LARGEST_SHAPE)).root)


def fit(cases: Cases, start: Fit | None = None, gaps: tuple[float, ...] = ()) -> Fit:
    """Estimate everything together, by going round until nothing changes.

    Each taking up is shared among the showings that could have caused it. People and clues get gamma distributions, so one
    who was asked about few clues counts less. Treating the two as independent is an approximation: the README tests it.
    ``gaps`` are seconds that split second showings by how soon after the first they came, each part with its own worth.
    """
    rows = showings(cases, gaps)
    kinds = SHOWINGS + len(gaps)
    people, clues = int(cases.person.max()) + 1, int(cases.clue.max()) + 1
    person_of, clue_of = cases.person[rows.case], cases.clue[rows.case]
    happened = np.flatnonzero(rows.took)
    event = rows.case[happened]
    taken = cases.took <= LENGTH
    by_person, by_clue = np.bincount(cases.person[taken], minlength=people), np.bincount(cases.clue[taken], minlength=clues)
    worth, fades, clock = np.ones(kinds), np.full((2, SINCE.size - 1), 0.2), np.ones(CLOCK.size - 1)
    person, clue, eager, appeal = np.ones(people), np.ones(clues), 2.0, 2.0
    if start is not None:
        worth, fades, clock, eager, appeal = start.worth, start.fades, start.clock, start.eager, start.appeal
    steps = 0
    for steps in range(1, STEPS + 1):
        before = worth
        # Who caused it.
        part = (worth[rows.turn] * fades[rows.later, rows.since])[happened]
        part = part / np.bincount(event, part, minlength=cases.took.size)[event]
        # How long each showing, interval and minute could act.
        by_since = rows.time @ clock
        effect = (person[person_of] * clue[clue_of])[:, None]
        for later in (0, 1):
            mine = rows.later == later
            acts = (worth[rows.turn, None] * effect * by_since)[mine].sum(0)
            happens = np.bincount(rows.since[happened], part * mine[happened], minlength=SINCE.size - 1)
            fades[later] = happens / np.maximum(acts, 1e-12)
        rate = np.einsum("rs,rs->r", by_since, fades[rows.later]) * effect[:, 0]
        worth = np.bincount(rows.turn[happened], part, minlength=kinds) / np.bincount(rows.turn, rate, minlength=kinds)
        fades, worth = fades * worth[0], worth / worth[0]
        base = effect[:, 0] * worth[rows.turn]
        acts = np.einsum("rsc,rs,r->c", rows.time, fades[rows.later], base, optimize=True)
        clock = np.bincount(rows.clock[happened], part, minlength=CLOCK.size - 1) / acts
        fades, clock = fades * clock.mean(), clock / clock.mean()
        base = np.einsum("rsc,rs,c->r", rows.time, fades[rows.later], clock, optimize=True) * worth[rows.turn]
        # People, then clues. Their averages are kept at 1, and the speed goes into ``fades``.
        for which, counts in (("person", by_person), ("clue", by_clue)):
            own, other = (person_of, clue[clue_of]) if which == "person" else (clue_of, person[person_of])
            time = np.bincount(own, base * other, minlength=counts.size)
            shape = eager if which == "person" else appeal
            mean, log_mean = (shape + counts) / (shape + time), digamma(shape + counts) - np.log(shape + time)
            level = mean.mean()
            mean, log_mean, fades, base = mean / level, log_mean - np.log(level), fades * level, base * level
            if which == "person":
                person, eager = mean, _shape(mean, log_mean)
            else:
                clue, appeal = mean, _shape(mean, log_mean)
        if np.abs(worth - before).max() < TOLERANCE and steps > 20:
            break
    return Fit(worth, fades, clock, eager, appeal, person, clue, steps)


def choose(cases: Cases, mine: Array) -> Cases:
    """Return some of the cases, with people and clues numbered anew."""
    picked = Cases(*(column[mine] for column in cases))
    return picked._replace(person=np.unique(picked.person, return_inverse=True)[1], clue=np.unique(picked.clue, return_inverse=True)[1])


class World(NamedTuple):
    """Who sees whom in all games, and the clues that each person began with, [games, 20, clues]."""

    neighbors: Array
    begins: Array
    linked: Array
    clustered: Array


def world(games: list[Game]) -> World:
    """Collect what simulated games need."""
    people = [list(game.neighbors) for game in games]
    clues = [sorted(set().union(*game.start.values())) for game in games]
    most = max(map(len, clues))
    begins = np.zeros((len(games), 20, most), bool)
    neighbors = np.zeros((len(games), 20, 3), int)
    for place, game in enumerate(games):
        for number, person in enumerate(people[place]):
            neighbors[place, number] = [people[place].index(other) for other in game.neighbors[person]]
            begins[place, number, [clues[place].index(clue) for clue in game.start[person]]] = True
    return World(neighbors, begins, np.array([game.side == "linked clues" for game in games]), np.array([game.clustered for game in games]))


def simulate(places: World, truth: Fit, generator: np.random.Generator, private: float = 0.0) -> Cases:
    """Play all games again, second by second, with people who act as ``truth`` says.

    People and clues get new effects from its distributions. ``private`` is the variance of how much each person likes each
    clue for reasons of their own, which the fit does not know about.
    """
    games, people, clues = places.begins.shape
    effect = generator.gamma(truth.eager, 1 / truth.eager, (games, people, 1)) * generator.gamma(truth.appeal, 1 / truth.appeal, (games, 1, clues))
    if private:
        effect = effect * generator.gamma(1 / private, private, (games, people, clues))
    exists = places.begins.any(1)[:, None, :]
    took = np.where(places.begins, 0.0, np.inf)
    seen = np.full((games, people, clues, SHOWINGS), np.inf)
    others = took[np.arange(games)[:, None, None], places.neighbors]  # [games, 20, 3, clues]
    seen[...] = np.sort(np.moveaxis(others, 2, 3), axis=3)
    interval = np.clip(np.searchsorted(SINCE, np.arange(LENGTH) + 0.5) - 1, 0, SINCE.size - 2)
    for second in range(int(LENGTH)):
        rate = np.zeros(took.shape)
        for turn in range(SHOWINGS):
            place = np.nonzero(seen[..., turn] <= second)
            at = seen[..., turn][place]
            since = interval[(second - at).astype(int)]
            rate[place] += truth.worth[turn] * truth.fades[(at > 0).astype(int), since]
        rate *= effect * truth.clock[second // 60] / 60
        new = np.nonzero((generator.random(took.shape) < -np.expm1(-rate)) & np.isinf(took) & exists)
        took[new] = second + generator.random(new[0].size)
        if new[0].size:
            touched = np.unique(new[0])
            others = took[touched[:, None, None], places.neighbors[touched]]
            seen[touched] = np.sort(np.moveaxis(others, 2, 3), axis=3)
    seen = np.where(seen < took[..., None], seen, np.inf)
    game, person, clue = np.nonzero(np.isfinite(seen[..., 0]) & ~places.begins)
    picked = (game, person, clue)
    return Cases(
        seen[picked],
        took[picked],
        np.unique(game * people + person, return_inverse=True)[1],
        np.unique(game * clues + clue, return_inverse=True)[1],
        game,
        places.linked[game],
        places.clustered[game],
    )


def with_worth(fitted: Fit, second: float, third: float) -> Fit:
    """Return the same people, clues and speed with another worth of repeated showings."""
    return replace(fitted, worth=np.array([1.0, second, third]))


def match(places: World, real: Fit, private: float, generators: Callable[[int], np.random.Generator], rounds: int = 6) -> Fit:
    """Find a world in which every showing works alike and people have private opinions, and that looks like the real one.

    Each round plays the games, fits them, and moves what the fit gets wrong towards the real estimates.
    """
    truth = with_worth(real, 1, 1)
    for number in range(rounds):
        found = fit(simulate(places, truth, generators(number), private))
        truth = replace(
            truth,
            fades=truth.fades * np.clip(real.fades / np.maximum(found.fades, 1e-3), 1 / 3, 3),
            clock=truth.clock * real.clock / found.clock,
            eager=truth.eager * real.eager / found.eager,
            appeal=min(truth.appeal * real.appeal / found.appeal, 1e3),
        )
    return truth

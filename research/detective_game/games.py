"""Read the Detective Game: who showed which clue to whom and when, and what everyone did with it.

The records are not in this repository, because they state no license. See the README.
"""

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from socialsim.arrays import Array

LENGTH = 480.0  # Seconds of play.
SIZE = 20  # People in a game.
LEADS = "promising_leads"
SIDES = {"t": "linked clues", "c": "separate clues"}


class Drop(NamedTuple):
    """Someone moves a clue, at a second of play. ``kept`` says whether it is now among those that they show, or a dead end."""

    second: float
    person: str
    clue: str
    kept: bool


class Game(NamedTuple):
    """One group of 20. ``neighbors`` names the three whose clues each person sees. ``start`` holds the clues each one began with."""

    name: str
    side: str
    clustered: bool
    neighbors: dict[str, list[str]]
    start: dict[str, set[str]]
    drops: list[Drop]


class Seats(NamedTuple):
    """Who sees whom, and the clues that each person began with. ``size`` is 20 people, and games are padded to equal clues.

    ``neighbors``, [games, size, 3], and ``far``, [games, size, 6], name people by seat. Those who are ``far`` are two steps
    away: what they show cannot be seen. Places that are not used hold the number ``size``.
    """

    neighbors: Array
    far: Array
    begins: Array
    linked: Array
    clustered: Array

    @property
    def exists(self) -> Array:
        """Say which clues each game has, [games, 1, clues]."""
        found: Array = self.begins.any(1)[:, None]
        return found


class Record(NamedTuple):
    """What everyone did with every clue, [games, size, clues]. Seconds are infinite for what never happened.

    ``on`` and ``off``, with another axis for episodes, say when a person began and stopped showing a clue. For clues that the
    person did not begin with, ``decided`` is the second at which they first filed it, ``kept`` says whether as a lead, and
    ``back`` is when they first took back one that they had rejected.
    """

    on: Array
    off: Array
    decided: Array
    kept: Array
    back: Array


class Cases(NamedTuple):
    """One row for each person and clue that a neighbor showed them, and that they did not begin with.

    ``seen``: seconds at which each neighbor first showed it, in order, [cases, 3], or infinity. ``gone``: when that neighbor
    first withdrew it. ``took``: the second at which the person first took it up. ``person``, ``clue`` and ``game`` are numbers.
    A clue has a number of its own in each game.
    """

    seen: Array
    gone: Array
    took: Array
    person: Array
    clue: Array
    game: Array


def _second(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def read_games(folder: Path) -> Iterator[Game]:
    """Read every game. Each file holds two sets of 40 people, and each set is two games."""
    for path in sorted(folder.glob("block_*.json")):
        for name, both in json.loads(path.read_text()).items():
            yield from _split(f"{path.stem}|{name}", both)


def _split(name: str, both: dict[str, Any]) -> Iterator[Game]:
    begins = next(_second(stage["startTimeAt"]) for stage in both["stages"] if stage["name"] == "response")
    drops = sorted(
        Drop(_second(event["createdAt"]) - begins, event["playerId"], event["data"]["clue"], event["data"]["dest"] == LEADS)
        for event in both["log"]
        if event["name"] == "drop"
    )
    for side in SIDES:
        people = {person: facts for person, facts in both["players"].items() if facts["data.position"][0] == side}
        yield Game(
            f"{name}|{side}",
            SIDES[side],
            "caveman" in name,
            {person: facts["data.alterIDs"] for person, facts in people.items()},
            {person: set(facts["data.initialState"][LEADS]["clueIDs"]) for person, facts in people.items()},
            [drop for drop in drops if drop.person in people],
        )


def seats(games: list[Game]) -> Seats:
    """Collect who sees whom, and who began with what."""
    clues = [_clues(game) for game in games]
    neighbors, far = np.full((len(games), SIZE, 3), SIZE), np.full((len(games), SIZE, 6), SIZE)
    begins = np.zeros((len(games), SIZE, max(map(len, clues))), bool)
    for place, game in enumerate(games):
        number = {person: seat for seat, person in enumerate(game.neighbors)}
        for person, seat in number.items():
            near = game.neighbors[person]
            others = {two for one in near for two in game.neighbors[one]} - {person, *near}
            neighbors[place, seat] = [number[other] for other in near]
            far[place, seat, : len(others)] = sorted(number[other] for other in others)
            begins[place, seat, [clues[place][clue] for clue in game.start[person]]] = True
    return Seats(neighbors, far, begins, np.array([game.side == SIDES["t"] for game in games]), np.array([game.clustered for game in games]))


def _clues(game: Game) -> dict[str, int]:
    return {clue: number for number, clue in enumerate(sorted(set().union(*game.start.values())))}


def replay(games: list[Game], places: Seats) -> Record:
    """Go through the log of every game."""
    shape = places.begins.shape
    episodes: dict[tuple[int, int, int], list[list[float]]] = {}
    decided, kept, back = np.full(shape, np.inf), np.zeros(shape, bool), np.full(shape, np.inf)
    for spot in zip(*np.nonzero(places.begins), strict=True):
        episodes[spot] = [[0.0, np.inf]]
    for place, game in enumerate(games):
        number, clues = {person: seat for seat, person in enumerate(game.neighbors)}, _clues(game)
        for drop in game.drops:
            if drop.second > LENGTH:
                break
            spot, second = (place, number[drop.person], clues[drop.clue]), max(drop.second, 0.0)
            mine = episodes.setdefault(spot, [])
            shown = bool(mine) and np.isinf(mine[-1][1])
            if drop.kept and not shown:
                mine.append([second, np.inf])
            elif not drop.kept and shown:
                mine[-1][1] = second
            if places.begins[spot]:
                continue
            if np.isinf(decided[spot]):
                decided[spot], kept[spot] = second, drop.kept
            elif drop.kept and not kept[spot]:
                back[spot] = min(back[spot], second)
    on = np.full((*shape, max(map(len, episodes.values()))), np.inf)
    off = on.copy()
    for spot, mine in episodes.items():
        for turn, (begin, end) in enumerate(mine):
            on[*spot, turn], off[*spot, turn] = begin, end
    return Record(on, off, decided, kept, back)


def shown_by(others: Array, values: Array) -> Array:
    """Return what others did with each clue, [games, size, clues, others, ...], from values by person, and infinity for nobody."""
    padded = np.concatenate([values, np.full_like(values[:, :1], np.inf)], axis=1)
    found: Array = np.moveaxis(padded[np.arange(len(values))[:, None, None], others], 2, 3)
    return found


def cases(places: Seats, record: Record, filing: bool = False) -> Cases:
    """List everything that a neighbor showed to someone before they took it up. With ``filing``, a dead end counts as well."""
    took = np.where(places.begins, 0.0, record.decided if filing else record.on[..., 0])
    seen, gone = (shown_by(places.neighbors, times[..., 0]) for times in (record.on, record.off))
    seen = np.where(seen < took[..., None], seen, np.inf)
    order = np.argsort(seen, axis=3, kind="stable")
    seen, gone = np.take_along_axis(seen, order, 3), np.take_along_axis(gone, order, 3)
    picked = np.nonzero(np.isfinite(seen[..., 0]) & ~places.begins)
    game, person, clue = picked
    _, size, clues = took.shape
    people, things = (np.unique(number, return_inverse=True)[1] for number in (game * size + person, game * clues + clue))
    return Cases(seen[picked], np.where(np.isfinite(seen[picked]), gone[picked], np.inf), took[picked], people, things, game)

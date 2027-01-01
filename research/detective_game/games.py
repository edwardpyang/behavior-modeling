"""Read the Detective Game: who showed which clue to whom, when, and who took it up.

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
LEADS = "promising_leads"
SIDES = {"t": "linked clues", "c": "separate clues"}


class Drop(NamedTuple):
    """Someone moves a clue, at a second of play. ``kept`` says whether it is now among the clues that they show."""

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


class Cases(NamedTuple):
    """One row for each person and clue that a neighbor showed them, and that they did not begin with.

    ``seen``: seconds at which another neighbor began to show it, [cases, 3], or infinity. ``showing`` counts neighbors only
    once, at the first time. ``took``: the second at which the person first took it up, or infinity. ``person``, ``clue`` and
    ``game`` are numbers. A clue has a number of its own in each game.
    """

    seen: Array
    took: Array
    person: Array
    clue: Array
    game: Array
    linked: Array
    clustered: Array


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


def replay(game: Game) -> dict[tuple[str, str], tuple[list[float], float]]:
    """Return, for each person and clue shown to them, when each neighbor first showed it, and when they took it up.

    Seconds before the start count as 0. What happens after a person took it up is left out.
    """
    first: dict[tuple[str, str], float] = {(person, clue): 0.0 for person, clues in game.start.items() for clue in clues}
    for drop in game.drops:
        if drop.kept:
            first.setdefault((drop.person, drop.clue), max(drop.second, 0.0))
    found = {}
    clues = {clue for _, clue in first}
    for person, neighbors in game.neighbors.items():
        for clue in clues - game.start[person]:
            took = first.get((person, clue), np.inf)
            shown = sorted(first[other, clue] for other in neighbors if (other, clue) in first)
            shown = [second for second in shown if second < took]
            if shown:
                found[person, clue] = shown, took
    return found


class Decisions(NamedTuple):
    """One row for each person and clue that a neighbor showed them, and that they did not begin with.

    ``seen`` is as in ``Cases``, and goes on after the decision. ``decided``: the second at which they first filed the clue, or
    infinity. ``kept``: whether they then kept it, and not put it among the dead ends. ``back``: the second at which they
    changed their mind about a clue that they had rejected, or infinity.
    """

    seen: Array
    decided: Array
    kept: Array
    back: Array
    person: Array
    clue: Array
    game: Array
    linked: Array


def decisions(games: list[Game]) -> Decisions:
    """List what everyone first did with each clue that they were shown."""
    rows, people, clues = [], {}, {}
    for number, game in enumerate(games):
        shows = {(person, clue): 0.0 for person, held in game.start.items() for clue in held}
        filed: dict[tuple[str, str], list[Drop]] = {}
        for drop in game.drops:
            filed.setdefault((drop.person, drop.clue), []).append(drop)
            if drop.kept:
                shows.setdefault((drop.person, drop.clue), max(drop.second, 0.0))
        for person, neighbors in sorted(game.neighbors.items()):
            for clue in sorted({clue for _, clue in shows} - game.start[person]):
                seen = sorted(shows[other, clue] for other in neighbors if (other, clue) in shows)
                own = [drop for drop in filed.get((person, clue), []) if drop.second <= LENGTH]
                if not seen or (own and own[0].second <= seen[0]):
                    continue
                decided, kept = (own[0].second, own[0].kept) if own else (np.inf, False)
                back = next((drop.second for drop in own if drop.kept), np.inf) if own and not kept else np.inf
                who = people.setdefault((number, person), len(people))
                what = clues.setdefault((number, clue), len(clues))
                rows.append((seen + [np.inf] * (3 - len(seen)), decided, kept, back, who, what, number, game.side == SIDES["t"]))
    return Decisions(*(np.array(column) for column in zip(*rows, strict=True)))


def cases(games: list[Game]) -> Cases:
    """Put the cases of all games together."""
    rows, people, clues = [], {}, {}
    for number, game in enumerate(games):
        for (person, clue), (shown, took) in sorted(replay(game).items()):
            who = people.setdefault((number, person), len(people))
            what = clues.setdefault((number, clue), len(clues))
            rows.append((shown + [np.inf] * (3 - len(shown)), took, who, what, number, game.side == SIDES["t"], game.clustered))
    seen, took, person, clue, place, linked, clustered = (np.array(column) for column in zip(*rows, strict=True))
    return Cases(seen, took, person, clue, place, linked, clustered)

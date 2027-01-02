"""Does it help if several neighbors show someone the same thing? A look at a published experiment, the Detective Game."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from games import SIDES, Record, Seats, cases, read_games, replay, seats
from persuade import LIKED, QUESTIONS, Answers, answer
from players import Drift, Player, habits, like, play, portray, tune
from repeats import Fit, fit, match, simulate, with_worth

from socialsim import rng
from socialsim.arrays import Array
from socialsim.repeat import repeat

GAPS = (10.0, 30.0, 90.0)  # Seconds between a first and a second showing.
PRIVATE = (0.0, 0.5, 1.0, 1.5, 2.0)  # Variance of private opinions, which is made up.
SEED = 1
STEADY = "tastes stay the same"
# Worlds in which nobody persuades anybody. How much tastes drift is made up: 1 in log odds, or 2.
WORLDS = {
    STEADY: Drift(0.0, True),
    "neighbors drift together, by 1": Drift(1.0, False),
    "neighbors drift together, by 2": Drift(2.0, False),
    "the whole game drifts, by 1": Drift(1.0, True),
    "the whole game drifts, by 2": Drift(2.0, True),
}
GROUPS = ("all", *SIDES.values())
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


def ask(places: Seats, record: Record) -> tuple[list[list[float]], list[float]]:
    """Ask every question of all games and of each kind of clues, and count the facts of all games."""
    found = [answer(*part(places, record, of_side(places.linked, name))) for name in GROUPS]
    return [one.values.tolist() for one in found], facts(places, record, found[0])


@dataclass(frozen=True)
class Tune:
    """Work for one world and one kind of clues: players who look like the real ones without persuading anybody."""

    places: Seats
    record: Record

    def __call__(self, number: int) -> Player:
        which, side = divmod(number, len(SIDES))
        places, record = part(self.places, self.record, of_side(self.places.linked, GROUPS[1 + side]))
        real = portray(places, record)
        start = like(real)._replace(drift=list(WORLDS.values())[which])
        return tune(places, real, start, lambda turn: rng.stream(SEED, turn, "tune", str(number)))


@dataclass(frozen=True)
class Again:
    """Work for one repetition: play all games once more, and ask the same questions."""

    places: Seats
    players: tuple[Player, ...]
    name: str

    def __call__(self, number: int) -> tuple[list[list[float]], list[float]]:
        sides = [of_side(self.places.linked, name) for name in GROUPS[1:]]
        drawn = []
        for side, (mine, player) in enumerate(zip(sides, self.players, strict=True)):
            places = Seats(*(column[mine] for column in self.places))
            drawn.append(play(places, player, rng.stream(SEED, number, self.name, str(side))))
        record = together(sides, drawn)
        return ask(self.places, record)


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


@dataclass(frozen=True)
class Worth:
    """Work for one repetition: simulate one world, and estimate what repeated showings are worth, in all and by gap."""

    places: Seats
    truths: tuple[Fit, ...]
    private: tuple[float, ...]
    copies: int

    def __call__(self, number: int) -> list[list[float]]:
        which, copy = divmod(number, self.copies)
        drawn = simulate(self.places, self.truths[which], rng.stream(SEED, copy, "worth", str(which)), self.private[which])
        return [fit(drawn).worth.tolist(), fit(drawn, GAPS).worth.tolist()]


@dataclass(frozen=True)
class Match:
    """Work for one world: every showing works alike, and people have this much private opinion."""

    places: Seats
    real: Fit

    def __call__(self, number: int) -> Fit:
        return match(self.places, self.real, PRIVATE[number], lambda turn: rng.stream(SEED, turn, "match", str(number)))


def worth(places: Seats, record: Record, copies: int, workers: int) -> dict[str, Any]:
    """Estimate what repeated showings are worth in the real games, and in simulated ones with known answers."""
    taking = cases(places, record)
    real = fit(taking)
    truths = (*repeat(Match(places, real), len(PRIVATE), workers), with_worth(real, real.worth[1], real.worth[2]))
    private = (*PRIVATE, 0.0)
    runs = repeat(Worth(places, truths, private, copies), len(truths) * copies, workers)
    worlds = []
    for which, much in enumerate(private):
        pooled, split = (np.array([run[place] for run in runs[which * copies : (which + 1) * copies]]) for place in (0, 1))
        found = {"pooled": pooled.mean(0), "spread": pooled.std(0, ddof=1), "gaps": split.mean(0), "gaps spread": split.std(0, ddof=1)}
        worlds.append({"private": much, "truth": truths[which].worth.tolist()} | {name: values.tolist() for name, values in found.items()})
    until = {"pooled": fit(taking, withdrawn=True).worth.tolist(), "gaps": fit(taking, GAPS, withdrawn=True).worth.tolist()}
    return {"real": {"pooled": real.worth.tolist(), "gaps": fit(taking, GAPS).worth.tolist()}, "until withdrawn": until, "worlds": worlds}


def persuasion(places: Seats, record: Record, repetitions: dict[str, int], workers: int) -> dict[str, Any]:
    """Ask the real games, and games of each world without persuasion."""
    players = repeat(Tune(places, record), len(WORLDS) * len(SIDES), workers)
    worlds = {}
    for which, name in enumerate(WORLDS):
        mine = tuple(players[which * len(SIDES) : (which + 1) * len(SIDES)])
        runs = repeat(Again(places, mine, name), repetitions[name], workers)
        worlds[name] = {"answers": [run[0] for run in runs], "facts": [run[1] for run in runs]}
        print(f"played: {name}", flush=True)
    real, counted = ask(places, record)
    return {"real": real, "facts": counted, "worlds": worlds}


def compare(real: float, null: Array) -> dict[str, float]:
    """Set an answer beside those of simulated games without any persuasion.

    ``p`` is one-sided, and never 0. Simulated games without an answer count as if theirs were as high. If the real games give
    no answer, neither does this: all is NaN but ``failed``, the share of simulated games without one.
    """
    fine = null[np.isfinite(null)]
    failed = 1 - fine.size / null.size
    if not np.isfinite(real) or not fine.size:
        return {"real": real, "null": np.nan, "low": np.nan, "high": np.nan, "p": np.nan, "failed": failed}
    low, high = np.quantile(fine, (0.025, 0.975))
    share = (1 + (fine >= real).sum() + null.size - fine.size) / (1 + null.size)
    return {"real": real, "null": float(fine.mean()), "low": float(low), "high": float(high), "p": float(share), "failed": failed}


def show(found: dict[str, Any]) -> None:
    """Print totals only."""
    if "worth" in found:
        one = found["worth"]
        print("\nWorth of a second and a third showing, and of a second by seconds since the first:")
        for name in ("real", "until withdrawn"):
            print(f"  {name}:", np.round(one[name]["pooled"][1:], 2), np.round(one[name]["gaps"][1:-1], 2))
        for world in one["worlds"]:
            print(
                f"  truth {np.round(world['truth'][1:], 2)}, private opinions {world['private']}:",
                np.round(world["pooled"][1:], 2),
                np.round(world["gaps"][1:-1], 2),
                "spread",
                np.round(world["spread"][1:], 3),
                np.round(world["gaps spread"][1:-1], 3),
            )
    asked = found["persuasion"]
    print("\nDo simulated games look like the real ones? Real, and the average of each world:")
    for place, name in enumerate(FACTS):
        usual = [np.mean([run[place] for run in world["facts"]]) for world in asked["worlds"].values()]
        print(f"  {name:58s}{asked['facts'][place]:10.3f} |" + "".join(f"{value:10.3f}" for value in usual))
    for group, name in enumerate(GROUPS):
        print(f"\nPersuasion, {name}:")
        for place, question in enumerate(QUESTIONS):
            print(f"  {question}")
            for world, runs in asked["worlds"].items():
                row = compare(asked["real"][group][place], np.array([run[group][place] for run in runs["answers"]]))
                usual = f"{row['null']:6.3f} ({row['low']:6.3f} to {row['high']:6.3f})"
                print(
                    f"    {world:34s}{row['real']:6.3f}  without any {usual}  p {row['p']:.4f} of {len(runs['answers'])}, failed {row['failed']:.1%}"
                )
    print("\nHow often would games without persuasion pass for it, at 5% by the first world? For all clues:")
    steady = np.array([run[0] for run in asked["worlds"][STEADY]["answers"]])
    for world, runs in asked["worlds"].items():
        drawn = np.array([run[0] for run in runs["answers"]])
        print(f"  {world:34s}" + " ".join(f"{share:5.0%}" for share in (drawn > np.nanquantile(steady, 0.95, axis=0)).mean(0)))


def main(argv: list[str] | None = None) -> None:
    """Run the study on a copy of the published records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="experiment/results-anonymized/experiment of the published repository")
    parser.add_argument("--repetitions", type=int, default=2000, help="Simulated sets of games in which tastes stay the same.")
    parser.add_argument("--drifting", type=int, default=300, help="Simulated sets of games for each world with a drift.")
    parser.add_argument("--copies", type=int, default=12, help="Simulated sets of games for each kind of private opinion, or 0 to skip.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save", type=Path, help="Where to write the results as JSON.")
    args = parser.parse_args(argv)
    games = list(read_games(args.folder))
    places = seats(games)
    record = replay(games, places)
    print(f"{len(games)} games, {places.neighbors.shape[0] * places.neighbors.shape[1]:,} people")
    found = {"worth": worth(places, record, args.copies, args.workers)} if args.copies else {}
    often = {name: args.repetitions if name == STEADY else args.drifting for name in WORLDS}
    found["persuasion"] = persuasion(places, record, often, args.workers)
    show(found)
    if args.save:
        args.save.write_text(json.dumps(found))


if __name__ == "__main__":
    main()

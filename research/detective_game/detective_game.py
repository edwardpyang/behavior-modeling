"""Does it help if several neighbors show someone the same thing? A look at a published experiment, the Detective Game."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from games import SIDES, Decisions, cases, decisions, read_games
from persuade import Player, estimate, part, play, tune
from repeats import Fit, World, fit, match, simulate, with_worth, world

from socialsim import rng
from socialsim.repeat import repeat

GAPS = (10.0, 30.0, 90.0)  # Seconds between a first and a second showing.
PRIVATE = (0.0, 0.5, 1.0, 1.5, 2.0)  # Variance of private opinions, which is made up.
SEED = 1


def answers(made: Decisions) -> tuple[Player, list[float]]:
    """Return how people act, and the answers about persuasion: two log odds of keeping a clue, and a ratio of changed minds."""
    player, changes = estimate(made)
    return player, [*player.keeps.effect.tolist(), changes.ratio]


@dataclass(frozen=True)
class Again:
    """Work for one repetition: play the games once more and ask the same questions."""

    places: World
    truth: Player
    name: str

    def __call__(self, number: int) -> list[float]:
        return answers(play(self.places, self.truth, rng.stream(SEED, number, "nothing", self.name)))[1]


def persuasion(name: str, places: World, made: Decisions, repetitions: int, workers: int) -> dict[str, Any]:
    """Answer for some of the games, and for the same games without any persuasion, with people and clues as in them."""
    mine = np.ones(places.linked.size, bool) if name == "all" else places.linked == (name == SIDES["t"])
    games = World(*(column[mine] for column in places))
    player, real = answers(part(made, mine[made.game]))
    tuned = tune(games, player, lambda turn: rng.stream(SEED, turn, "tune", name))
    nothing = tuned._replace(keeps=tuned.keeps._replace(effect=np.zeros(2)), ratio=1.0)
    spreads = {"variances": [player.keeps.variances, tuned.keeps.variances], "alike": [player.alike, tuned.alike]}
    return {"real": real, "null": repeat(Again(games, nothing, name), repetitions, workers)} | spreads


@dataclass(frozen=True)
class Worth:
    """Work for one repetition: simulate one world, and estimate what repeated showings are worth, in all and by gap."""

    places: World
    truths: tuple[Fit, ...]
    private: tuple[float, ...]
    copies: int

    def __call__(self, number: int) -> list[list[float]]:
        which, copy = divmod(number, self.copies)
        drawn = simulate(self.places, self.truths[which], rng.stream(SEED, copy, "worth", str(which)), self.private[which])
        return [fit(drawn).worth.tolist(), fit(drawn, gaps=GAPS).worth.tolist()]


@dataclass(frozen=True)
class Match:
    """Work for one world: every showing works alike, and people have this much private opinion."""

    places: World
    real: Fit

    def __call__(self, number: int) -> Fit:
        return match(self.places, self.real, PRIVATE[number], lambda turn: rng.stream(SEED, turn, "match", str(number)))


def study(folder: Path, repetitions: int, copies: int, workers: int) -> dict[str, Any]:
    """Answer the questions for the real games and for simulated ones."""
    games = list(read_games(folder))
    places, taking, made = world(games), cases(games), decisions(games)
    real, by_gap = fit(taking), fit(taking, gaps=GAPS)
    truths = (*repeat(Match(places, real), len(PRIVATE), workers), with_worth(real, real.worth[1], real.worth[2]))
    private = (*PRIVATE, 0.0)
    runs = repeat(Worth(places, truths, private, copies), len(truths) * copies, workers)
    worlds = []
    for which, much in enumerate(private):
        mine = runs[which * copies : (which + 1) * copies]
        pooled, split = (np.array([run[place] for run in mine]) for place in (0, 1))
        worlds.append(
            {
                "private": much,
                "truth": truths[which].worth.tolist(),
                "pooled": pooled.mean(0).tolist(),
                "spread": pooled.std(0, ddof=1).tolist(),
                "gaps": split.mean(0).tolist(),
                "gaps spread": split.std(0, ddof=1).tolist(),
            }
        )
    changes = estimate(made)[1]
    return {
        "counts": {
            "games": len(games),
            "people": int(made.person.max()) + 1,
            "shown": taking.took.size,
            "took": int(np.isfinite(taking.took).sum()),
            "filed": int(np.isfinite(made.decided).sum()),
            "rejected": changes.rejected,
            "shown again": changes.shown_again,
            "changed": changes.changed,
        },
        "worth": {"pooled": real.worth.tolist(), "gaps": by_gap.worth.tolist(), "worlds": worlds},
        "persuasion": {name: persuasion(name, places, made, repetitions, workers) for name in ("all", *SIDES.values())},
    }


def compare(real: list[float], null: np.ndarray) -> list[dict[str, float]]:
    """Set each answer beside what simulated games without any persuasion give. ``p`` is one-sided, and never 0."""
    rows = []
    for place, value in enumerate(real):
        usual = null[:, place]
        rows.append(
            {
                "real": value,
                "null": float(usual.mean()),
                "low": float(np.quantile(usual, 0.025)),
                "high": float(np.quantile(usual, 0.975)),
                "p": float((1 + (usual >= value).sum()) / (1 + usual.size)),
            }
        )
    return rows


def show(found: dict[str, Any]) -> None:
    """Print totals only."""
    print(", ".join(f"{name} {count:,}" for name, count in found["counts"].items()))
    worth = found["worth"]
    print("\nWorth of a second and a third showing, and of a second by seconds since the first:")
    print("  real games", np.round(worth["pooled"][1:], 2), np.round(worth["gaps"][1:-1], 2))
    for one in worth["worlds"]:
        print(
            f"  truth {np.round(one['truth'][1:], 2)}, private opinions {one['private']}:",
            np.round(one["pooled"][1:], 2),
            np.round(one["gaps"][1:-1], 2),
            "spread",
            np.round(one["spread"][1:], 3),
            np.round(one["gaps spread"][1:-1], 3),
        )
    labels = ("keep, 2 or more", "keep, 3 against 2", "change their mind")
    for name, one in found["persuasion"].items():
        print(f"\nPersuasion, {name}, against {len(one['null'])} sets of games without any:")
        print("  spread of liking, estimated and true in those games:", np.round(one["variances"], 2).tolist())
        print("  correlation of speed and liking, the same:", np.round(one["alike"], 2).tolist())
        for label, row in zip(labels, compare(one["real"], np.array(one["null"])), strict=True):
            usual = f"{row['null']:6.3f} ({row['low']:.3f} to {row['high']:.3f})"
            print(f"  {label:20s}{row['real']:6.3f}  without any {usual}  p {row['p']:.3f}")


def main(argv: list[str] | None = None) -> None:
    """Run the study on a copy of the published records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="experiment/results-anonymized/experiment of the published repository")
    parser.add_argument("--repetitions", type=int, default=200)
    parser.add_argument("--copies", type=int, default=12, help="Simulated sets of games for each kind of private opinion.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save", type=Path, help="Where to write the results as JSON.")
    args = parser.parse_args(argv)
    found = study(args.folder, args.repetitions, args.copies, args.workers)
    show(found)
    if args.save:
        args.save.write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()

"""Ask what police records miss about road injuries, from hospital admissions matched to them.

An event is one person admitted to hospital after a road crash. The "actor" side is the kind of crash and the
target side is the kind of road user. Whether police recorded the crash depends on both.

Source: Department for Transport (2012), Linking Police and Hospital data on Road Accidents in England: 1999
to 2009 results. https://assets.publishing.service.gov.uk/media/673f6a5eb3f0df6d2ebaf0b9/hes-linkage.pdf
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from socialsim import Analysis, Cell, Experiment, OddsRatio, Pipeline, Reporting, Share, World, ratio_by_stage
from socialsim.arrays import Array
from socialsim.experiment import LEVEL


class Admissions(NamedTuple):
    """People admitted after traffic accidents, and how many were matched to a police record."""

    matched: int
    total: int


# All traffic accidents, by sex and road user (Table B3): female, then male.
ALL = {
    "cyclist": (Admissions(2_396, 15_296), Admissions(10_904, 56_691)),
    "motorcyclist": (Admissions(2_526, 6_420), Admissions(29_439, 67_014)),
    "car occupant": (Admissions(29_006, 59_799), Admissions(42_735, 82_983)),
}
# Those where nobody collided with anything (Table B2), such as a rider falling off.
NO_COLLISION = {
    "cyclist": Admissions(1_259, 43_853),
    "motorcyclist": Admissions(6_061, 23_858),
    "car occupant": Admissions(8_301, 17_447),
}
CRASHES = ("no collision", "collision or unknown")
USERS = tuple(ALL)
YEARS = 11

# The simulation covers one year in a made-up region with a tenth of England's admissions.
REGION = 1 / (10 * YEARS)
VERSUS_MOTORCYCLISTS = OddsRatio("no collision", "cyclist", versus=("motorcyclist",))
VERSUS_CAR_OCCUPANTS = OddsRatio("no collision", "cyclist", versus=("car occupant",))
CYCLISTS = Share("no collision", "cyclist")


def table(field: str) -> Array:
    """Return people by kind of crash and road user: the ``matched`` ones or the ``total``."""
    every = np.array([sum(getattr(part, field) for part in ALL[user]) for user in USERS], float)
    none = np.array([getattr(NO_COLLISION[user], field) for user in USERS], float)
    return np.stack([none, every - none])


def admissions(scale: float = 1.0) -> World:
    """Return a world with the hospital's counts, taken as the truth."""
    return World.create(CRASHES, 1, [1, 1], [1, 1, 1], affinity=scale * table("total"), target_groups=USERS)


def recording() -> dict[str, Pipeline]:
    """Return ways to describe what police record, from simplest to complete."""
    matched, total = table("matched"), table("total")
    by_user = matched.sum(0) / total.sum(0)
    by_crash = matched.sum(1) / total.sum(1)
    return {
        "by road user only": Pipeline((Reporting(by_user),)),
        "by crash only": Pipeline((Reporting(by_crash[:, None]),)),
        "by both together": Pipeline((Reporting(matched / total),)),
    }


def share_without_collision(counts: Array) -> Array:
    """Return the share of each road user's crashes that had no collision."""
    share: Array = counts[0] / counts.sum(0)
    return share


def weighted_by_user(counts: Array) -> Array:
    """Apply the usual correction: scale each road user's records up by how often police record them."""
    scaled: Array = counts * table("total").sum(0) / table("matched").sum(0)
    return scaled


def study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: a region's hospital admissions, and the police records of them."""
    cells = {
        "every admission": Cell(admissions(REGION)),
        "police records": Cell(admissions(REGION), recording()["by both together"]),
    }
    analyses = {
        "cyclist vs motorcyclist": Analysis(VERSUS_MOTORCYCLISTS),
        "cyclist vs car occupant": Analysis(VERSUS_CAR_OCCUPANTS),
        "cyclists": Analysis(CYCLISTS),
    }
    return Experiment(cells, analyses, repetitions, seed)


def direction(estimates: Array) -> tuple[float, float]:
    """Return the shares of datasets that find a ratio significantly below 1 and significantly above 1."""
    significant = estimates[:, 2] < LEVEL
    return float((significant & (estimates[:, 0] < 0)).mean()), float((significant & (estimates[:, 0] > 0)).mean())


def main(argv: list[str] | None = None) -> None:
    """Run the study, print its tables and optionally save them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the results and manifest here as JSON.")
    args = parser.parse_args(argv)

    matched, total = table("matched"), table("total")
    print("Matched to a police record, and share of crashes without a collision\n")
    for index, user in enumerate(USERS):
        rates = [matched[:, index].sum() / total[:, index].sum(), *(matched[:, index] / total[:, index])]
        shares = [share_without_collision(counts)[index] for counts in (total, matched, weighted_by_user(matched))]
        print(f"  {user:13s} all {rates[0]:.1%}, no collision {rates[1]:.1%}, other {rates[2]:.1%}", end=" | ")
        print(f"hospital {shares[0]:.1%}, police {shares[1]:.1%}, police weighted by user {shares[2]:.1%}")

    ratios = {}
    print("\nOdds ratio for a crash without a collision: hospital, then police if recording varies")
    for name, question in (("vs motorcyclists", VERSUS_MOTORCYCLISTS), ("vs car occupants", VERSUS_CAR_OCCUPANTS)):
        found = {kind: ratio_by_stage(admissions(), pipeline, question) for kind, pipeline in recording().items()}
        ratios[name] = {"hospital": found["by both together"][0][1], **{kind: rows[-1][1] for kind, rows in found.items()}}
        print(f"  {name}: " + ", ".join(f"{kind} {ratio:.2f}" for kind, ratio in ratios[name].items()))

    shares = {kind: ratio_by_stage(admissions(), pipeline, CYCLISTS)[-1][1] for kind, pipeline in recording().items()}
    print("\nShare of cyclists' crashes without a collision in police records, if recording varies")
    print("  " + ", ".join(f"{kind} {share:.1%}" for kind, share in shares.items()))

    results = study(args.repetitions, args.seed).run(args.workers)
    print(f"\n{results.table()}\n\nShare of datasets finding a ratio significantly below 1, and above 1:")
    found_direction = {" / ".join(key): direction(estimates) for key, estimates in results.estimates.items() if "vs" in key[1]}
    for name, (below, above) in found_direction.items():
        print(f"  {name}: {below:.1%}, {above:.1%}")
    if args.output:
        summary = [row._asdict() for row in results.summary()]
        saved = {"ratios": ratios, "shares": shares, "summary": summary, "direction": found_direction, "manifest": results.manifest}
        args.output.write_text(json.dumps(saved, indent=2) + "\n")
        sys.stderr.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()

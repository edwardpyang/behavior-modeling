"""Ask whether incomplete contact tracing hides superspreading, from published COVID-19 figures for Hong Kong.

Source: Adam et al. (2020), Clustering and superspreading potential of SARS-CoV-2 infections in Hong Kong. The
preprint gives the averages by setting: https://www.researchsquare.com/article/rs-29548/v1. The final paper is
Nature Medicine 26, 1714-1719: https://doi.org/10.1038/s41591-020-1092-0
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from socialsim import (
    Analysis,
    ChainCell,
    ClusterReproduction,
    Dispersion,
    Experiment,
    Outbreak,
    OutbreakCell,
    Reproduction,
    TopShare,
    Tracing,
)
from socialsim.arrays import Array

SETTINGS = ("family or work", "social")
# Traced pairs in each setting, and the mean number infected by a case that infected anyone there.
PAIRS = np.array([96 + 20, 55])
PER_SPREADER = np.array([1.36, 2.89])
SPREADERS = 94
MEAN = 0.58
CASES = round(PAIRS.sum() / MEAN)
PUBLISHED_DISPERSION, PUBLISHED_INTERVAL = 0.45, (0.31, 0.76)
QUESTIONS = {"mean": Reproduction(), "dispersion": Dispersion(), "80% from": TopShare()}
# Assumed shares of links or cases that tracing finds. No source measures them.
TRACED = (1.0, 0.75, 0.5, 0.25)


def solve(change: Callable[[float], float], low: float, high: float) -> float:
    """Return the positive number where *change* crosses 0, searching between two others on a log scale."""
    return float(np.exp(brentq(lambda log: change(np.exp(log)), np.log(low), np.log(high), xtol=1e-10)))


def mean_by_setting() -> Array:
    """Return infections per case in each setting."""
    share: Array = MEAN * PAIRS / PAIRS.sum()
    return share


def dispersion_by_setting() -> Array:
    """Return the dispersions that give the published mean number infected by those who infected anyone."""

    def gap(size: float, mean: float, per_spreader: float) -> float:
        return float(mean / (1 - (1 + mean / size) ** -size) - per_spreader)

    return np.array(
        [solve(lambda size, m=mean, p=per: gap(size, m, p), 1e-3, 1e3) for mean, per in zip(mean_by_setting(), PER_SPREADER, strict=True)]
    )


def ask(outbreak: Outbreak, tracing: Tracing | None = None) -> dict[str, float]:
    """Return what unlimited records would show."""
    cell = OutbreakCell(outbreak, tracing or Tracing())
    return {name: question.value(cell.recorded(), cell.groups) for name, question in QUESTIONS.items()}


def outbreaks(cases: int = CASES) -> dict[str, Outbreak]:
    """Return three explanations of the same mean and the same dispersion.

    The first uses the published averages by setting. The other two are made up to match its overall figures.
    """
    mean = mean_by_setting()
    measured = Outbreak.create(SETTINGS, mean, dispersion_by_setting(), cases)
    overall = ask(measured)["dispersion"]

    def even(size: float) -> Outbreak:
        return Outbreak.create(SETTINGS, mean, size, cases)

    return {
        "social settings differ": measured,
        "people differ": Outbreak.create(SETTINGS, mean, np.inf, cases, person=overall),
        "both settings alike": even(solve(lambda size: ask(even(size))["dispersion"] - overall, 0.05, 5)),
    }


def household_first(traced: float) -> Tracing:
    """Find every link in families and at work, and this share of social ones."""
    return Tracing([1, traced])


def lone_cases(kept: float) -> Tracing:
    """Find every link, and this share of the cases that infected nobody."""
    return Tracing(cases=[kept, 1])


def tipping_point(make: Callable[[float], Tracing], outbreak: Outbreak) -> float:
    """Return the share traced at which the recorded dispersion reaches 1, a usual sign of no superspreading."""
    return solve(lambda traced: ask(outbreak, make(traced))["dispersion"] - 1, 0.05, 1)


def share_of_large_clusters(outbreak: Outbreak, tracing: Tracing, size: int = 10) -> float:
    """Return the share of all cases in the data that are in clusters of at least this size."""
    clusters = ChainCell(outbreak, tracing).recorded()
    people = clusters * np.arange(len(clusters))
    return float(people[size:].sum() / people.sum())


def study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: studies with as many cases as Hong Kong's."""
    worlds = outbreaks()
    cells = {}
    for name, world in worlds.items():
        cells[f"{name}, complete"] = OutbreakCell(world)
        cells[f"{name}, 25% of social links"] = OutbreakCell(world, household_first(0.25))
    cells["social settings differ, half of lone cases"] = OutbreakCell(worlds["social settings differ"], lone_cases(0.5))
    return Experiment(cells, {name: Analysis(question) for name, question in QUESTIONS.items()}, repetitions, seed)


def main(argv: list[str] | None = None) -> None:
    """Run the study, print its tables and optionally save them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the results and manifest here as JSON.")
    args = parser.parse_args(argv)

    worlds = outbreaks()
    measured = worlds["social settings differ"]
    nobody = float(measured.distribution()[0])
    print(f"Dispersion by setting: {dict(zip(SETTINGS, dispersion_by_setting().round(3).tolist(), strict=True))}")
    print(f"Overall: predicted {ask(measured)['dispersion']:.2f}, published {PUBLISHED_DISPERSION} {PUBLISHED_INTERVAL}")
    print(f"Cases that infected nobody: predicted {nobody:.0%}, published {1 - SPREADERS / CASES:.0%}\n")

    table: dict[str, dict[str, dict[str, float]]] = {}
    policies = {"social links traced": household_first, "all links traced": Tracing, "lone cases found": lone_cases}
    for policy, make in policies.items():
        print(f"{policy:22s}  " + "  ".join(f"{share:>18.0%}" for share in TRACED))
        for name, world in worlds.items():
            found = [ask(world, make(share)) for share in TRACED]
            table[f"{policy} / {name}"] = {str(share): row for share, row in zip(TRACED, found, strict=True)}
            print(f"  {name:22s}" + "  ".join(f"{row['mean']:.2f} {row['dispersion']:5.2f} {row['80% from']:5.1%}" for row in found))
    print("Each entry: mean infections, dispersion, share of cases behind 80% of infections\n")

    tipping = {name: tipping_point(make, measured) for name, make in (("social links", household_first), ("lone cases", lone_cases))}
    print("Share traced at which dispersion reaches 1: " + ", ".join(f"{name} {share:.0%}" for name, share in tipping.items()))
    large = [share_of_large_clusters(measured, household_first(share)) for share in TRACED]
    print("Cases in clusters of 10 or more, by share of social links: " + ", ".join(f"{share:.0%}" for share in large))
    chain = ChainCell(measured, household_first(0.25))
    print(f"Mean infections worked out from cluster sizes at 25%: {ClusterReproduction().value(chain.recorded(), chain.groups):.2f}")

    results = study(args.repetitions, args.seed).run(args.workers)
    print(f"\n{results.table()}")
    if args.output:
        summary = [row._asdict() for row in results.summary()]
        saved = {"tracing": table, "tipping": tipping, "large_clusters": large, "summary": summary, "manifest": results.manifest}
        args.output.write_text(json.dumps(saved, indent=2) + "\n")
        sys.stderr.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()

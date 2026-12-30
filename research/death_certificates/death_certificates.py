"""Reproduce how mislabeled death certificates reverse a comparison, from published CDC figures.

An event is one person in one year. The "actor" side is the outcome, died or survived, and the target side
is the group that the person belongs to. Each stratum is an age band.

Source for rates and errors: Arias, Heron and Hakes (2016), The Validity of Race and Hispanic-origin
Reporting on Death Certificates in the United States: An Update. Vital and Health Statistics 2(172).
https://stacks.cdc.gov/view/cdc/45533
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from socialsim import Analysis, Cell, Experiment, OddsRatio, Pipeline, Rate, TargetLabelError, World
from socialsim.arrays import Array
from socialsim.experiment import LEVEL
from socialsim.observe import complete_cases

OUTCOMES = ("died", "survived")
GROUPS = ("AI/AN", "White")
PER = 100_000


class Band(NamedTuple):
    """One age band: deaths per 100,000 in 2009-2011, and the correction for mislabeling."""

    ages: str
    weight: float  # Share of the 2000 U.S. standard population.
    white: float
    recorded: float  # AI/AN, as certificates label people.
    corrected: float  # AI/AN, after CDC's correction.
    correction: float  # Self-identified AI/AN deaths over deaths labeled AI/AN.


# Rates are from Table 4 of the source and corrections from Table 2.
BANDS = (
    Band("0", 0.013818, 541.4, 471.6, 518.8, 1.10),
    Band("1-4", 0.055317, 24.8, 27.5, 30.3, 1.10),
    Band("5-14", 0.145565, 12.5, 14.2, 15.6, 1.10),
    Band("15-24", 0.138646, 65.6, 82.6, 90.9, 1.10),
    Band("25-34", 0.135573, 100.6, 122.1, 161.2, 1.32),
    Band("35-44", 0.162613, 168.4, 211.1, 278.6, 1.32),
    Band("45-54", 0.134834, 396.1, 412.5, 626.9, 1.52),
    Band("55-64", 0.087247, 825.0, 772.4, 1065.8, 1.38),
    Band("65-74", 0.066037, 1850.6, 1694.4, 2660.3, 1.57),
    Band("75-84", 0.044842, 4824.2, 3813.0, 5033.2, 1.32),
    Band("85+", 0.015508, 14111.6, 9238.6, 12194.9, 1.32),
)
# Age-adjusted rates from the same table, used only to check the ones above.
PUBLISHED = {"white": 743.6, "recorded": 621.6, "corrected": 858.9}
# All ages, 1999-2011 (Table 1): share of AI/AN deaths labeled AI/AN, and share of those labels that are right.
SENSITIVITY, PREDICTIVE_VALUE = 0.514, 0.721

# A separate study matched deaths in 1990-2009 to Indian Health Service patient records: deaths of patients, and
# how many of their certificates said AI/AN. Jim et al. (2014), Am J Public Health 104(S3), S295-S302, Table 1.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC4035863
IHS_DEATHS, IHS_LABELED = 187_537, 151_880

# A made-up state, with the standard age mix in both groups. AI/AN residents are few beside White ones, as they are
# nationally, so the deaths that lose their label barely move the White rate. Where they are not few, it rises too.
RESIDENTS = (50_000, 3_000_000)
QUESTION = OddsRatio("died", "AI/AN")


def column(name: str) -> Array:
    """Return one field for every age band."""
    return np.array([getattr(band, name) for band in BANDS])


def adjusted(rates: Array) -> float:
    """Return the age-adjusted rate: the average over the standard population."""
    return float(rates @ column("weight") / column("weight").sum())


def odds(rates: Array) -> Array:
    """Return the odds of dying, from deaths per 100,000."""
    return rates / (PER - rates)


def one_year() -> World:
    """Return a year in the made-up state, at CDC's corrected rates."""
    share = column("weight") / column("weight").sum()
    died = column("white") / PER
    base = World.create(OUTCOMES, share * sum(RESIDENTS), np.stack([died, 1 - died], 1), np.array(RESIDENTS) / sum(RESIDENTS), target_groups=GROUPS)
    return base.with_odds_ratio("died", "AI/AN", odds(column("corrected")) / odds(column("white")), hold_target_totals=True)


def mislabel(wrong_for_ai_an: Array | float, wrong_for_white: float = 0.0, *, survivors_too: bool = False) -> Pipeline:
    """Swap labels at these rates, for people who died and optionally for everyone."""
    strata = np.size(wrong_for_ai_an)
    swap = np.zeros((strata, 2, 2))
    swap[:, 0, 1], swap[:, 1, 0] = wrong_for_ai_an, wrong_for_white
    swap[:, 0, 0], swap[:, 1, 1] = 1 - swap[:, 0, 1], 1 - swap[:, 1, 0]
    right = np.broadcast_to(np.eye(2), swap.shape)
    return Pipeline((TargetLabelError(np.stack([swap, swap if survivors_too else right], 1)),))


def observations() -> dict[str, Pipeline]:
    """Return ways that certificates might be mislabeled, from no errors to CDC's measured ones."""
    deaths = one_year().expected()[:, 0].sum(0)
    mistaken = SENSITIVITY * deaths[0] * (1 - PREDICTIVE_VALUE) / PREDICTIVE_VALUE / deaths[1]
    return {
        "no errors": Pipeline(),
        # Only the net loss of AI/AN deaths is published by age, and it fixes how many are recorded.
        "deaths only, by age": mislabel(1 - 1 / column("correction")),
        "deaths only, same at every age": mislabel(1 - SENSITIVITY, mistaken),
        "living and dead alike": mislabel(1 - SENSITIVITY, mistaken, survivors_too=True),
    }


def recorded_rates(pipeline: Pipeline, *, relabel_population: bool = False) -> Array:
    """Return deaths per 100,000 by age band and group, as the records would show them.

    Populations come from the census, where people describe themselves, unless ``relabel_population``.
    """
    truth = one_year().expected()
    records = complete_cases(pipeline.expected(truth))
    population: Array = (records if relabel_population else truth).sum(1)
    rates: Array = PER * records[:, 0] / population
    return rates


def adjusted_ratio(rates: Array) -> float:
    """Return the age-adjusted AI/AN rate over the White one."""
    return adjusted(rates[:, 0]) / adjusted(rates[:, 1])


def questions() -> dict[str, Analysis]:
    """Return the odds ratio within age bands, and the age-adjusted rates that CDC publishes.

    The rates divide by census populations, where people describe themselves.
    """
    population, standard = one_year().expected().sum(1), column("weight")
    return {
        "within age": Analysis(QUESTION),
        "AI/AN rate": Analysis(Rate("AI/AN", population, actor="died", standard=standard, per=PER)),
        "AI/AN vs White": Analysis(Rate("AI/AN", population, actor="died", versus=("White",), standard=standard)),
    }


def study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: the same year with correct labels and with CDC's measured errors."""
    pipelines = observations()
    cells = {name: Cell(one_year(), pipelines[name]) for name in ("no errors", "deaths only, by age")}
    return Experiment(cells, questions(), repetitions, seed)


def direction(estimates: Array) -> tuple[float, float]:
    """Return the shares of datasets that find significantly lower and significantly higher mortality."""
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

    predicted = {name: recorded_rates(pipe, relabel_population="living" in name) for name, pipe in observations().items()}
    published = np.stack([column("recorded"), column("white")], 1)
    print("AI/AN death rate over White, by age\n")
    print("  ".join(["ages ", "published", *predicted]))
    for row, band in enumerate(BANDS):
        shown = [published[row], *(rates[row] for rates in predicted.values())]
        print(f"{band.ages:6s}", "  ".join(f"{pair[0] / pair[1]:.2f}" for pair in shown))
    ratios = {"published": adjusted_ratio(published), **{name: adjusted_ratio(rates) for name, rates in predicted.items()}}
    print("all   ", "  ".join(f"{ratio:.2f}" for ratio in ratios.values()))

    tipping = 1 / ratios["published"]
    print(f"\nCorrection at which recorded mortality would equal White mortality: {tipping:.2f}")
    print(f"Correction from the Indian Health Service match: {IHS_DEATHS / IHS_LABELED:.2f}")

    results = study(args.repetitions, args.seed).run(args.workers)
    found = {" / ".join(key): direction(estimates) for key, estimates in results.estimates.items() if key[1] != "AI/AN rate"}
    print(f"\n{results.table()}\n\nShare of datasets finding significantly lower, and higher, AI/AN mortality:")
    for name, (lower, higher) in found.items():
        print(f"  {name}: {lower:.1%}, {higher:.1%}")
    if args.output:
        summary = [row._asdict() for row in results.summary()]
        saved = {"ratios": ratios, "tipping": tipping, "summary": summary, "direction": found, "manifest": results.manifest}
        args.output.write_text(json.dumps(saved, indent=2) + "\n")
        sys.stderr.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()

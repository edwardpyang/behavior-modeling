"""Ask how testing only people with symptoms would change who seems to spread COVID-19.

An event is one exposure: one contact of one patient. A person with two patients as contacts counts twice. The
"actor" side is the outcome, infected or not, and the target side is whether the patient had symptoms. A contact who
is infected and never tested is recorded as not infected.

Source: Ge et al. (2021), COVID-19 Transmission Dynamics Among Close Contacts of Index Patients With COVID-19:
A Population-Based Cohort Study in Zhejiang Province, China. JAMA Internal Medicine 181(10).
https://pmc.ncbi.nlm.nih.gov/articles/PMC8383161
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import stats

from socialsim import (
    ActorLabelError,
    AgentEngine,
    Analysis,
    Cell,
    Experiment,
    Measurement,
    OddsRatio,
    Pipeline,
    Results,
    Share,
    World,
    ratio_by_stage,
    standardized,
)
from socialsim.arrays import Array
from socialsim.experiment import LEVEL

OUTCOMES = ("infected", "not infected")
PATIENTS = ("no symptoms", "symptoms")
# Infections and exposures, by the severity of the patient's illness (Table 2). The source calls exposures "contact
# events". There were more of them than of people, because some contacts were exposed to several patients (Table 1).
ASYMPTOMATIC, MILD, MODERATE = (11, 1_098), (180, 4_867), (136, 3_034)
INFECTED = np.array([ASYMPTOMATIC[0], MILD[0] + MODERATE[0]], float)
EXPOSURES = np.array([ASYMPTOMATIC[1], MILD[1] + MODERATE[1]], float)
DISTINCT_CONTACTS = 8_852
PATIENT_COUNT = 730
# Infected contacts who never had symptoms, whoever infected them.
SILENT = 61
# How often a contact infected by a patient with symptoms has none, relative to one infected by a patient without.
# The source gives this adjusted ratio for mild and for moderate illness, and no counts.
SILENT_RATIO = 0.3
SILENT_RATIO_INTERVALS = ((0.1, 0.9), (0.1, 0.8))
# Two other studies of the same question: infections and contacts, as each source counts them, for patients without symptoms and with.
# Hunan: Hu et al. (2021), Nature Communications 12, 1533, Table 2. https://pmc.ncbi.nlm.nih.gov/articles/PMC7943579
# Ningbo: Chen et al. (2020), Chinese Journal of Epidemiology 41(5), 667-671 (in Chinese). It gives 132 of 2,147 in
# all, 6.30% and 4.11%. A review gives 6 of 146: https://www.cebm.net/?p=19848. Ningbo is in Zhejiang.
OTHER_STUDIES = {"Hunan": ((15, 898), (194, 7_261)), "Ningbo": ((6, 146), (132 - 6, 2_147 - 146))}

SPREAD = Share("infected", "symptoms", versus=("no symptoms",))
SPREAD_ODDS = OddsRatio("infected", "symptoms")
# Assumed, not measured: how often a contact's outcome follows the patient's own fixed tendency to infect.
TENDENCIES = (0.0, 0.1, 0.25)


def observed() -> Array:
    """Return the source's exposures, by outcome and by whether the patient had symptoms."""
    return np.stack([INFECTED, EXPOSURES - INFECTED])


def measure(infected: Array, exposures: Array) -> Measurement:
    """Return how much higher the risk is from patients with symptoms, given both groups' counts."""
    return standardized(SPREAD.tables(np.stack([infected, exposures - infected])[None], truth().groups))


class Comparison(NamedTuple):
    """The ratio in another study, and how it differs from Zhejiang's.

    ``p`` treats contacts and studies as independent. Ningbo's contacts may be among Zhejiang's. ``undone_by`` is how
    many times larger the error of the difference would have to be for ``p`` to reach 0.05. Contacts of one patient are
    not independent, which makes the error larger. Below 1, the difference is not significant to begin with.
    """

    there: Measurement
    p: float
    undone_by: float


def margin(distance: float) -> float:
    """Return how many times larger an error could be before a difference this many errors wide loses significance."""
    return float(abs(distance) / stats.norm.isf(LEVEL / 2))


def elsewhere() -> dict[str, Comparison]:
    """Return the ratio in each other study, compared with Zhejiang's."""
    here = measure(INFECTED, EXPOSURES)
    found = {}
    for name, counts in OTHER_STUDIES.items():
        there = measure(*np.array(counts, float).T)
        distance = (here.point - there.point) / np.hypot(here.se, there.se)
        found[name] = Comparison(there, float(2 * stats.norm.sf(abs(distance))), margin(distance))
    return found


def missed(ratio: float) -> Array:
    """Return the share of infections without symptoms, by patient, from the total and the published ratio.

    It treats the source's adjusted ratio as if it were a plain one, because the counts are not published.
    """
    base = SILENT / (INFECTED[0] + ratio * INFECTED[1])
    if base > 1:
        raise ValueError(f"a ratio of {ratio} would need more infections without symptoms than there were infections")
    return np.array([base, ratio * base])


def smallest_ratio() -> float:
    """Return the lowest ratio that the source's totals allow: nobody infected by a patient without symptoms had any."""
    return float((SILENT - INFECTED[0]) / INFECTED[1])


def truth(spread: float | None = None) -> World:
    """Return a world with the source's exposures, or one with the same total infected and another ratio of risks."""
    if spread is None:
        infected = INFECTED
    else:
        risk = INFECTED.sum() / (EXPOSURES[0] + spread * EXPOSURES[1])
        infected = EXPOSURES * risk * np.array([1, spread])
    return World.create(OUTCOMES, 1, [1, 1], [1, 1], np.stack([infected, EXPOSURES - infected]), target_groups=PATIENTS)


def symptoms_only(silent: Array) -> Pipeline:
    """Record infections without symptoms as no infection, because those contacts are never tested."""
    by_patient = [[[1 - share, share], [0, 1]] for share in silent]  # Patient, true outcome, recorded outcome.
    return Pipeline((ActorLabelError(by_patient),))


def recorded(silent: Array, spread: float | None = None, question: Share | OddsRatio = SPREAD) -> float:
    """Return the ratio that testing by symptoms would record, with unlimited data."""
    return ratio_by_stage(truth(spread), symptoms_only(silent), question)[-1][1]


def ratio_to_explain(spread: float) -> float:
    """Return the published-style ratio at which testing by symptoms would record this much from no difference."""
    return float((SILENT * spread - INFECTED[0] * (spread - 1)) / (INFECTED[1] * (spread - 1) + SILENT))


def policies() -> dict[str, Pipeline]:
    """Return who gets tested, from everyone to people with symptoms."""
    average = np.full(2, SILENT / INFECTED.sum())
    return {
        "everyone tested": Pipeline(),
        "misses the same share for all": symptoms_only(average),
        "tested if symptoms": symptoms_only(missed(SILENT_RATIO)),
    }


def patients_differ(tendency: float) -> str:
    """Name the condition in which this share of outcomes follows the patient."""
    return f"everyone tested, patients differ ({tendency})"


def study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: the source's exposures under each policy, and with patients who differ in how much they infect."""
    cells = {name: Cell(truth(), pipeline) for name, pipeline in policies().items()}
    cells["no true difference, tested if symptoms"] = Cell(truth(1), policies()["tested if symptoms"])
    per_patient = EXPOSURES.sum() / PATIENT_COUNT
    for tendency in TENDENCIES[1:]:
        engine = AgentEngine(habit=tendency, persistent="target", events_per_person=per_patient)
        cells[patients_differ(tendency)] = Cell(truth(), engine=engine)
    return Experiment(cells, {"spread": Analysis(SPREAD)}, repetitions, seed)


def spread_from_patients(results: Results) -> dict[float, float]:
    """Return how many times more estimates vary if outcomes follow the patient, by how often they do."""

    def deviation(cell: str) -> float:
        return float(np.nanstd(results.estimates[cell, "spread"][:, 0], ddof=1))

    return {tendency: deviation(patients_differ(tendency)) / deviation("everyone tested") for tendency in TENDENCIES[1:]}


def main(argv: list[str] | None = None) -> None:
    """Run the study, print its tables and optionally save them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the results and manifest here as JSON.")
    args = parser.parse_args(argv)

    measured = measure(INFECTED, EXPOSURES)
    low, high = measured.interval()
    print(f"{EXPOSURES.sum():,.0f} exposures of {DISTINCT_CONTACTS:,} contacts to {PATIENT_COUNT} patients\n")
    print("Risk per exposure when the patient has symptoms, over the risk when the patient has none\n")
    print(f"  as measured: {measured.value:.2f} ({low:.2f} to {high:.2f}), p = {measured.p:.1g}")
    print(f"  that is significant until clustering makes its error {margin(measured.point / measured.se):.2f} times as large")
    print(f"  missing the same share for all: {recorded(np.full(2, SILENT / INFECTED.sum())):.2f}")

    others = elsewhere()
    for name, (there, differs, undone_by) in others.items():
        ends = there.interval()
        print(f"  {name}: {there.value:.2f} ({ends[0]:.2f} to {ends[1]:.2f}), p = {there.p:.2f}; differs from the first with p = {differs:.3f}")
        print(f"    p would be 0.05 with an error {undone_by:.3f} times as large")

    print("\nTesting contacts only if they have symptoms (smallest ratio possible: " + f"{smallest_ratio():.2f})")
    print("  ratio  infections missed: patient without symptoms, with symptoms  recorded  recorded if truly 1")
    table = {}
    for ratio in (0.9, 0.8, 0.5, SILENT_RATIO, 0.2):
        silent = missed(ratio)
        table[ratio] = {"missed": silent.tolist(), "recorded": recorded(silent), "from_nothing": recorded(silent, 1)}
        print(f"  {ratio:.1f}    {silent[0]:.0%}, {silent[1]:.0%}  {table[ratio]['recorded']:.2f}  {table[ratio]['from_nothing']:.2f}")

    explained = {name: ratio_to_explain(value) for name, value in (("measured", measured.value), ("low end", low))}
    print(
        "  With no true difference, it would record the measured ratio at "
        + f"{explained['measured']:.2f}, and its low end at {explained['low end']:.2f}"
    )

    results = study(args.repetitions, args.seed).run(args.workers)
    print(f"\n{results.table()}")
    varied = spread_from_patients(results)
    print("\nHow many times more estimates vary if outcomes follow the patient, against independent exposures:")
    print("  " + ", ".join(f"{tendency:.0%} of the time {ratio:.2f}" for tendency, ratio in varied.items()))
    if args.output:
        summary = [row._asdict() for row in results.summary()]
        saved = {
            "measured": [measured.value, low, high, measured.p],
            "elsewhere": {name: [other.there.value, *other.there.interval(), other.there.p, *other[1:]] for name, other in others.items()},
            "spread_from_patients": varied,
            "by_ratio": table,
            "explained": explained,
            "summary": summary,
            "manifest": results.manifest,
        }
        args.output.write_text(json.dumps(saved, indent=2) + "\n")
        sys.stderr.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()

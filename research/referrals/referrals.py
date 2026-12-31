"""Ask why records show fewer referrals for one patient group, when several reasons look alike.

An event is a visit where a referral was worth deciding on. The "actor" side is the outcome, referred or
not, and the target side is the patient's group. Each stratum is one doctor. All data are made up.
"""

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
from scipy import stats
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, xlogy

from socialsim import ActorLabelError, Analysis, Cell, Experiment, OddsRatio, Pipeline, World
from socialsim.arrays import Array
from socialsim.rng import stream

OUTCOMES = ("referred", "not referred")
PATIENTS = ("X", "Y", "Z")
PRACTICES, DOCTORS_PER_PRACTICE = 40, 8
VISITS = 20_000
WORLD_SEED = 2027
# Two explanations that are the same for every doctor, and whether each is about entries.
UNIFORM = {"doctors refer Y less": False, "Y's referrals go unrecorded": True}
# The gap that every "looks the same" world is built to show in the records, comparing within practices.
RECORDED_GAP = 0.75

PRACTICE = np.repeat(np.arange(PRACTICES), DOCTORS_PER_PRACTICE)
SAME_DOCTOR = OddsRatio("referred", "Y", versus=("X",))
SAME_PRACTICE = OddsRatio("referred", "Y", versus=("X",), within=PRACTICE)


def clinic(sorting: float = 0.0) -> World:
    """Return a world where every doctor treats all patient groups alike.

    With ``sorting`` above zero, group Y patients see the doctors who refer less often.
    """
    rng = stream(WORLD_SEED, 0, "world")
    tendency = rng.normal(size=PRACTICE.size)
    refers = expit(-0.4 + 0.8 * tendency)
    patients = rng.dirichlet([12, 6, 2], PRACTICES)[PRACTICE]
    patients[:, PATIENTS.index("Y")] *= np.exp(-sorting * tendency)
    patients /= patients.sum(1, keepdims=True)
    visits = np.full(PRACTICE.size, VISITS / PRACTICE.size)
    return World.create(OUTCOMES, visits, np.stack([refers, 1 - refers], 1), patients, zones=PRACTICE, target_groups=PATIENTS)


def unequal_care(ratio: float) -> World:
    """Return a world where every doctor refers group Y less often, by this odds ratio."""
    return clinic().with_odds_ratio("referred", "Y", ratio, hold_target_totals=True)


def entry(group: str, rate: float | Array) -> Pipeline:
    """Record this share of one group's referrals, the same for all or by doctor. The rest stay in the data as "not referred"."""
    confusion = np.tile(np.eye(2), (*np.shape(rate), len(PATIENTS), 1, 1))
    confusion[..., PATIENTS.index(group), 0, :] = np.stack([rate, 1 - np.asarray(rate)], -1)
    return Pipeline((ActorLabelError(confusion),))


def same_records(ratio: float) -> Cell:
    """Return equal care whose expected records are exactly those of ``unequal_care(ratio)``, for a ratio up to 1.

    A doctor who refers a share p of patients would refer p * ratio / (1 - p + p * ratio) of group Y under unequal
    care. Here that doctor refers p of them, and enters the share that makes up the difference.
    """
    if not 0 < ratio <= 1:
        raise ValueError("missing entries can only lower a ratio, so it must be above 0 and at most 1")
    refers = clinic().actors[:, OUTCOMES.index("referred")]
    return Cell(clinic(), entry("Y", ratio / (1 - refers + ratio * refers)))


def recorded_ratio(cell: Cell, question: OddsRatio) -> float:
    """Return the odds ratio that unlimited records would show."""
    return question.value(cell.recorded(), cell.groups)


def _solve(build: Callable[[float], Cell], goal: float, low: float, high: float) -> tuple[Cell, float]:
    """Find the setting at which the records show ``goal`` when patients of the same practice are compared."""
    setting = cast(float, brentq(lambda value: recorded_ratio(build(value), SAME_PRACTICE) - goal, low, high))
    return build(setting), setting


def scenarios() -> tuple[dict[str, Cell], dict[str, float]]:
    """Return each world, and the settings that make them look alike."""
    care, ratio = _solve(lambda value: Cell(unequal_care(value)), RECORDED_GAP, 0.3, 1)
    records, rate = _solve(lambda value: Cell(clinic(), entry("Y", value)), RECORDED_GAP, 0.3, 1)
    sorting, strength = _solve(lambda value: Cell(clinic(value)), RECORDED_GAP, 0, 3)
    hidden, hidden_rate = _solve(lambda value: Cell(unequal_care(ratio), entry("X", value)), 1, 0.3, 1)
    cells = {
        "no gap": Cell(clinic()),
        "doctors refer Y less": care,
        "Y's referrals go unrecorded": records,
        "Y sees doctors who refer less": sorting,
        "real gap, hidden by records": hidden,
    }
    settings = {
        "true_ratio": ratio,
        "entry_rate_y": rate,
        "sorting": strength,
        "entry_rate_x_when_hidden": hidden_rate,
    }
    return cells, settings


def best_fit(records: Array, *, entries: bool) -> tuple[float, float]:
    """Fit one explanation of a gap that is the same for every doctor, by maximum likelihood.

    With ``entries``, group Y's referrals are entered at one rate. Without, every doctor refers Y less by one odds
    ratio. Each doctor also has a rate of referral, which has a closed form given the rate or ratio. Returns the
    log likelihood, less a constant that is the same for both explanations, and the rate or ratio.
    """
    own = PATIENTS.index("Y")
    others_yes, others_no = np.delete(records, own, 2).sum(2).T
    yes, no = records[:, :, own].T

    def fitted(value: float) -> float:
        # Setting the slope of the log likelihood to 0 gives square * p**2 + line * p + referred = 0.
        referred, extra = others_yes + yes, value - 1
        if entries:
            square = value * (referred + others_no + no)
            line = -(referred * (1 + value) + others_no + value * no)
        else:
            square = extra * (yes - referred - others_no)
            line = referred * (extra - 1) - others_no - no - extra * (yes + no)
        refers = 2 * referred / (np.sqrt(np.maximum(line**2 - 4 * square * referred, 0)) - line)
        refers_y = refers * value if entries else refers * value / (1 + extra * refers)
        terms = xlogy(others_yes, refers) + xlogy(others_no, 1 - refers) + xlogy(yes, refers_y) + xlogy(no, 1 - refers_y)
        return float(terms.sum())

    found = minimize_scalar(lambda value: -fitted(value), bounds=(0.05, 1), method="bounded", options={"xatol": 1e-9})
    return -float(found.fun), float(found.x)


def visits_to_tell_apart(chance: float = 0.95) -> float:
    """Return the visits to these doctors at which the better fit is about this often the true explanation.

    One world has unequal care and the other missing entries, each the same for every doctor. This is for the harder
    of the two to recognize. In large samples the difference in log likelihood is normal, with a variance of twice its
    mean, and its mean is proportional to visits. ``told_apart`` checks that by simulation.
    """
    expected = [scenarios()[0][name].recorded() for name in UNIFORM]
    differences = [abs(best_fit(records, entries=True)[0] - best_fit(records, entries=False)[0]) for records in expected]
    return VISITS * 2 * float(stats.norm.ppf(chance)) ** 2 / min(differences)


def told_apart(visits: float, repetitions: int, seed: int) -> dict[str, float]:
    """Return how often the better fit is the true explanation, in simulated datasets from each world."""
    cells, found = scenarios()[0], {}
    for name, entries in UNIFORM.items():
        cell = replace(cells[name], world=cells[name].world.scaled(visits / VISITS))
        draws = [cell.draw(stream(seed, number, "told_apart", f"{name}, {visits:.0f}")) for number in range(repetitions)]
        found[name] = float(np.mean([best_fit(records, entries=entries)[0] > best_fit(records, entries=not entries)[0] for records in draws]))
    return found


def audit(rate: float) -> tuple[float, int]:
    """Say what checking charts would find if missing entries explained the gap.

    Returns the share of group Y visits recorded as "not referred" that did have a referral, and how many of
    those charts give a 95% chance of finding at least one.
    """
    visits: Array = clinic().expected()[:, :, PATIENTS.index("Y")].sum(0)
    missed = visits[0] * (1 - rate)
    share = float(missed / (missed + visits[1]))
    return share, math.ceil(math.log(0.05) / math.log(1 - share))


def compare_explanations(ratio: float, repetitions: int, seed: int) -> dict[str, dict[str, float]]:
    """Print how close missing entries come to unequal care, and return how often the two can be told apart."""
    cells = scenarios()[0]
    care, twin = cells["doctors refer Y less"], same_records(ratio)
    print("\nRecorded odds ratio within doctors, and the largest difference from unequal care in any expected count:")
    shown = {"unequal care": care, "one entry rate for all doctors": cells["Y's referrals go unrecorded"], "entry rate by doctor": twin}
    for name, cell in shown.items():
        print(f"  {name}: {recorded_ratio(cell, SAME_DOCTOR):.4f}, {np.abs(cell.recorded() - care.recorded()).max():.2g}")
    entered = twin.pipeline.kernel(len(OUTCOMES), len(PATIENTS))[:, 0, 1, 0, 1]
    print(f"  entry rates by doctor: {entered.min():.0%} to {entered.max():.0%}")

    print("\nIf the gap or the entry rate is the same for every doctor, how often the better fit is the true explanation:")
    found = {}
    for visits in (VISITS, visits_to_tell_apart()):
        found[f"{visits:.0f}"] = rates = told_apart(visits, repetitions, seed)
        print(f"  {visits:,.0f} visits: " + ", ".join(f"{name} {rate:.1%}" for name, rate in rates.items()))
    return found


def study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: both comparisons in every world."""
    analyses = {"same doctor": Analysis(SAME_DOCTOR), "same practice": Analysis(SAME_PRACTICE)}
    return Experiment(scenarios()[0], analyses, repetitions, seed)


def main(argv: list[str] | None = None) -> None:
    """Run the study, print its table and optionally save it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the summary and manifest here as JSON.")
    args = parser.parse_args(argv)
    results = study(args.repetitions, args.seed).run(args.workers)
    settings = scenarios()[1]
    share, charts = audit(settings["entry_rate_y"])
    print(results.table())
    print("\nSettings that make the worlds look alike:")
    for name, value in settings.items():
        print(f"  {name}: {value:.3f}")
    print(f'\nIf missing entries explain it, {share:.1%} of Y\'s "not referred" charts hold a referral.')
    print(f"Checking {charts} of them would find at least one 95% of the time.")

    apart = compare_explanations(settings["true_ratio"], args.repetitions, args.seed)
    if args.output:
        rows = [row._asdict() for row in results.summary()]
        saved = {"summary": rows, "settings": settings, "telling_apart": apart, "manifest": results.manifest}
        args.output.write_text(json.dumps(saved, indent=2) + "\n")
        sys.stderr.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()

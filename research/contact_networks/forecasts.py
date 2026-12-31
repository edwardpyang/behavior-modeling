"""Check a score for forecasts of contacts in made-up worlds where the value of knowing the pair is known.

Each forecast learns from the first days and predicts, for each later day, which pairs meet. Pair forecasts use what
two people did together before. The others know only groups or single people. Everyone is present and seen every day.
"""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from typing import NamedTuple

import numpy as np
from comparisons import match_totals, uneven_activity
from scipy.optimize import minimize
from scipy.special import expit, logit

from socialsim import Network
from socialsim.arrays import Array, Generator
from socialsim.rng import stream

GROUPS, PER_GROUP = 4, 30
PEOPLE = GROUPS * PER_GROUP
GROUP = np.repeat(np.arange(GROUPS), PER_GROUP)
TRAINING, TEST = 21, 7  # Days.
WITHIN, BETWEEN = 0.12, 0.03  # Average chance that two people meet on a day.
SHAPE = 0.5  # Of the weights for uneven activity.
PAIR_SHAPE = 0.3  # Of the chances that differ between pairs. Smaller values differ more.
PERSISTENCE = 0.5
FEW, FEW_WEIGHT, FEW_CHANCE = 5, 100.0, 0.05  # Very active people in each group, their weight, and the average chance.
PRIOR_DAYS = 2  # Weight of the group's rate in a pair's or person's own rate.
PENALTY = 0.5  # On the squared effect of each person.
SEED = 2026
CERTAIN = 3  # Simulation errors by which a difference must differ from 0. Anything less is a tie.

LEFT, RIGHT = np.triu_indices(PEOPLE, 1)
SAME = GROUP[LEFT] == GROUP[RIGHT]
_, BLOCK = np.unique(np.minimum(GROUP[LEFT], GROUP[RIGHT]) * GROUPS + np.maximum(GROUP[LEFT], GROUP[RIGHT]), return_inverse=True)
BLOCKS = int(BLOCK.max()) + 1  # Unordered pairs of groups.

WITHOUT_PAIRS = ("group rates", "individual histories", "fitted activity")
WITH_PAIRS = ("persistence", "pair history")
REFERENCES = ("carry forward", "constant return", "true chances")
NAMES = (*WITHOUT_PAIRS, *WITH_PAIRS, *REFERENCES)


def _people(chance: Array, persistence: float = 0.0, activity: Array | None = None) -> Network:
    names = tuple(f"group {place}" for place in range(GROUPS))
    return Network(names, GROUP, np.ones((TRAINING + TEST, PEOPLE), bool), chance, persistence, activity=activity)


def _by_group() -> Array:
    return np.where(np.eye(GROUPS, dtype=bool), WITHIN, BETWEEN)


def uniform(generator: Generator) -> Network:
    """Pairs of the same groups are alike, and no pair remembers."""
    return _people(_by_group())


def uneven(generator: Generator) -> Network:
    """People differ in activity. Pairs differ only because of that, and no pair remembers."""
    return match_totals(uniform(generator), uneven_activity(PEOPLE, SHAPE, generator))[0]


def very_uneven(generator: Generator) -> Network:
    """A few people in each group are far more active, and groups do not matter. No pair remembers. A stress test."""
    weights = np.where(np.arange(PEOPLE) % PER_GROUP < FEW, FEW_WEIGHT, 1.0)
    return match_totals(_people(np.full((GROUPS, GROUPS), FEW_CHANCE)), weights)[0]


def lasting(generator: Generator) -> Network:
    """Pairs differ for good, for no reason that groups or single people show. No pair remembers yesterday."""
    average = np.where(SAME, WITHIN, BETWEEN)
    chance = np.zeros((PEOPLE, PEOPLE))
    chance[LEFT, RIGHT] = generator.beta(PAIR_SHAPE, PAIR_SHAPE * (1 - average) / average)
    # Each person is a group of one here, because a network states chances by group.
    names = tuple(f"person {place}" for place in range(PEOPLE))
    return Network(names, np.arange(PEOPLE), np.ones((TRAINING + TEST, PEOPLE), bool), chance + chance.T)


def remembering(generator: Generator) -> Network:
    """Pairs of the same groups are alike, and often repeat what they did the day before."""
    return _people(_by_group(), PERSISTENCE)


class World(NamedTuple):
    """People to draw contacts for, and which pair forecasts should be credited."""

    people: Callable[[Generator], Network]
    credited: tuple[str, ...]


# The names are also the names of the random streams.
WORLDS = {
    "uniform": World(uniform, ()),
    "uneven activity": World(uneven, ()),
    "diagnostic": World(very_uneven, ()),
    "lasting pairs": World(lasting, WITH_PAIRS),
    "remembering pairs": World(remembering, ("persistence",)),
}


def _by_block(values: Array) -> Array:
    return np.bincount(BLOCK, values, BLOCKS)


def fitted_activity(contacts: Array, days: int, rate: Array) -> Array:
    """Fit log odds with one intercept per pair of groups and one effect per person, and return each pair's chance.

    ``contacts`` counts training days with a contact for each pair. Only totals by person and by pair of groups enter the
    fit, so it knows nothing about who met whom. Pairs of groups that never or always met stay at that rate.
    """
    used = (rate > 0) & (rate < 1)
    left, right, block, met = LEFT[used], RIGHT[used], BLOCK[used], contacts[used]
    if not used.any():
        return rate

    def loss(at: Array) -> tuple[float, Array]:
        person = at[:PEOPLE]
        odds = at[PEOPLE:][block] + person[left] + person[right]
        rest = days * expit(odds) - met
        slope = np.bincount(left, rest, PEOPLE) + np.bincount(right, rest, PEOPLE) + 2 * PENALTY * person
        return float(days * np.logaddexp(0, odds).sum() - met @ odds + PENALTY * person @ person), np.r_[slope, np.bincount(block, rest, BLOCKS)]

    start = np.zeros(PEOPLE + BLOCKS)
    start[PEOPLE + block] = logit(rate[used])
    found = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 2_000, "ftol": 1e-13, "gtol": 1e-6}).x
    chance = rate.copy()
    chance[used] = expit(found[PEOPLE:][block] + found[left] + found[right])
    return chance


def individual_histories(contacts: Array, days: int, rate: Array) -> Array:
    """Combine each person's own rate with the other's group, on the odds scale."""
    met, group_rate = np.zeros((PEOPLE, GROUPS)), np.zeros((GROUPS, GROUPS))
    for one, other in ((LEFT, RIGHT), (RIGHT, LEFT)):
        np.add.at(met, (one, GROUP[other]), contacts)
        group_rate[GROUP[one], GROUP[other]] = rate
    possible = days * (PER_GROUP - (GROUP[:, None] == np.arange(GROUPS)))
    own = (met + PRIOR_DAYS * group_rate[GROUP]) / (possible + PRIOR_DAYS)
    used = (rate > 0) & (rate < 1)
    chance = rate.copy()
    one, other = own[LEFT, GROUP[RIGHT]][used], own[RIGHT, GROUP[LEFT]][used]
    chance[used] = expit(logit(one) + logit(other) - logit(rate[used]))
    return chance


def fitted_persistence(training: Array, rate: Array) -> float:
    """Return the persistence that best explains how often pairs met again, by least squares over pairs of groups."""
    prior = _by_block(training[:-1].sum(0))
    returned = _by_block((training[:-1] & training[1:]).sum(0))
    block_rate = _by_block(rate) / np.bincount(BLOCK)
    used = (prior > 0) & (block_rate < 1)
    if not used.any():
        return np.nan
    room = 1 - block_rate[used]
    excess = returned[used] / prior[used] - block_rate[used]
    return float(np.clip((prior[used] * room * excess).sum() / (prior[used] * room**2).sum(), 0, 1))


def forecasts(met: Array, true_chance: Array, persistence: float) -> dict[str, Array]:
    """Return each forecast for the test days, [TEST, pairs], from contacts by day and pair, [TRAINING + TEST, pairs].

    Parameters come from the training days only. A forecast for one day also uses the day before.
    """
    training, yesterday = met[:TRAINING], met[TRAINING - 1 : -1]
    contacts = training.sum(0).astype(float)
    rate = (_by_block(contacts) / np.bincount(BLOCK) / TRAINING)[BLOCK]
    repeat = fitted_persistence(training, rate)
    prior = training[:-1].sum()
    again = (training[:-1] & training[1:]).sum() / prior if prior else np.nan
    found = {
        "group rates": rate,
        "individual histories": individual_histories(contacts, TRAINING, rate),
        "fitted activity": fitted_activity(contacts, TRAINING, rate),
        "persistence": repeat * yesterday + (1 - repeat) * rate,
        "pair history": (contacts + PRIOR_DAYS * rate) / (TRAINING + PRIOR_DAYS),
        "carry forward": yesterday.astype(float),
        "constant return": np.where(yesterday, again, rate),
        "true chances": persistence * yesterday + (1 - persistence) * true_chance,
    }
    return {name: np.broadcast_to(found[name], yesterday.shape) for name in NAMES}


def brier(chance: Array, met: Array) -> float:
    """Return the mean squared error over all pairs on each day, averaged over days."""
    return float(((chance - met) ** 2).mean(1).mean())


def return_error(chance: Array, met: Array, yesterday: Array) -> float:
    """Compare the average chance with the share that met again, among yesterday's contacts, averaged over days.

    This is a description and not a score. NaN if no day has a contact the day before.
    """
    gaps = [abs(day[prior].mean() - now[prior].mean()) for day, now, prior in zip(chance, met, yesterday, strict=True) if prior.any()]
    return float(np.mean(gaps)) if gaps else np.nan


def true_chances(network: Network) -> Array:
    """Return the chance of a fresh contact for each pair."""
    chance = network.probability[network.group[LEFT], network.group[RIGHT]]
    if network.activity is None:
        return chance
    changed: Array = expit(logit(chance) + np.log(network.activity[LEFT] * network.activity[RIGHT]))
    return changed


def one_study(world: str, number: int) -> Array:
    """Draw one made-up study and return the Brier score and return error of each forecast, [2, forecasts]."""
    network = WORLDS[world].people(stream(SEED, number, "people", world))
    edges = network.draw(stream(SEED, number, "score", world))
    met = np.zeros((TRAINING + TEST, PEOPLE, PEOPLE), bool)
    met[edges.day, edges.left, edges.right] = True
    pairs = met[:, LEFT, RIGHT]
    today, yesterday = pairs[TRAINING:], pairs[TRAINING - 1 : -1]
    found = forecasts(pairs, true_chances(network), network.persistence)
    return np.array([[brier(chance, today) for chance in found.values()], [return_error(chance, today, yesterday) for chance in found.values()]])


class Gain(NamedTuple):
    """How much lower a pair forecast's Brier score is than another's, over the same studies, with its simulation error."""

    mean: float
    mcse: float

    @property
    def better(self) -> bool:
        """Whether the pair forecast is better beyond simulation error."""
        return self.mean > CERTAIN * self.mcse

    @property
    def tie(self) -> bool:
        """Whether simulation error could explain the difference."""
        return abs(self.mean) <= CERTAIN * self.mcse


def gain(scores: Array, pair: str, other: str) -> Gain:
    """Compare two forecasts, given Brier scores, [repetitions, forecasts]. Studies are the independent units."""
    difference = scores[:, NAMES.index(other)] - scores[:, NAMES.index(pair)]
    return Gain(float(difference.mean()), float(difference.std(ddof=1) / len(difference) ** 0.5))


def credited(scores: Array, pair: str) -> bool:
    """Say whether a pair forecast beats every forecast that knows only groups and single people. A tie is not enough."""
    return all(gain(scores, pair, other).better for other in WITHOUT_PAIRS)


def run(repetitions: int, workers: int = 1) -> dict[str, Array]:
    """Return scores for each world, [repetitions, 2, forecasts]. They do not depend on ``workers``."""
    found = {}
    for world in WORLDS:
        study = partial(one_study, world)
        if workers == 1:
            found[world] = np.array([study(number) for number in range(repetitions)])
        else:
            with ProcessPoolExecutor(workers) as pool:
                found[world] = np.array(list(pool.map(study, range(repetitions))))
    return found


def main(argv: list[str] | None = None) -> None:
    """Score every forecast in every world and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=60)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    results = run(args.repetitions, args.workers)
    for title, place, scale in (("Brier score x 1,000. Lower is better.", 0, 1000), ("Error in the share that met again. A description only.", 1, 1)):
        print(f"\n{title}\n{'world':18s}" + "".join(f"{name:>21s}" for name in NAMES))
        for world, scores in results.items():
            print(f"{world:18s}" + "".join(f"{value:21.{2 if place == 0 else 3}f}" for value in scores[:, place].mean(0) * scale))
    print("\nGain of each pair forecast, x 1,000, with its simulation error. It is credited only if it beats all three.")
    for (world, scores), pair in product(results.items(), WITH_PAIRS):
        gains = [gain(scores[:, 0], pair, other) for other in WITHOUT_PAIRS]
        text = "  ".join(
            f"{name} {1000 * found.mean:+7.3f} ±{1000 * found.mcse:.3f}{' tie' if found.tie else '    '}"
            for name, found in zip(WITHOUT_PAIRS, gains, strict=True)
        )
        print(f"{world:18s} {pair:12s} {text}  {'credited' if credited(scores[:, 0], pair) else 'not credited'}")


if __name__ == "__main__":
    main()

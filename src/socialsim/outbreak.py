"""Contagion: cases that infect others, and contact tracing that sees only part of it."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from socialsim.arrays import Array, Generator, Settings
from socialsim.world import Groups

# What a condition's records count. Questions about one kind refuse the other.
INFECTIONS, CLUSTER_SIZES = "infections per case", "cluster sizes"
LOST = 1e-9  # Largest probability that a truncated distribution may leave out.
MAX_COUNT = 2**14
MAX_CLUSTER = 2**16
SUBSTITUTIONS, NEWTON_STEPS, NEWTON_TOLERANCE = 10, 60, 1e-14
PERSON_NODES = 200


@dataclass(frozen=True)
class Outbreak(Settings):
    """How many people each case infects in each setting.

    In setting ``j`` a case infects a negative binomial number of people, with this ``mean`` and
    ``dispersion``. Small dispersion means that a few cases cause most infections there, and infinity means that
    counts vary by chance only (Poisson). ``person`` is the dispersion of a factor that multiplies one
    case's mean in *every* setting, because some people are more infectious wherever they are. The default,
    infinity, makes settings independent. ``most`` is the largest number a case can infect in a setting, as in
    a household; larger draws are cut to it, which lowers the mean.

    ``cases`` is how many cases there are, or how many start a chain (see ``ChainCell``). Nobody runs out of
    people to infect except through ``most``, and nothing changes over time.
    """

    settings: tuple[str, ...]
    mean: Array
    dispersion: Array
    cases: int
    person: float
    most: Array

    @classmethod
    def create(
        cls, settings: Sequence[str], mean: ArrayLike, dispersion: ArrayLike, cases: int, *, person: float = np.inf, most: ArrayLike = np.inf
    ) -> Self:
        """Validate and broadcast the inputs. ``mean``, ``dispersion`` and ``most`` have one entry per setting, or one for all."""
        names = tuple(settings)
        if not names or len(set(names)) != len(names):
            raise ValueError("settings must have unique names")
        arrays = [np.broadcast_to(np.asarray(values, float), (len(names),)).copy() for values in (mean, dispersion, most)]
        if not np.all(np.isfinite(arrays[0])) or np.any(arrays[0] < 0) or arrays[0].sum() <= 0:
            raise ValueError("mean must be finite and non-negative, and positive somewhere")
        if not all(np.all(values > 0) for values in arrays[1:]) or not person > 0:
            raise ValueError("dispersion, person and most must be positive")
        if cases < 1:
            raise ValueError("need at least one case")
        return cls(names, arrays[0], arrays[1], int(cases), float(person), arrays[2])

    def distribution(self, links: ArrayLike = 1.0) -> Array:
        """Return the chance that a case has 0, 1, 2, ... traced infections, when ``links`` of them are traced.

        ``links`` has one entry per setting, or one for all.
        """
        traced = _links(links, len(self.settings))
        factor, weight = self._person()
        size = 64
        while size <= MAX_COUNT:
            total = np.ones((len(factor), size + 1), complex)
            for place in range(len(self.settings)):
                total *= np.fft.rfft(self._setting(place, factor, traced[place], size), 2 * size, axis=1)
            chance: Array = np.clip(weight @ np.fft.irfft(total, 2 * size, axis=1)[:, :size], 0, None)
            if chance.sum() > 1 - LOST:
                return chance
            size *= 2
        raise ValueError(f"counts above {MAX_COUNT} are too likely; use a larger dispersion or a smaller mean")

    def sample(self, size: int, generator: Generator) -> Array:
        """Draw how many people each of ``size`` cases infects, [size, J]."""
        rate = np.broadcast_to(self.mean, (size, len(self.settings))).copy()
        if np.isfinite(self.person):
            rate *= generator.gamma(self.person, 1 / self.person, size)[:, None]
        for place in np.flatnonzero(np.isfinite(self.dispersion)):
            rate[:, place] *= generator.gamma(self.dispersion[place], 1 / self.dispersion[place], size)
        infected: Array = np.minimum(generator.poisson(rate), self.most).astype(int)
        return infected

    def _person(self) -> tuple[Array, Array]:
        """Return values of the shared factor and their weights, to average over."""
        if np.isinf(self.person):
            return np.ones(1), np.ones(1)
        shape, scale = self.person, 1 / self.person
        # Below this factor nobody is infected, so all smaller values share one node.
        low, high = max(float(stats.gamma.ppf(1e-13, shape, scale=scale)), 1e-12), float(stats.gamma.isf(1e-14, shape, scale=scale))
        node, weight = np.polynomial.legendre.leggauss(PERSON_NODES)
        half = np.log(high / low) / 2
        factor = low * np.exp(half * (node + 1))
        return np.r_[low, factor], np.r_[
            stats.gamma.cdf(low, shape, scale=scale), half * weight * factor * stats.gamma.pdf(factor, shape, scale=scale)
        ]

    def _setting(self, place: int, factor: Array, traced: float, size: int) -> Array:
        """Return the distribution of traced infections in one setting, for each value of the shared factor."""
        most = self.most[place]
        if np.isinf(most):
            # Losing links at random leaves the same distribution with a smaller mean.
            return _negative_binomial(np.arange(size), factor[:, None] * self.mean[place] * traced, self.dispersion[place])
        top = int(most)
        chance = _negative_binomial(np.arange(top), factor[:, None] * self.mean[place], self.dispersion[place])
        chance = np.c_[chance, np.clip(1 - chance.sum(1), 0, None)]
        kept = stats.binom.pmf(np.arange(size)[None], np.arange(top + 1)[:, None], traced)
        result: Array = chance @ kept
        return result


def _negative_binomial(count: Array, mean: Array, dispersion: float) -> Array:
    if np.isinf(dispersion):
        chance: Array = stats.poisson.pmf(count, mean)
    else:
        chance = stats.nbinom.pmf(count, dispersion, dispersion / (dispersion + mean))
    return chance


def _links(values: ArrayLike, settings: int) -> Array:
    links = np.asarray(values, float)
    if links.shape not in ((), (settings,)):
        raise ValueError(f"links needs one chance, or one for each of {settings} settings: got shape {links.shape}")
    if not np.all((links >= 0) & (links <= 1)):
        raise ValueError("links must be between 0 and 1")
    return np.broadcast_to(links, (settings,))


@dataclass(frozen=True)
class Tracing(Settings):
    """What contact tracing sees.

    ``links``: chance that an infection is linked to the case that caused it, by setting or for all.
    ``cases``: chance that a case is in the data, for all or by its number of traced infections, 0, 1, 2, ....
    The last entry covers all larger numbers. ``[0.5, 1]`` loses half the cases that seem to infect nobody.
    """

    links: ArrayLike = 1.0
    cases: ArrayLike = 1.0

    def kept(self, size: int) -> Array:
        """Return the chance of being in the data for cases with 0 to ``size - 1`` traced infections."""
        chance = np.atleast_1d(np.asarray(self.cases, float))
        if chance.ndim != 1 or not np.all((chance >= 0) & (chance <= 1)) or not chance.any():
            raise ValueError("cases must be chances between 0 and 1, and not all 0")
        extended: Array = chance[np.minimum(np.arange(size), len(chance) - 1)]
        return extended


@dataclass(frozen=True)
class OutbreakCell:
    """One condition for an experiment: a number of cases, and the infections traced to each.

    Records say how many cases have 0, 1, 2, ... traced infections. The cases are independent. This does not
    ask whether the people they infected are in the data as cases; ``ChainCell`` does.
    """

    outbreak: Outbreak
    tracing: Tracing = field(default_factory=Tracing)

    @property
    def groups(self) -> Groups:
        """What the records count, and the settings."""
        return Groups((INFECTIONS,), self.outbreak.settings)

    def truth(self) -> Array:
        """Return the expected number of cases with each number of infections."""
        expected: Array = self.outbreak.cases * self.outbreak.distribution()
        return expected

    def recorded(self) -> Array:
        """Return the expected number of cases in the data with each number of traced infections."""
        seen = self.outbreak.distribution(self.tracing.links)
        expected: Array = self.outbreak.cases * seen * self.tracing.kept(len(seen))
        return expected

    def draw(self, generator: Generator) -> Array:
        """Return one random set of records."""
        infected = self.outbreak.sample(self.outbreak.cases, generator)
        traced = generator.binomial(infected, _links(self.tracing.links, infected.shape[1])).sum(1)
        counts: Array = np.bincount(traced[generator.random(len(traced)) < self.tracing.kept(int(traced.max()) + 1)[traced]])
        return counts


@dataclass(frozen=True)
class ChainCell:
    """One condition where every new case goes on to infect others, until each chain dies out.

    ``outbreak.cases`` is how many chains start. Records say how many clusters of linked cases there are of
    each size. A link is seen when tracing finds it *and* both people are in the data, so one missed case
    can split a chain into several clusters. Chains must die out, so the mean number of infections must be
    below 1.
    """

    outbreak: Outbreak
    tracing: Tracing = field(default_factory=Tracing)

    @property
    def groups(self) -> Groups:
        """What the records count, and the settings."""
        return Groups((CLUSTER_SIZES,), self.outbreak.settings)

    def truth(self) -> Array:
        """Return the expected number of chains of each size, from size 0, which no chain has."""
        return self._clusters(Tracing())

    def recorded(self) -> Array:
        """Return the expected number of recorded clusters of each size."""
        return self._clusters(self.tracing)

    def draw(self, generator: Generator) -> Array:
        """Return one random set of clusters."""
        if self.outbreak.mean.sum() >= 1:
            self._mean()  # Limits on infections may still bring the mean below 1.
        links = _links(self.tracing.links, len(self.outbreak.settings))
        infector, first = [np.full(self.outbreak.cases, -1)], [0]
        while len(infector[-1]):
            living = np.arange(first[-1], first[-1] + len(infector[-1]))
            infected = self.outbreak.sample(len(living), generator)
            traced = [generator.random(count) < chance for count, chance in zip(infected.sum(0), links, strict=True)]
            parents = np.concatenate([np.repeat(living, infected[:, place]) for place in range(len(links))])
            # An untraced link is stored as -2 - infector, so that one array holds both facts.
            infector.append(np.where(np.concatenate(traced), parents, -2 - parents))
            first.append(int(living[-1]) + 1)
        parent = np.concatenate(infector)
        seen = np.zeros(len(parent), bool)
        found = np.zeros(len(parent), int)
        # Whether a case is in the data can depend on its traced infections, so settle the youngest first.
        for start, members in zip(reversed(first), reversed(infector), strict=True):
            own = slice(start, start + len(members))
            seen[own] = generator.random(len(members)) < self.tracing.kept(int(found[own].max(initial=0)) + 1)[found[own]]
            np.add.at(found, members[(members >= 0) & seen[own]], 1)
        cluster = np.arange(len(parent))
        for start, members in zip(first[1:], infector[1:], strict=True):
            own = np.arange(start, start + len(members))
            linked = (members >= 0) & seen[own] & seen[members]
            cluster[own[linked]] = cluster[members[linked]]
        sizes: Array = np.bincount(np.bincount(cluster[seen])[np.unique(cluster[seen])]) if seen.any() else np.zeros(1, int)
        return sizes

    def _mean(self) -> float:
        chance = self.outbreak.distribution()
        mean = float(chance @ np.arange(len(chance)))
        if mean >= 1:
            raise ValueError(f"each case infects {mean:.2f} others on average, so chains may never end; they need a mean below 1")
        return mean

    def _clusters(self, tracing: Tracing) -> Array:
        """Every recorded cluster is itself a chain, in which each case has only its recorded infections."""
        links = _links(tracing.links, len(self.outbreak.settings))
        found = 1.0  # The chance that a case is in the data, which depends on its infections being so.
        while True:
            chance = self.outbreak.distribution(links * found)
            chance = chance * tracing.kept(len(chance))
            change, found = abs(float(chance.sum()) - found), float(chance.sum())
            if change < 1e-12:
                break
        chance /= found
        mean = float(chance @ np.arange(len(chance)))
        cases = self.outbreak.cases / (1 - self._mean()) * found
        expected: Array = cases * (1 - mean) * chain_sizes(chance)
        return expected


def chain_sizes(infections: Array) -> Array:
    """Return the chance that a chain has 0, 1, 2, ... cases, from the distribution of infections per case.

    If ``G`` generates infections per case, the generating function ``y(z)`` of chain sizes solves ``y = z G(y)``.
    This solves it by Newton's method on a circle and reads the chances off its Fourier transform.
    """
    weights = infections[: np.flatnonzero(infections > np.finfo(float).tiny)[-1] + 1][::-1]
    slopes = np.polyder(weights)
    size = 256
    while size <= MAX_CLUSTER:
        circle = np.exp(-2j * np.pi * np.arange(size // 2 + 1) / size)
        solution = circle.copy()
        for step in range(NEWTON_STEPS):
            error = solution - circle * np.polyval(weights, solution)
            # Substitution first: it always moves toward the solution inside the circle, and Newton may not.
            move = error if step < SUBSTITUTIONS else error / (1 - circle * np.polyval(slopes, solution))
            solution -= move
            if np.abs(move).max() < NEWTON_TOLERANCE:
                break
        sizes: Array = np.clip(np.fft.irfft(solution, size), 0, None)
        # Longer chains wrap around to the start, so stop only when the far half is empty.
        if sizes[size // 2 :].sum() < LOST:
            return sizes
        size *= 2
    raise ValueError(f"chains above {MAX_CLUSTER // 2} cases are too likely; the mean number of infections is too close to 1")

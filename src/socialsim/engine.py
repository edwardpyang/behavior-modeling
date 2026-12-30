"""Ways to draw events from the same world and observation pipeline."""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from socialsim.arrays import Array, Generator
from socialsim.observe import Pipeline, check_strata
from socialsim.world import World

UNRECORDED = -1


@dataclass(frozen=True)
class Draw:
    """One simulated dataset.

    ``truth`` is [S, I, J]. ``recorded`` is [S, I+1, J+1], where the last index means "missing".
    ``events`` has one entry per true event, from engines that track them.
    """

    truth: Array
    recorded: Array
    events: dict[str, Array] | None = None


class Engine(Protocol):
    """Anything that can draw a dataset. Expected counts must equal ``World.expected()``."""

    def draw(self, world: World, pipeline: Pipeline, rng: Generator) -> Draw:
        """Draw true events and their records."""
        ...


@dataclass(frozen=True)
class AggregateEngine:
    """Independent events, drawn as table cells. Cost depends on strata, not on events."""

    def draw(self, world: World, pipeline: Pipeline, rng: Generator) -> Draw:
        """Draw Poisson true counts, then split each cell between its possible records."""
        truth = rng.poisson(world.expected())
        shape = truth.shape[1:]
        kernel = pipeline.kernel(*shape)
        check_strata(kernel, world.n_strata)
        kernel = kernel.reshape(-1, *shape, (shape[0] + 1) * (shape[1] + 1))
        outcomes = np.concatenate([kernel, np.clip(1 - kernel.sum(-1, keepdims=True), 0, 1)], -1)
        outcomes /= outcomes.sum(-1, keepdims=True)
        recorded = np.zeros((world.n_strata, kernel.shape[-1]), int)
        for actor, target in np.ndindex(*shape):
            recorded += rng.multinomial(truth[:, actor, target], outcomes[:, actor, target])[:, :-1]
        return Draw(truth, recorded.reshape(-1, shape[0] + 1, shape[1] + 1))


@dataclass(frozen=True)
class AgentEngine:
    """People who persist across the strata of a zone and can appear in several events.

    ``agents_per_group``: people per group and zone, on the persistent side.
    ``concentration``: gamma shape for how unevenly events fall on people. Small values mean a few people
    account for most events; infinity means everyone is alike.
    ``habit``: chance that an event's other party follows the person's fixed habit, not a fresh draw.
    ``persistent``: which side has persistent people.

    Habits differ between people and not between groups, so they never create a true group-level
    association. Expected counts match ``AggregateEngine`` for every setting. With ``habit=0`` the whole
    distribution of the counts matches too, however few people account for the events.
    """

    agents_per_group: int = 200
    concentration: float = np.inf
    habit: float = 0.0
    persistent: Literal["actor", "target"] = "actor"

    def __post_init__(self) -> None:
        if self.agents_per_group < 1 or self.concentration <= 0 or not 0 <= self.habit <= 1:
            raise ValueError("need agents_per_group >= 1, concentration > 0 and 0 <= habit <= 1")
        if self.persistent not in ("actor", "target"):
            raise ValueError("persistent must be 'actor' or 'target'")

    def draw(self, world: World, pipeline: Pipeline, rng: Generator) -> Draw:
        """Draw events one by one, assign each to a person, and observe each one."""
        rates = world.expected()
        n_actors, n_targets = rates.shape[1:]
        if self.persistent == "target":
            rates = rates.transpose(0, 2, 1)
        counts = rng.poisson(rates.sum(2))
        stratum, own = (np.repeat(index.ravel(), counts.ravel()) for index in np.indices(counts.shape))

        _, zone = np.unique(world.zones, return_inverse=True)
        person = self._assign_people(zone[stratum] * rates.shape[1] + own, (int(zone.max()) + 1) * rates.shape[1], rng)
        other = self._other_party(rates, stratum, own, person, rng)
        actor, target = (own, other) if self.persistent == "actor" else (other, own)

        cells = (n_actors + 1) * (n_targets + 1)
        kernel = pipeline.kernel(n_actors, n_targets)
        check_strata(kernel, world.n_strata)
        cumulative = np.cumsum(kernel.reshape(-1, n_actors, n_targets, cells), -1)
        place = stratum if len(kernel) > 1 else np.zeros_like(stratum)
        outcome = (rng.random(stratum.size)[:, None] >= cumulative[place, actor, target]).sum(1)
        kept = outcome < cells
        recorded = np.bincount(stratum[kept] * cells + outcome[kept], minlength=world.n_strata * cells)
        truth = np.bincount((stratum * n_actors + actor) * n_targets + target, minlength=world.n_strata * n_actors * n_targets)
        return Draw(
            truth.reshape(-1, n_actors, n_targets),
            recorded.reshape(-1, n_actors + 1, n_targets + 1),
            {"stratum": stratum, "person": person, "actor": actor, "target": target, "record": np.where(kept, outcome, UNRECORDED)},
        )

    def _assign_people(self, pool: Array, pools: int, rng: Generator) -> Array:
        """Choose a person for each event from its zone-and-group pool, by propensity."""
        people = self.agents_per_group
        weights = np.ones((pools, people))
        if np.isfinite(self.concentration):
            weights = rng.gamma(self.concentration, size=weights.shape) + np.finfo(float).tiny
        cumulative = np.cumsum(weights, 1)
        cumulative = cumulative / cumulative[:, -1:] + np.arange(pools)[:, None]
        chosen = np.searchsorted(cumulative.ravel(), pool + rng.random(pool.size), side="right")
        return np.clip(chosen, pool * people, pool * people + people - 1)

    def _other_party(self, rates: Array, stratum: Array, own: Array, person: Array, rng: Generator) -> Array:
        """Choose the other party's group by inverse CDF.

        A habit reuses the person's own uniform draw. Each event's marginal distribution is therefore
        exactly the world's, whatever the habit is.
        """
        habits = rng.random(int(person.max(initial=0)) + 1)
        follows = rng.random(person.size) < self.habit
        uniform = np.where(follows, habits[person], rng.random(person.size))
        cumulative = np.cumsum(rates, 2)
        total = cumulative[..., -1:]
        cumulative = cumulative / np.where(total > 0, total, 1)
        return np.minimum((uniform[:, None] >= cumulative[stratum, own]).sum(1), rates.shape[2] - 1)

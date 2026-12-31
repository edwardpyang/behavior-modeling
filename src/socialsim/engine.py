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

    ``agents_per_group``: people per group and zone, on the persistent side. The same number in every group
    means that people in a group with more events have more events each.
    ``events_per_person``: average events per person, the same in every group and zone. When given, it sets
    the number of people instead of ``agents_per_group``. Use it when a group's size should not decide how
    often its people repeat. People can have no events, so the average among those who appear is higher.
    ``concentration``: gamma shape for how unevenly events fall on people. Small values mean a few people
    account for most events; infinity means everyone is alike.
    ``habit``: chance that an event's other party follows the person's fixed habit, not a fresh draw. A habit is
    a fixed liking for each group on the other side. It meets the exposure of each stratum, so the same person
    can favor different groups in different strata.
    ``persistent``: which side has persistent people.

    Habits differ between people and not between groups, so they never create a true group-level
    association. Expected counts match ``AggregateEngine`` for every setting. With ``habit=0`` the whole
    distribution of the counts matches too, however few people account for the events.
    """

    agents_per_group: int = 200
    concentration: float = np.inf
    habit: float = 0.0
    persistent: Literal["actor", "target"] = "actor"
    events_per_person: float | None = None

    def __post_init__(self) -> None:
        if self.agents_per_group < 1 or self.concentration <= 0 or not 0 <= self.habit <= 1:
            raise ValueError("need agents_per_group >= 1, concentration > 0 and 0 <= habit <= 1")
        if self.persistent not in ("actor", "target"):
            raise ValueError("persistent must be 'actor' or 'target'")
        if self.events_per_person is not None and not 0 < self.events_per_person < np.inf:
            raise ValueError("events_per_person must be positive and finite")

    def draw(self, world: World, pipeline: Pipeline, rng: Generator) -> Draw:
        """Draw events one by one, assign each to a person, and observe each one."""
        rates = world.expected()
        n_actors, n_targets = rates.shape[1:]
        if self.persistent == "target":
            rates = rates.transpose(0, 2, 1)
        counts = rng.poisson(rates.sum(2))
        stratum, own = (np.repeat(index.ravel(), counts.ravel()) for index in np.indices(counts.shape))

        _, zone = np.unique(world.zones, return_inverse=True)
        person = self._assign_people(zone[stratum] * rates.shape[1] + own, self._pool_sizes(rates.sum(2), zone), rng)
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

    def _pool_sizes(self, events: Array, zone: Array) -> Array:
        """Return the number of people in each zone-and-group pool, given expected events [S, group]."""
        pools = np.zeros((int(zone.max()) + 1, events.shape[1]))
        if self.events_per_person is None:
            return np.full(pools.size, self.agents_per_group)
        np.add.at(pools, zone, events)
        sizes: Array = np.maximum(np.rint(pools.ravel() / self.events_per_person), 1).astype(int)
        return sizes

    def _assign_people(self, pool: Array, sizes: Array, rng: Generator) -> Array:
        """Choose a person for each event from its zone-and-group pool, by propensity."""
        first = np.r_[0, np.cumsum(sizes)]
        weights = np.ones(first[-1])
        if np.isfinite(self.concentration):
            weights = rng.gamma(self.concentration, size=weights.size) + np.finfo(float).tiny
        running = [np.cumsum(weights[start:end]) for start, end in zip(first, first[1:], strict=False)]
        cumulative = np.concatenate([part / part[-1] + index for index, part in enumerate(running)])
        chosen = np.searchsorted(cumulative, pool + rng.random(pool.size), side="right")
        person: Array = np.clip(chosen, first[pool], first[pool + 1] - 1)
        return person

    def _other_party(self, rates: Array, stratum: Array, own: Array, person: Array, rng: Generator) -> Array:
        """Choose the other party's group for each event.

        A fresh draw follows the event's own rates. A habit is a fixed liking for each group, one Gumbel draw per
        person and group, and picks the group with the largest log rate plus liking. That choice also follows the
        event's own rates exactly, and no step depends on the order of the groups.
        """
        cumulative = np.cumsum(rates, 2)
        total = cumulative[..., -1:]
        cumulative = cumulative / np.where(total > 0, total, 1)
        other: Array = np.minimum((rng.random(person.size)[:, None] >= cumulative[stratum, own]).sum(1), rates.shape[2] - 1)

        follows = np.flatnonzero(rng.random(person.size) < self.habit)
        people, index = np.unique(person[follows], return_inverse=True)
        liking = rng.gumbel(size=(people.size, rates.shape[2]))
        log_rates = np.log(rates, out=np.full_like(rates, -np.inf), where=rates > 0)
        other[follows] = (log_rates[stratum[follows], own[follows]] + liking[index]).argmax(1)
        return other

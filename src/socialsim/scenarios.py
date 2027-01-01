"""Draw many outbreaks for each of several choices, and measure them."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from socialsim import rng
from socialsim.arrays import Array
from socialsim.epidemic import NEVER, Epidemic, EpidemicDraw
from socialsim.repeat import repeat


def share_infected(draw: EpidemicDraw) -> float:
    """Return the share of people who were infected, first cases included."""
    return float((draw.infected != NEVER).mean())


@dataclass(frozen=True)
class _Scenarios:
    """Work for one repetition: one outbreak for each choice."""

    epidemics: Mapping[str, Epidemic]
    measure: Callable[[EpidemicDraw], float]
    seed: int

    def __call__(self, number: int) -> list[float]:
        return [self.measure(epidemic.draw(rng.stream(self.seed, number, "draw", name))) for name, epidemic in self.epidemics.items()]


def run_outbreaks(
    epidemics: Mapping[str, Epidemic],
    measure: Callable[[EpidemicDraw], float] = share_infected,
    repetitions: int = 200,
    *,
    seed: int = 0,
    workers: int = 1,
) -> dict[str, Array]:
    """Draw outbreaks for each choice and return what ``measure`` finds in each one, [repetitions], by name.

    Results do not depend on ``workers``, nor on the other choices. Each worker holds its own copy of the people. With more
    than one worker, ``measure`` must be an importable function or a ``functools.partial`` of one, and not a lambda.

    An outbreak without an answer, such as one that never reaches a size, gives what ``measure`` returns for it. Count those
    and do not leave them out silently.
    """
    found = np.array(repeat(_Scenarios(epidemics, measure, seed), repetitions, workers), float).reshape(repetitions, len(epidemics))
    return dict(zip(epidemics, found.T, strict=True))

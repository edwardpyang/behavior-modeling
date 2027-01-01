"""What two online surveys can say about how many people a wave infected, whatever the truth.

The totals are published, from Sichuan in December 2022 and January 2023. The limits on what they leave open are made up.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Survey:
    """What people answered, as shares of everyone who did.

    ``positive``: had tested positive by then. ``symptoms``: had symptoms and had not been tested.
    """

    name: str
    positive: float
    symptoms: float

    def __post_init__(self) -> None:
        """Refuse impossible shares."""
        if not (0 <= self.positive <= 1 and 0 <= self.symptoms <= 1 - self.positive + 1e-12):
            raise ValueError("positive and symptoms must be shares of the same people")


@dataclass(frozen=True)
class Limits:
    """How far each thing that nobody measured may go.

    ``answering``: infected people are at most this many times as likely to answer as others, or others as they are. It
    may differ between surveys. ``noticed``: lowest share with symptoms among infected people who answer and had no
    positive test. ``elsewhere``: highest share with symptoms among people who answer and were not infected. Everyone with
    a positive test was infected.
    """

    answering: float = 2.0
    noticed: float = 0.7
    elsewhere: float = 0.3

    def __post_init__(self) -> None:
        """Refuse limits that allow nothing, or for which symptoms say nothing."""
        if not (self.answering >= 1 and 0 <= self.elsewhere < self.noticed <= 1):
            raise ValueError("answering must be at least 1, and elsewhere below noticed")


# Second round up to December 25 at noon: 100,679 of 158,506 had tested positive, and "about 28%" had symptoms and no test.
# https://www.jiemian.com/article/8649845.html
SECOND = Survey("second, December 24 to 25", 100_679 / 158_506, 0.28)
# Third round, January 6 to 12: 79,206 and 23,439 of 138,073. https://pmc.ncbi.nlm.nih.gov/articles/PMC10709916/
THIRD = Survey("third, January 6 to 12", 79_206 / 138_073, 23_439 / 138_073)


def infected_answers(survey: Survey, limits: Limits) -> tuple[float, float]:
    """Return the lowest and highest share infected among those who answered.

    If a share ``a`` was infected, ``symptoms = (a - positive) * noticed + (1 - a) * elsewhere``. This gives ``a`` for each
    pair of values. As either value changes, ``a`` only rises or only falls, so the corners hold the extremes. Values that
    would put ``a`` below ``positive`` or above 1 are impossible.
    """
    found = [
        (survey.symptoms + survey.positive * noticed - elsewhere) / (noticed - elsewhere)
        for noticed, elsewhere in product((limits.noticed, 1.0), (0.0, limits.elsewhere))
    ]
    return max(min(found), survey.positive), min(max(found), 1.0)


def _odds(share: float) -> float:
    return share / (1 - share) if share < 1 else np.inf


def _share(odds: float) -> float:
    return odds / (1 + odds) if np.isfinite(odds) else 1.0


def least_difference(surveys: Sequence[Survey], limits: Limits) -> float:
    """Return the lowest ``answering`` for which the surveys, in order of time, can all be right. That of ``limits`` is not used.

    Odds of infection among those who answer are ``answering`` times those among everyone. People who were infected stay
    so, and an earlier survey cannot have a higher true share than a later one.
    """
    ranges = [infected_answers(survey, limits) for survey in surveys]
    pairs = [_odds(ranges[early][0]) / _odds(ranges[late][1]) for late in range(len(ranges)) for early in range(late)]
    return float(max([1.0, *pairs]) ** 0.5)


def true_share(surveys: Sequence[Survey], limits: Limits) -> tuple[float, float]:
    """Return the lowest and highest share of everyone infected by the last survey. Both are NaN if nothing fits."""
    if limits.answering < least_difference(surveys, limits):
        return np.nan, np.nan
    ranges = [infected_answers(survey, limits) for survey in surveys]
    low = max(_odds(lowest) for lowest, _ in ranges) / limits.answering
    return _share(low), _share(_odds(ranges[-1][1]) * limits.answering)


def main() -> None:
    """Print the tables of the report."""
    both, plain = (SECOND, THIRD), Limits(noticed=1, elsewhere=0)
    print("Totals are published. The limits are MADE UP. Nothing here is an estimate for Sichuan.\n")
    print(f"{'Infected among those who answered':36s} {'tested':>8s} {'or symptoms':>12s} {'possible':>12s}")
    for survey in both:
        counted = survey.positive + survey.symptoms
        print(f"  {survey.name:34s} {survey.positive:8.1%} {counted:12.1%} {_range(infected_answers(survey, Limits())):>12s}")
    print(f"\n{'Infected among everyone by January':36s} {'third only':>12s} {'both':>12s}")
    for times in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
        alone, joint = (_range(true_share(surveys, Limits(times))) for surveys in ((THIRD,), both))
        print(f"  {f'up to {times:g} times as likely to answer':34s} {alone:>12s} {joint:>12s}")
    print(f"\n{'Both surveys, up to 2 times':48s} {'range':>12s} {'least times':>12s}")
    for name, limits in {
        "as above": Limits(),
        "at least 90% of untested infected had symptoms": Limits(noticed=0.9),
        "at most 10% of others had symptoms": Limits(elsewhere=0.1),
        "both of these": Limits(noticed=0.9, elsewhere=0.1),
        "up to 50% of others had symptoms": Limits(elsewhere=0.5),
        "symptoms always and only from an infection": plain,
    }.items():
        print(f"  {name:46s} {_range(true_share(both, limits)):>12s} {least_difference(both, limits):12.2f}")
    other = Survey("28% of those without a positive test", SECOND.positive, 0.28 * (1 - SECOND.positive))
    print(f"\nIf the 28% were of people without a positive test: {other.positive + other.symptoms:.1%} tested or symptoms,")
    print(f"range {_range(true_share((other, THIRD), Limits()))}, least times {least_difference((other, THIRD), Limits()):.2f}")


def _range(shares: tuple[float, float]) -> str:
    return "nothing fits" if np.isnan(shares[0]) else f"{shares[0]:.0%} to {shares[1]:.0%}"


if __name__ == "__main__":
    main()

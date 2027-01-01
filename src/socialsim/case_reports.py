"""What daily case counts show of an epidemic, when reports are few, late or not all in yet."""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike

from socialsim.arrays import Array, Generator, Settings
from socialsim.epidemic import NEVER, Epidemic
from socialsim.world import Groups

CASE_DAYS = "cases by day"


class Dated(StrEnum):
    """The day under which a case is counted."""

    REPORT = "report"
    SYMPTOMS = "symptoms"


@dataclass(frozen=True)
class Reports(Settings):
    """How cases become daily counts.

    ``delay``: chance that a report comes 0, 1, 2, ... days after the day of symptoms.
    ``share``: chance that a case is reported, for all days or by day of report, [D].
    ``dated``: whether a case counts on the day of its report or on the day of its symptoms.
    ``until``: the records are read at the end of the day on which this many cases have been reported. Later reports are
    not in them, so the last days by day of symptoms are incomplete. Default: at the
    end, as for an outbreak that never has so many.
    """

    share: ArrayLike = 1.0
    delay: ArrayLike = (1.0,)
    dated: Dated = Dated.REPORT
    until: int | None = None

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        super().__post_init__()
        share, delay = np.asarray(self.share, float), np.asarray(self.delay, float)
        if share.ndim > 1 or not share.size or not np.all((share >= 0) & (share <= 1)):
            raise ValueError("share must lie in [0, 1], for all days or for each day of report")
        if delay.ndim != 1 or not delay.size or not np.all(delay >= 0) or not np.isclose(delay.sum(), 1):
            raise ValueError("delay must be chances that add up to 1")
        if self.until is not None and self.until < 1:
            raise ValueError("until must be at least 1")
        object.__setattr__(self, "dated", Dated(self.dated))

    def by_day(self, days: int) -> Array:
        """Return the chance of being reported for each day of report, [D]."""
        share = np.asarray(self.share, float)
        if share.shape not in ((), (days,)):
            raise ValueError(f"share needs one value, or one for each of {days} days: got shape {share.shape}")
        return np.broadcast_to(share, (days,))

    def records(self, table: Array) -> Array:
        """Return daily counts, [D], from cases by day of symptoms and day of report, [D, D]. NaN marks days not reached yet."""
        by_report = table.sum(0).cumsum()
        read = len(table) - 1
        if self.until is not None and by_report[-1] >= self.until - 1e-9:
            read = int(np.argmax(by_report >= self.until - 1e-9))
        counts = table[:, : read + 1].sum(0 if self.dated is Dated.REPORT else 1).astype(float)
        found = np.full(len(table), np.nan)
        found[: read + 1] = counts[: read + 1]
        return found


@dataclass(frozen=True)
class EpidemicCell:
    """One condition for an experiment: an epidemic, and the daily counts of its cases.

    The truth is ``Epidemic.early``: how many people a typical case infects on each day. Questions about growth get
    their true value from it.

    ``recorded`` gives the expected counts of an outbreak that starts with typical cases and **never runs out of people**.
    What differs between it and the truth is therefore due to reporting alone. Estimates from draws can differ further,
    because people run out, because outbreaks vary, and because those that die out give no estimate. If people differ,
    counts also differ because the first cases are drawn from everyone and typical cases are more active.
    """

    epidemic: Epidemic
    reports: Reports = field(default_factory=Reports)

    @property
    def groups(self) -> Groups:
        """What the records count, and the days."""
        return Groups((CASE_DAYS,), tuple(str(day) for day in range(self._days)))

    @property
    def _days(self) -> int:
        return len(self.epidemic.network.present)

    def truth(self) -> Array:
        """Return how many people a typical case infects before and after symptoms, by day since its infection, [2, A]."""
        return self.epidemic.early()

    def recorded(self) -> Array:
        """Return expected counts by day, [D], while nobody runs out of people to infect.

        This needs contacts that stay the same, and no arrivals. The first cases count as typical ones, so chosen
        first cases who meet more people than that lead to more reports than this.
        """
        if self.epidemic.arrivals is not None or (self.epidemic.contacts is not None and np.ptp(self.epidemic.contacts)):
            raise ValueError("expected reports are not known if contacts change or people arrive; draw the epidemic instead")
        days, infects = self._days, self.epidemic.early().sum(0)
        cases = np.zeros(days)
        cases[0] = self.epidemic.starting
        for day in range(1, days):
            back = min(day, len(infects))
            cases[day] = cases[day - back : day] @ infects[:back][::-1]
        symptoms = np.convolve(cases, self.epidemic.course.incubation())[:days]
        table = np.zeros((days, days))
        for wait, chance in enumerate(np.asarray(self.reports.delay, float)[:days]):
            start = np.arange(days - wait)
            table[start, start + wait] = symptoms[: days - wait] * chance
        return self.reports.records(table * self.reports.by_day(days))

    def draw(self, generator: Generator) -> Array:
        """Return counts by day, [D], from one random epidemic."""
        days, delay = self._days, np.asarray(self.reports.delay, float)
        symptoms = self.epidemic.draw(generator).symptoms
        symptoms = symptoms[symptoms != NEVER]
        report = symptoms + generator.choice(len(delay), len(symptoms), p=delay / delay.sum())
        luck = generator.random(len(symptoms))
        # The records end with the epidemic's last day.
        seen = report < days
        seen[seen] = luck[seen] < self.reports.by_day(days)[report[seen]]
        table = np.zeros((days, days), int)
        np.add.at(table, (symptoms[seen], report[seen]), 1)
        return self.reports.records(table)

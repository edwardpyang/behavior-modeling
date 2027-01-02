"""Simulated players who act like the real ones in everything but persuasion, unless told otherwise.

They file clues, keep or reject them, withdraw them, and change their minds. How often they do each follows the records. What
they like can drift during a game, together with others.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from games import LENGTH, Record, Seats, cases, shown_by
from persuade import DELAY, LIKED, Answers, answer, delay_of, delays
from repeats import CLOCK, SHOWINGS, SINCE, Fit, fit
from scipy import stats
from scipy.special import expit, logit

from socialsim.arrays import Array

BEATS = 10  # Seconds between changes of a drift.
PULL = 8.0  # How much more private opinion it takes if one more clue in every one is filed.
MEMORY = 120.0  # Seconds after which a drift has lost about two thirds of its level.
ROUGH = 1e-3  # Precision of speeds while tuning, the same for real and simulated games.
KINDS = 2  # Clues that a person began with, and those that they kept later.


class Habits(NamedTuple):
    """Counts and minutes of what people do with a clue, by how well they like it and by delay.

    ``back``: taking back a rejected clue, while no other neighbor has shown it since, [2, LIKED, DELAY]. ``leave``:
    withdrawing a clue, by kind, [2, KINDS, LIKED, DELAY]. ``return_``: showing one again after withdrawing it, [2, DELAY].
    ``kept`` and ``filed``: clues that were filed in each minute, [CLOCK].
    """

    back: Array
    leave: Array
    return_: Array
    kept: Array
    filed: Array


class Drift(NamedTuple):
    """Tastes that change during a game. ``size`` is the standard deviation, in log odds.

    ``shared`` by the whole game, or else by each person and their neighbors, so that two neighbors drift half together.
    """

    size: float
    shared: bool


class Player(NamedTuple):
    """How people act. Rates are per minute, and multiply: one by delay, and one by how well a clue is liked.

    ``level``, [1 + CLOCK]: log odds of keeping a clue, for one that was there from the start, and by minute. ``effect``: what a
    second and a third neighbor add. ``ratio``: how much oftener people take back a clue after another neighbor shows it.
    ``private``: the variance of how fast one person files one clue for reasons of their own, against an average of 1.
    """

    looks: Fit
    variances: tuple[float, float]
    alike: tuple[float, float]
    level: Array
    back: tuple[Array, Array]
    leave: tuple[Array, Array]
    return_: Array
    effect: tuple[float, float] = (0.0, 0.0)
    ratio: float = 1.0
    drift: Drift = Drift(0.0, True)
    private: float = 0.5


def habits(places: Seats, record: Record, found: Answers) -> Habits:
    """Count what people did with each clue."""
    shown = np.where(record.on <= LENGTH, record.on, np.inf)

    def count(rows: Array, origin: Array, end: Array, happened: Array) -> Array:
        part, size = found.liked[rows], (LIKED, DELAY.size - 1)
        events, minutes = np.zeros(size), np.zeros(size)
        np.add.at(minutes, part, delays(origin, end, origin))
        np.add.at(events, (part[happened], delay_of(end, origin)[happened]), 1)
        return np.array([events, minutes])

    no = found.asked & np.isfinite(record.decided) & ~record.kept
    near = shown_by(places.neighbors, shown[..., 0])
    rejected, back = record.decided[no], record.back[no]
    again = np.where(near[no] > rejected[:, None], near[no], np.inf).min(1)
    backs = count(no, rejected, np.minimum(np.minimum(back, again), LENGTH), back <= np.minimum(again, LENGTH))
    leaves = []
    for kind in range(KINDS):
        rows = np.isfinite(shown[..., 0]) & (places.begins if kind == 0 else ~places.begins)
        gone = record.off[..., 0][rows]
        leaves.append(count(rows, shown[..., 0][rows], np.minimum(gone, LENGTH), gone <= LENGTH))
    rows = record.off[..., 0] <= LENGTH
    gone, later = record.off[..., 0][rows], shown[..., 1][rows] if shown.shape[3] > 1 else np.full(rows.sum(), np.inf)
    returns = count(rows, gone, np.minimum(later, LENGTH), later <= LENGTH).sum(1)
    filed = found.asked & np.isfinite(record.decided)
    minute = np.minimum(record.decided[filed] // 60, CLOCK.size - 2).astype(int)
    kept, every = (np.bincount(minute[which], minlength=CLOCK.size - 1).astype(float) for which in (record.kept[filed], np.ones(minute.size, bool)))
    return Habits(backs, np.stack(leaves, axis=1), returns, kept, every)


def _split(table: Array) -> tuple[Array, Array]:
    """Split rates into one factor by delay and one by how well a clue is liked, [..., LIKED, DELAY]. The latter is 1 on average."""
    events, minutes = table + np.array([0.05, 0.0]).reshape(2, *[1] * (table.ndim - 1))
    part = np.ones(events.shape[:-1])
    delay = np.zeros((*events.shape[:-2], events.shape[-1]))
    for _ in range(50):
        delay = events.sum(-2) / np.maximum((minutes * part[..., None]).sum(-2), 1e-9)
        part = events.sum(-1) / np.maximum((minutes * delay[..., None, :]).sum(-1), 1e-9)
        part = part / part.mean(-1, keepdims=True)
    return delay, part


class Portrait(NamedTuple):
    """Everything by which simulated players are compared with real ones."""

    looks: Fit
    found: Answers
    habits: Habits
    alike: tuple[float, float]


def portray(places: Seats, record: Record) -> Portrait:
    """Describe what people did in real or simulated games."""
    found = answer(places, record)
    looks = fit(cases(places, record, filing=True), withdrawn=True, tolerance=ROUGH)
    speed_person, speed_clue = np.ones(found.keeps.person.size), np.ones(found.keeps.clue.size)
    game, person, clue = np.nonzero(found.asked)
    _, size, clues = found.asked.shape
    speed_person[np.unique(game * size + person)], speed_clue[np.unique(game * clues + clue)] = looks.person, looks.clue
    alike = [
        float(np.corrcoef(np.log(one), other.ravel())[0, 1]) for one, other in ((speed_person, found.keeps.person), (speed_clue, found.keeps.clue))
    ]
    return Portrait(looks, found, habits(places, record, found), (alike[0], alike[1]))


def like(seen: Portrait) -> Player:
    """Return players with the rates that the records show. ``tune`` corrects what the estimates get wrong."""
    return Player(
        seen.looks,
        seen.found.keeps.variances,
        seen.alike,
        seen.found.keeps.slope[2:],
        _split(seen.habits.back),
        _split(seen.habits.leave),
        (seen.habits.return_[0] + 0.05) / np.maximum(seen.habits.return_[1], 1e-9),
    )


def _tastes(places: Seats, drift: Drift, generator: np.random.Generator) -> Array | None:
    """Return the drift of each pair of a person and a clue, [games, size, clues, beats], or None if there is none."""
    if not drift.size:
        return None
    games, size, clues = places.begins.shape
    beats = int(LENGTH) // BEATS
    keep = np.exp(-BEATS / MEMORY)
    noise = generator.standard_normal((games, 1 if drift.shared else size, clues, beats), dtype=np.float32)
    for beat in range(1, beats):
        noise[..., beat] = keep * noise[..., beat - 1] + (1 - keep**2) ** 0.5 * noise[..., beat]
    if drift.shared:
        return np.broadcast_to(drift.size * noise, (games, size, clues, beats))
    near = noise[np.arange(games)[:, None, None], places.neighbors].sum(2)
    drifting: Array = drift.size * (noise + near) / 2  # Four equal parts, so the variance stays.
    return drifting


def play(places: Seats, player: Player, generator: np.random.Generator) -> Record:
    """Play the games once more, second by second. What someone does can be seen by others from the next second on."""
    shape = games, size, clues = places.begins.shape
    cells = games * size * clues
    speed, likes = np.ones((1, 1, 1)), np.zeros((1, 1, 1))
    for spread, variance, alike, each in (
        (player.looks.eager, player.variances[0], player.alike[0], (games, size, 1)),
        (player.looks.appeal, player.variances[1], player.alike[1], (games, 1, clues)),
    ):
        common, own = generator.standard_normal((2, *each))
        speed = speed * stats.gamma.ppf(stats.norm.cdf(common), spread, scale=1 / spread)
        likes = likes + variance**0.5 * (alike * common + (1 - alike**2) ** 0.5 * own)
    if player.private:
        speed = speed * generator.gamma(1 / player.private, player.private, shape)
    speed, likes = speed.ravel(), likes.ravel()
    part = np.searchsorted(np.quantile(likes, np.arange(1, LIKED) / LIKED), likes)
    drifts = _tastes(places, player.drift, generator)
    tastes = None if drifts is None else drifts.reshape(cells, -1)
    begins = places.begins.ravel()
    near = places.neighbors + size * np.arange(games)[:, None, None]  # Seats, counted through all games.
    viewers = (near[..., None] * clues + np.arange(clues)[:, None, None, None].swapaxes(0, 3)).swapaxes(2, 3).reshape(cells, SHOWINGS)
    decided, back, kept = np.full(cells, np.inf), np.full(cells, np.inf), np.zeros(cells, bool)
    shows, once, count, before = np.zeros(cells, bool), np.zeros(cells, bool), np.zeros(cells, int), np.zeros(cells, int)
    since, from_start = np.zeros(cells), np.zeros(cells, bool)  # When it was last shown, rejected or withdrawn.
    whole = np.arange(int(LENGTH)) + 0.5
    fades = player.looks.fades[:, np.clip(np.searchsorted(SINCE, whole) - 1, 0, SINCE.size - 2)]
    wait = np.clip(np.searchsorted(DELAY, whole) - 1, 0, DELAY.size - 2)
    log: tuple[list[Array], list[Array]] = ([], [])  # Cells and seconds of each beginning, and of each end.
    ends: tuple[list[Array], list[Array]] = ([], [])
    # Showings that can still act: to whom, by whom, since when, and with what worth.
    acts = [np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(0)]

    def begin(cell: Array, moment: Array, second: int) -> None:
        """Show clues to neighbors."""
        log[0].append(cell)
        log[1].append(moment)
        shows[cell], since[cell] = True, moment
        new = cell[~once[cell]]
        once[new] = True
        seen, by = viewers[new].ravel(), np.repeat(new, SHOWINGS)
        # Two neighbors who show a clue in the same second come one after the other.
        order = np.argsort(seen, kind="stable")
        seen, by = seen[order], by[order]
        turn = count[seen] + np.arange(seen.size) - np.searchsorted(seen, seen)
        np.add.at(count, seen, 1)
        open_ = ~begins[seen] & np.isinf(decided[seen])
        rows = (seen[open_], by[open_], np.full(open_.sum(), second), player.looks.worth[turn[open_]])
        for place, extra in enumerate(rows):
            acts[place] = np.r_[acts[place], extra]

    def happens(rate: Array) -> Array:
        chance: Array = generator.random(rate.size) < -np.expm1(-rate / 60)
        return chance

    def taste(cell: Array, second: int) -> Array | float:
        return 0.0 if tastes is None else tastes[cell, second // BEATS]

    first = np.flatnonzero(begins)
    begin(first, np.zeros(first.size), 0)
    from_start[viewers[first].ravel()] = True
    for second in range(int(LENGTH)):
        going = np.isinf(decided[acts[0]])
        if not going.all():
            acts = [column[going] for column in acts]
        to, by, start, worth = acts
        rate = worth * speed[to] * fades[(start > 0).astype(int), second - start] * player.looks.clock[second // 60]
        filed = np.unique(to[happens(rate * shows[by])])
        odds = likes[filed] + player.level[1 + second // 60] + player.level[0] * from_start[filed] + taste(filed, second)
        odds = odds + player.effect[0] * (count[filed] >= 2) + player.effect[1] * (count[filed] >= 3)
        yes = generator.random(filed.size) < expit(odds)

        no = np.flatnonzero(np.isfinite(decided) & ~kept & np.isinf(back))
        delay, by_part = player.back
        rate = delay[wait[(second - since[no]).astype(int)]] * by_part[part[no]] * np.exp(taste(no, second))
        returned = no[happens(rate * np.where(count[no] > before[no], player.ratio, 1))]

        on = np.flatnonzero(shows)
        kind = np.where(begins[on], 0, 1)
        delays_, parts = player.leave
        rate = delays_[kind, wait[(second - since[on]).astype(int)]] * parts[kind, part[on]] * np.exp(-np.asarray(taste(on, second)))
        left = on[happens(rate)]

        gone = np.flatnonzero(once & ~shows)
        again = gone[happens(player.return_[wait[(second - since[gone]).astype(int)]])]

        moment = second + generator.random(filed.size)
        decided[filed], kept[filed] = moment, yes
        since[filed], before[filed] = moment, count[filed]
        leaving = second + generator.random(left.size)
        shows[left], since[left] = False, leaving
        ends[0].append(left)
        ends[1].append(leaving)
        back[returned] = second + generator.random(returned.size)
        new = np.r_[filed[yes], returned, again]
        if new.size:
            begin(new, np.r_[moment[yes], back[returned], second + generator.random(again.size)], second + 1)

    def table(cell: Array, moment: Array, width: int) -> Array:
        """Put the seconds of each cell in order, [games, size, clues, width]."""
        order = np.lexsort((moment, cell))
        cell, moment = cell[order], moment[order]
        found = np.full((cells, width), np.inf)
        found[cell, np.arange(cell.size) - np.searchsorted(cell, cell)] = moment
        return found.reshape(*shape, width)

    cell, moment = np.concatenate(log[0]), np.concatenate(log[1])
    width = int(np.bincount(cell).max())
    return Record(
        table(cell, moment, width),
        table(np.concatenate(ends[0]), np.concatenate(ends[1]), width),
        decided.reshape(shape),
        kept.reshape(shape),
        back.reshape(shape),
    )


def tune(places: Seats, real: Portrait, player: Player, generators: Callable[[int], np.random.Generator], rounds: int = 8, sets: int = 3) -> Player:
    """Change players until simulated games look like the real ones, by everything in a ``Portrait``.

    All of it is what the analysis finds, in real and in simulated games alike. So it does not matter that it sorts clues by how
    well liked they *seem*, and the players by how well they truly like them.
    """
    for number in range(rounds):
        seen = [portray(places, play(places, player, generators(number * sets + copy))) for copy in range(sets)]
        player = _closer(player, real, seen)
    return player


def _closer(player: Player, real: Portrait, seen: list[Portrait]) -> Player:
    """Move players by what simulated games get wrong."""

    def factor(want: Array, got: Array) -> Array:
        return np.clip(want / np.maximum(got, 1e-6), 0.5, 2)

    def average(name: str) -> Array:
        found: Array = np.mean([getattr(one.looks, name) for one in seen], axis=0)
        return found

    looks = Fit(
        player.looks.worth * factor(real.looks.worth, average("worth")),
        player.looks.fades * factor(real.looks.fades, average("fades")),
        player.looks.clock * factor(real.looks.clock, average("clock")),
        float(player.looks.eager * factor(np.asarray(real.looks.eager), average("eager"))),
        float(player.looks.appeal * factor(np.asarray(real.looks.appeal), average("appeal"))),
        player.looks.person,
        player.looks.clue,
        0,
    )
    variances = np.array(player.variances) * factor(
        np.array(real.found.keeps.variances), np.mean([one.found.keeps.variances for one in seen], axis=0)
    )
    alike = np.clip(np.array(player.alike) + np.array(real.alike) - np.mean([one.alike for one in seen], axis=0), -0.95, 0.95)
    habit = Habits(*(np.sum(part, axis=0) for part in zip(*(one.habits for one in seen), strict=True)))
    share = logit(real.habits.kept / real.habits.filed) - logit(habit.kept / habit.filed)
    start = real.found.keeps.slope[2] - np.mean([one.found.keeps.slope[2] for one in seen])
    rates: list[tuple[Array, Array]] = []
    for name, mine in (("back", player.back), ("leave", player.leave)):
        want, got = _split(getattr(real.habits, name)), _split(getattr(habit, name))
        rates.append((mine[0] * factor(want[0], got[0]), mine[1] * factor(want[1], got[1])))
    filed = np.mean([one.habits.filed.sum() / one.found.asked.sum() for one in seen]) - real.habits.filed.sum() / real.found.asked.sum()
    again = [(one.return_[0] + 0.05) / np.maximum(one.return_[1], 1e-9) for one in (real.habits, habit)]
    return player._replace(
        looks=looks,
        variances=(float(variances[0]), float(variances[1])),
        alike=(float(alike[0]), float(alike[1])),
        level=player.level + np.r_[start, share],
        back=rates[0],
        leave=rates[1],
        return_=player.return_ * factor(*again),
        private=float(np.clip(player.private + PULL * filed, 0, 5)),
    )

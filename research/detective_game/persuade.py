"""Do people follow more neighbors who show a clue? What the records, real or simulated, say about it.

- Of the people who file a clue, do more keep it if two or three neighbors show it, and not one?
- Of the people who have rejected a clue, do more take it back after another neighbor shows it?

Each question is asked about neighbors who have *ever* shown the clue, and about those who show it *now*. It is also asked
about people two seats away, whose clues cannot be seen. They cannot persuade anybody directly.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from games import LENGTH, Record, Seats, shown_by
from repeats import CLOCK
from scipy.sparse import csr_array
from scipy.special import expit

from socialsim.arrays import Array

DELAY = np.array([0, 5, 15, 30, 60, 120, 240, LENGTH])  # Seconds since a clue was rejected, shown or withdrawn.
LIKED = 5  # Pairs of a person and a clue are sorted into so many equal parts, by how likely the person was to keep it.
ROUNDS, CLOSE = 200, 3e-5
LEAP, LEAST = 5.0, 1e-4  # The most by which a variance changes in one step, and the least it can be.
FAINT = 1e-6  # Lets a level that no record shows stay at 0, with an enormous error, and changes nothing else.
QUESTIONS = (
    "keep: 2 or more ever showed it",
    "keep: 3 ever showed it, against 2",
    "keep: 2 or more show it now",
    "keep: 3 show it now, against 2",
    "keep: someone out of sight showed it",
    "take back: another ever showed it",
    "take back: more show it now",
    "take back: only someone out of sight showed it",
)


class Mixed(NamedTuple):
    """A logistic model with normal effects of people, [games, size], and of clues, [games, clues], and their variances."""

    slope: Array
    error: Array
    person: Array
    clue: Array
    variances: tuple[float, float]


def mixed(answer: Array, design: Array, spot: tuple[Array, Array, Array], shape: tuple[int, int, int]) -> Mixed:
    """Fit by Laplace's approximation. ``spot`` holds the game, person and clue of each row. No pair has two rows.

    People and clues belong to one game each, so each game is solved on its own: first its clues, and then its people.
    """
    (games, people, clues), (game, person, clue) = shape, spot
    of_person, of_clue, width = game * people + person, game * clues + clue, design.shape[1]
    pair = of_person * clues + clue
    used = np.bincount(of_clue, minlength=games * clues).reshape(games, clues) > 0
    slope, by_person, by_clue = np.zeros(width), np.zeros((games, people)), np.zeros((games, clues))
    variances, error, before = np.array([1.0, 0.5]), np.zeros(width), (np.zeros(2), np.zeros(2))

    def adder(where: Array, size: int) -> Callable[[Array], Array]:
        """Return what adds up rows by person or by clue. A sparse matrix is faster than counting one column after another."""
        rows = csr_array((np.ones(where.size), (where, np.arange(where.size))), (games * size, where.size))
        return lambda values: (rows @ values).reshape(games, size, -1)

    by_people, by_clues = adder(of_person, people), adder(of_clue, clues)
    for step in range(ROUNDS):
        chance = expit(design @ slope + by_person[game, person] + by_clue[game, clue])
        weight, left = chance * (1 - chance), (answer - chance)[:, None]
        heavy = design * weight[:, None]
        cross = np.bincount(pair, weight, minlength=games * people * clues).reshape(shape)
        on_person, on_clue = by_people(heavy), by_clues(heavy)
        of_clues = cross.sum(1) + 1 / variances[1]
        pull = design.T @ left[:, 0] - FAINT * slope
        pull_person = by_people(left)[..., 0] - by_person / variances[0]
        pull_clue = by_clues(left)[..., 0] - by_clue / variances[1]
        # Without the clues.
        share = cross / of_clues[:, None]
        inner = -share @ cross.swapaxes(1, 2)
        inner[:, np.arange(people), np.arange(people)] += cross.sum(2) + 1 / variances[0]
        side = on_person - share @ on_clue
        rest = heavy.T @ design + FAINT * np.eye(width) - np.einsum("gci,gcj,gc->ij", on_clue, on_clue, 1 / of_clues, optimize=True)
        pull_person = pull_person - np.einsum("gpc,gc->gp", share, pull_clue)
        pull = pull - np.einsum("gci,gc->i", on_clue, pull_clue / of_clues)
        # Without the people.
        inverse = np.linalg.inv(inner)
        solved = inverse @ side
        spread = np.linalg.inv(rest - np.einsum("gpi,gpj->ij", side, solved))
        move = spread @ (pull - np.einsum("gpi,gp->i", solved, pull_person))
        move_person = np.einsum("gpq,gq->gp", inverse, pull_person) - solved @ move
        move_clue = (pull_clue - on_clue @ move - np.einsum("gpc,gp->gc", cross, move_person)) / of_clues
        slope, by_person, by_clue = slope + move, by_person + move_person, by_clue + move_clue
        error = np.sqrt(np.diag(spread))
        if step < 3:
            continue
        around = np.einsum("gpp->gp", inverse) + np.einsum("gpi,ij,gpj->gp", solved, spread, solved, optimize=True)
        bent = on_clue - cross.swapaxes(1, 2) @ solved
        through = np.einsum("gci,ij,gcj->gc", bent, spread, bent, optimize=True) + np.einsum("gpc,gpc->gc", cross, inverse @ cross)
        new = np.array([np.mean(by_person**2 + around), np.mean((by_clue**2 + 1 / of_clues + through / of_clues**2)[used])])
        miss = new / variances - 1
        settled = (np.abs(miss) < CLOSE) | ((variances <= LEAST) & (miss < 0))
        if settled.all() and np.abs(move).max() < 10 * CLOSE:
            break
        # The usual step goes to ``new``. It creeps if a spread is small, so go to where the last two misses point, if they do.
        with np.errstate(divide="ignore", invalid="ignore"):
            pace = (miss - before[1]) / (variances - before[0])
            aim = np.where(pace < 0, variances - miss / pace, new)
        before = variances, miss
        variances = np.clip(aim, np.maximum(variances / LEAP, LEAST), variances * LEAP)
    return Mixed(slope, error, by_person, by_clue, (float(variances[0]), float(variances[1])))


class Sight(NamedTuple):
    """What everyone could see of each clue, [games, size, clues, ...]: episodes of each neighbor, and first times out of sight."""

    on: Array
    off: Array
    far: Array

    def ever(self, at: Array) -> Array:
        """Count the neighbors who had shown each clue before these seconds."""
        count: Array = (self.on[..., 0] < at[..., None]).sum(-1)
        return count

    def now(self, at: Array) -> Array:
        """Count the neighbors who were showing each clue just before these seconds."""
        when = at[..., None, None]
        count: Array = ((self.on < when) & (when <= self.off)).any(-1).sum(-1)
        return count


class Answers(NamedTuple):
    """``values`` answers each of QUESTIONS: log odds, and then ratios. What cannot be estimated is NaN.

    ``asked``: pairs of a person and a clue that a neighbor showed them first. ``liked``: the part of each pair, from 0 to
    LIKED - 1. ``keeps`` is the first model. ``again`` and ``changed`` count rejected clues that another neighbor then showed,
    and those that were taken back after that.
    """

    values: Array
    errors: Array
    asked: Array
    liked: Array
    keeps: Mixed
    again: int
    changed: int


def sight(places: Seats, record: Record) -> Sight:
    """Look at a record through the eyes of each person."""
    return Sight(shown_by(places.neighbors, record.on), shown_by(places.neighbors, record.off), shown_by(places.far, record.on[..., 0]))


def delays(begin: Array, end: Array, origin: Array) -> Array:
    """Return the minutes between two moments, by delay since another, [rows, DELAY]."""
    low = np.maximum((begin - origin)[:, None], DELAY[:-1])
    minutes: Array = np.clip(np.minimum((end - origin)[:, None], DELAY[1:]) - low, 0, None) / 60
    return minutes


def delay_of(moment: Array, origin: Array) -> Array:
    """Return the interval of DELAY in which a moment lies."""
    place: Array = np.clip(np.searchsorted(DELAY, moment - origin, side="left") - 1, 0, DELAY.size - 2)
    return place


def _ratio(part: Array, place: Array, usual: Array, usual_time: Array, other: Array, other_time: Array) -> float:
    """Divide events in one state by those that the rates in the usual state would give. NaN if they would give none."""
    size = LIKED * (DELAY.size - 1)
    cell = part * (DELAY.size - 1) + place
    time, later = (np.stack([np.bincount(part, minutes, LIKED) for minutes in times.T], axis=1).ravel() for times in (usual_time, other_time))
    count = np.bincount(cell[usual], minlength=size)
    expected = float((count / np.maximum(time, 1e-9) * later)[time > 0].sum())
    return float(other.sum() / expected) if expected > 0 else np.nan


def _more_now(view: Sight, rows: tuple[Array, ...], rejected: Array) -> Array:
    """Say, for each second of play, whether more neighbors show a clue than when it was rejected, [rows, seconds]."""
    seconds = int(LENGTH)
    change = np.zeros((rejected.size, seconds + 1), np.int8)
    for times, sign in ((view.on, 1), (view.off, -1)):
        mine = times[rows].reshape(rejected.size, times.shape[3] * times.shape[4])
        row, column = np.nonzero(mine < LENGTH)
        np.add.at(change, (row, np.ceil(mine[row, column]).astype(int)), sign)
    more: Array = np.cumsum(change, axis=1)[:, :seconds] > (view.now(_whole(rows, rejected, view))[rows])[:, None]
    return more


def _whole(rows: tuple[Array, ...], values: Array, view: Sight) -> Array:
    """Put values of some rows back in their places."""
    found = np.full(view.far.shape[:3], -1.0)
    found[rows] = values
    return found


class Filings(NamedTuple):
    """Every clue that someone filed after a neighbor showed it, one row each, and what they had seen of it by then.

    ``asked``, [games, size, clues], also holds those that were never filed. ``spot``: game, person and clue. ``ever`` and
    ``now`` count neighbors, ``hidden`` says whether someone out of sight had shown it, and ``start`` whether it was there from
    the start. ``minute`` is the one in which it was filed.
    """

    asked: Array
    spot: tuple[Array, Array, Array]
    kept: Array
    ever: Array
    now: Array
    hidden: Array
    start: Array
    minute: Array


def filings(places: Seats, record: Record, view: Sight) -> Filings:
    """List what was filed."""
    first = view.on[..., 0].min(-1)
    asked = np.isfinite(first) & ~places.begins & places.exists & (first < record.decided)
    spot = game, person, clue = np.nonzero(asked & np.isfinite(record.decided))
    decided = record.decided[spot]
    rows = Sight(view.on[spot], view.off[spot], view.far[spot])
    hidden = (rows.far < decided[:, None]).any(-1)
    minute = np.minimum(decided // 60, CLOCK.size - 2).astype(int)
    return Filings(asked, (game, person, clue), record.kept[spot], rows.ever(decided), rows.now(decided), hidden, first[spot] == 0, minute)


def models(filed: Filings) -> list[tuple[Array, Array]]:
    """Return the rows and the design, [rows, columns], of each logistic model: about ever, now, and out of sight."""
    others = np.column_stack([filed.start, np.eye(CLOCK.size - 1)[filed.minute]])
    every, seen = np.ones(filed.kept.size, bool), filed.now > 0  # A few people file a clue that has just gone.
    return [
        (every, np.column_stack([filed.ever >= 2, filed.ever >= 3, others]).astype(float)),
        (seen, np.column_stack([filed.now >= 2, filed.now >= 3, others])[seen].astype(float)),
        (every, np.column_stack([filed.hidden, filed.ever >= 2, filed.ever >= 3, others]).astype(float)),
    ]


def answer(places: Seats, record: Record, fits: Sequence[Mixed | None] = (None, None, None)) -> Answers:
    """Ask every question. ``fits`` are those of ``models``, for as many as were made elsewhere."""
    view, shape = sight(places, record), places.begins.shape
    found = filings(places, record, view)
    asked, filed = found.asked, found.asked & np.isfinite(record.decided)
    made = []
    for one, (rows, design) in zip(fits, models(found), strict=True):
        game, person, clue = (column[rows] for column in found.spot)
        made.append(one or mixed(found.kept[rows].astype(float), design, (game, person, clue), shape))
    keeps, showing, placebo = made

    likes = keeps.person[:, :, None] + keeps.clue[:, None]
    liked = np.searchsorted(np.quantile(likes[asked], np.arange(1, LIKED) / LIKED), likes)
    rows = np.nonzero(filed & ~record.kept)
    part, rejected, back = liked[rows], record.decided[rows], record.back[rows]
    end, changes = np.minimum(back, LENGTH), np.isfinite(back)
    place = delay_of(end, rejected)
    firsts, unseen = view.on[..., 0][rows], view.far[rows]
    again = np.where(firsts > rejected[:, None], firsts, np.inf).min(1)
    out = np.where(unseen > rejected[:, None], unseen, np.inf).min(1)
    usual_time, other_time = delays(rejected, np.minimum(end, again), rejected), delays(np.minimum(again, end), end, rejected)
    taken = changes & (back > again)
    by_ever = _ratio(part, place, changes & ~taken, usual_time, taken, other_time)
    # Out of sight, and only until another neighbor shows it.
    until = np.minimum(end, again)
    alone = delays(rejected, np.minimum(until, out), rejected)
    by_far = _ratio(part, place, changes & (back <= np.minimum(again, out)), alone, changes & ~taken & (back > out), usual_time - alone)

    more = _more_now(view, rows, rejected)
    whole = np.arange(int(LENGTH))
    time = np.clip(np.minimum(end[:, None], whole + 1) - np.maximum(rejected[:, None], whole), 0, None) / 60
    column = np.clip(np.searchsorted(DELAY, whole + 0.5 - rejected[:, None], side="left") - 1, 0, DELAY.size - 2)
    cell = np.arange(rejected.size)[:, None] * (DELAY.size - 1) + column
    sizes = (rejected.size, DELAY.size - 1)
    now_time = np.bincount(cell[more], time[more], minlength=sizes[0] * sizes[1]).reshape(sizes)
    less_time = np.bincount(cell[~more], time[~more], minlength=sizes[0] * sizes[1]).reshape(sizes)
    at_back = more[np.arange(rejected.size), np.minimum(end, LENGTH - 1).astype(int)]
    by_now = _ratio(part, place, changes & ~at_back, less_time, changes & at_back, now_time)

    values = np.r_[keeps.slope[:2], showing.slope[:2], placebo.slope[0], by_ever, by_now, by_far]
    errors = np.r_[keeps.error[:2], showing.error[:2], placebo.error[0]]
    values[:5][errors > 1 / FAINT**0.25] = np.nan  # Nothing in the record speaks to it.
    return Answers(values, errors, asked, liked, keeps, int((again < end).sum()), int(taken.sum()))

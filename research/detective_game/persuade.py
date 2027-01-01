"""Do more neighbors who show a clue persuade people? Two questions that do not depend on how fast people act.

- Of the people who file a clue, do more keep it if two or three neighbors show it at that moment, and not one?
- Of the people who have rejected a clue, do more change their mind after another neighbor shows it?
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from games import LENGTH, Cases, Decisions
from repeats import CLOCK, SINCE, Fit, World, fit
from scipy import sparse, stats
from scipy.sparse.linalg import splu
from scipy.special import expit, logit

from socialsim.arrays import Array

DELAY = np.array([0, 5, 15, 30, 60, 120, 240, LENGTH])  # Seconds since a clue was rejected.
LIKED = 5  # Clues and people are sorted into so many equal parts, by how likely the person was to keep the clue.
ROUNDS, INNER, PROBES, CLOSE = 60, 25, 60, 1e-3
FAINT = 1e-6  # Lets a level that no record shows stay at 0, with an enormous error, and changes nothing else.


class Keeping(NamedTuple):
    """Log odds of keeping a clue. ``effect``, [2]: two neighbors or more against one, and three against two, with ``error``.

    ``other`` holds the level of each minute, and the change if the clue was there from the start. ``person`` and ``clue`` are
    effects from normal distributions with these variances.
    """

    effect: Array
    error: Array
    other: Array
    person: Array
    clue: Array
    variances: tuple[float, float]


def _showing(made: Decisions, at: Array) -> Array:
    """Return how many neighbors showed each clue just before these seconds."""
    count: Array = (made.seen < at[:, None]).sum(1)
    return count


def _design(made: Decisions, mine: Array) -> Array:
    count = _showing(made, made.decided)[mine]
    minute = np.minimum(made.decided[mine] // 60, CLOCK.size - 2).astype(int)
    return np.column_stack([count >= 2, count >= 3, made.seen[mine, 0] == 0, np.eye(CLOCK.size - 1)[minute]]).astype(float)


def keeping(made: Decisions) -> Keeping:
    """Compare people who file a clue, with effects of each person and clue. By Laplace's approximation."""
    mine = np.isfinite(made.decided)
    design, kept = _design(made, mine), made.kept[mine].astype(float)
    people, clues = int(made.person.max()) + 1, int(made.clue.max()) + 1
    rows, fixed = np.arange(kept.size), design.shape[1]
    size = fixed + people + clues
    ones = np.ones(kept.size)
    effects = [sparse.csr_matrix((ones, (rows, who[mine])), (kept.size, number)) for who, number in ((made.person, people), (made.clue, clues))]
    both = sparse.hstack([sparse.csr_matrix(design), *effects]).tocsc()
    at, parts = np.zeros(size), (slice(fixed, fixed + people), slice(fixed + people, None))
    variances = (1.0, 0.5)
    signs = np.random.default_rng(1).choice([-1.0, 1.0], (size, PROBES))  # To estimate the diagonal of an inverse.
    solver = None
    for _ in range(ROUNDS):
        penalty = np.r_[np.full(fixed, FAINT), np.full(people, 1 / variances[0]), np.full(clues, 1 / variances[1])]
        for _ in range(INNER):
            chance = expit(both @ at)
            curved = both.T @ both.multiply((chance * (1 - chance))[:, None]) + sparse.diags(penalty)
            solver = splu(curved.tocsc())
            step = solver.solve(both.T @ (kept - chance) - penalty * at)
            at = at + step
            if np.abs(step).max() < 1e-6:
                break
        assert solver is not None
        spread = (signs * solver.solve(signs)).mean(1)
        new = tuple(float(np.mean(at[part] ** 2 + spread[part])) for part in parts)
        close = max(abs(one - other) for one, other in zip(new, variances, strict=True)) < CLOSE
        variances = (new[0], new[1])
        if close:
            break
    assert solver is not None
    error = np.sqrt(np.diag(solver.solve(np.eye(size, fixed))[:fixed]))
    return Keeping(at[:2], error[:2], at[2:fixed], at[parts[0]], at[parts[1]], variances)


class Minds(NamedTuple):
    """Changes of mind after another neighbor shows a rejected clue, against what the delay alone would give."""

    rejected: int
    shown_again: int
    changed: int
    usual: float
    rates: Array

    @property
    def ratio(self) -> float:
        """How many times as often people change their mind."""
        return self.changed / self.usual


def _times(begin: Array, end: Array, rejected: Array) -> Array:
    """Return the minutes between two moments, by delay since the rejection, [rows, DELAY]."""
    low = np.maximum((begin - rejected)[:, None], DELAY[:-1])
    minutes: Array = np.clip(np.minimum((end - rejected)[:, None], DELAY[1:]) - low, 0, None) / 60
    return minutes


def minds(made: Decisions, liked: Array) -> Minds:
    """Compare changes of mind after another showing with those of others, as long after their rejection and as well liked."""
    no = np.isfinite(made.decided) & ~made.kept
    seen, rejected, back, part = made.seen[no], made.decided[no], made.back[no], liked[no]
    again = np.where(seen > rejected[:, None], seen, np.inf).min(1)
    end = np.minimum(back, LENGTH)
    changes = back <= LENGTH
    place = np.clip(np.searchsorted(DELAY, end - rejected, side="left") - 1, 0, DELAY.size - 2)
    first, later = changes & (back <= again), changes & (back > again)
    usual_time = np.zeros((LIKED, DELAY.size - 1))
    np.add.at(usual_time, part, _times(rejected, np.minimum(end, again), rejected))
    counts = np.zeros_like(usual_time)
    np.add.at(counts, (part[first], place[first]), 1)
    rates = counts / np.maximum(usual_time, 1e-9)
    shown = again < end
    usual = (rates[part[shown]] * _times(again[shown], end[shown], rejected[shown])).sum()
    return Minds(int(no.sum()), int(shown.sum()), int(later.sum()), float(usual), rates)


def liking(made: Decisions, found: Keeping) -> Array:
    """Sort people and clues into equal parts by how likely the person was to keep the clue, [rows]."""
    score = found.person[made.person] + found.clue[made.clue]
    part: Array = np.searchsorted(np.quantile(score, np.arange(1, LIKED) / LIKED), score)
    return part


class Player(NamedTuple):
    """How simulated people act. ``looks`` is the speed of filing. ``keeps`` and ``rates`` are as estimated.

    ``alike``: the correlation between how fast a person files and how much they keep, and the same for clues.
    """

    looks: Fit
    keeps: Keeping
    rates: Array
    ratio: float = 1.0
    alike: tuple[float, float] = (0.0, 0.0)
    silent: float = 0.0


def estimate(made: Decisions) -> tuple[Player, Minds]:
    """Estimate everything from real or simulated games."""
    speed = fit(filing(made))
    keeps = keeping(made)
    changes = minds(made, liking(made, keeps))
    alike = tuple(float(np.corrcoef(np.log(one), other)[0, 1]) for one, other in ((speed.person, keeps.person), (speed.clue, keeps.clue)))
    return Player(speed, keeps, changes.rates, changes.ratio, (alike[0], alike[1])), changes


def filing(made: Decisions) -> Cases:
    """Return the cases in which filing a clue, either way, counts as taking it up."""
    ends = made.decided
    seen = np.where(made.seen < ends[:, None], made.seen, np.inf)
    return Cases(seen, ends, made.person, made.clue, made.game, made.linked, made.linked)


def play(places: World, truth: Player, generator: np.random.Generator) -> Decisions:
    """Play the games again, second by second, with people who file, keep and take back clues as ``truth`` says.

    ``silent`` is the chance that someone who would reject a clue leaves it where it is. They look at it again when another
    neighbor shows it, and have the same opinion of their own.
    """
    shape = places.begins.shape
    games, people, clues = shape
    looks, keeps = truth.looks, truth.keeps
    speed, likes = np.ones((1, 1, 1)), np.zeros((1, 1, 1))
    of_people = (looks.eager, keeps.variances[0], truth.alike[0], (games, people, 1))
    of_clues = (looks.appeal, keeps.variances[1], truth.alike[1], (games, 1, clues))
    for spread, variance, alike, size in (of_people, of_clues):
        common, own = generator.standard_normal((2, *size))
        speed = speed * stats.gamma.ppf(stats.norm.cdf(common), spread, scale=1 / spread)
        likes = likes + variance**0.5 * (alike * common + (1 - alike**2) ** 0.5 * own)
    part = np.searchsorted(np.quantile(likes, np.arange(1, LIKED) / LIKED), likes)
    opinion = logit(generator.random(shape))  # Keeps the clue if this is below the log odds.
    exists = np.broadcast_to(places.begins.any(1)[:, None, :], shape) & ~places.begins
    shows = np.where(places.begins, 0.0, np.inf)
    decided, back, kept = np.full(shape, np.inf), np.full(shape, np.inf), np.zeros(shape, bool)
    passed = np.zeros(shape, int)  # Neighbors who showed it when the person last left it where it was.
    seen = np.sort(np.moveaxis(shows[np.arange(games)[:, None, None], places.neighbors], 2, 3), axis=3)
    interval = np.clip(np.searchsorted(SINCE, np.arange(LENGTH) + 0.5) - 1, 0, SINCE.size - 2)
    pause = np.clip(np.searchsorted(DELAY, np.arange(LENGTH) + 0.5) - 1, 0, DELAY.size - 2)
    for second in range(int(LENGTH)):
        rate = np.zeros(shape)
        for turn in range(seen.shape[3]):
            place = np.nonzero((seen[..., turn] <= second) & (passed <= turn))
            at = seen[..., turn][place]
            rate[place] += looks.worth[turn] * looks.fades[(at > 0).astype(int), interval[(second - at).astype(int)]]
        rate *= speed * looks.clock[second // 60] / 60
        rate[np.isfinite(decided) | ~exists] = 0
        new = np.nonzero(generator.random(shape) < -np.expm1(-rate))
        count = (seen[new] <= second).sum(1)
        odds = likes[new[0], new[1], new[2]] + keeps.other[1 + second // 60] + keeps.other[0] * (seen[new][:, 0] == 0)
        odds = odds + keeps.effect[0] * (count >= 2) + keeps.effect[1] * (count >= 3)
        yes = opinion[new] < odds
        says = yes | (generator.random(yes.size) >= truth.silent)
        passed[tuple(axis[~says] for axis in new)] = count[~says]
        said = tuple(axis[says] for axis in new)
        now = second + generator.random(said[0].size)
        decided[said], kept[said] = now, yes[says]
        shows[said] = np.where(yes[says], now, np.inf)
        # People who rejected a clue before this second can change their mind.
        no = np.nonzero((decided < second) & ~kept & np.isinf(back))
        again = np.any((seen[no] > decided[no][:, None]) & (seen[no] <= second), axis=1)
        turns = truth.rates[part[no], pause[(second - decided[no]).astype(int)]] * np.where(again, truth.ratio, 1) / 60
        changes = generator.random(turns.size) < -np.expm1(-turns)
        which = tuple(axis[changes] for axis in no)
        back[which] = second + generator.random(which[0].size)
        shows[which] = back[which]
        touched = np.unique(np.r_[said[0][yes[says]], which[0]])
        if touched.size:
            seen[touched] = np.sort(np.moveaxis(shows[touched[:, None, None], places.neighbors[touched]], 2, 3), axis=3)
    picked = np.nonzero(exists & np.isfinite(seen[..., 0]) & (seen[..., 0] < decided))
    game, person, clue = picked
    return Decisions(
        seen[picked],
        decided[picked],
        kept[picked],
        back[picked],
        np.unique(game * people + person, return_inverse=True)[1],
        np.unique(game * clues + clue, return_inverse=True)[1],
        game,
        places.linked[game],
    )


def tune(places: World, real: Player, generators: Callable[[int], np.random.Generator], rounds: int = 4) -> Player:
    """Change spreads and correlations until the fit finds those of the real games. It finds too little otherwise."""
    truth = real
    for number in range(rounds):
        found = estimate(play(places, truth, generators(number)))[0]
        one, other = (have * want / got for have, want, got in zip(truth.keeps.variances, real.keeps.variances, found.keeps.variances, strict=True))
        alike = [float(np.clip(have + want - got, -0.95, 0.95)) for have, want, got in zip(truth.alike, real.alike, found.alike, strict=True)]
        truth = truth._replace(keeps=truth.keeps._replace(variances=(one, other)), alike=(alike[0], alike[1]))
    return truth


def part(made: Decisions, mine: Array) -> Decisions:
    """Return some of the decisions, with people and clues numbered anew."""
    picked = Decisions(*(column[mine] for column in made))
    return picked._replace(person=np.unique(picked.person, return_inverse=True)[1], clue=np.unique(picked.clue, return_inverse=True)[1])

"""Play and fit many sets of games at once on a GPU, with MLX.

This is ``players.play`` and ``persuade.mixed`` over again, in 32 bits and with one more axis, [sets, ...]. Everything else stays
on the processor. Three things make it fit a GPU:

- Nobody does more than one thing with a clue in a second. So each person and clue needs one random number a second, and what
  happens is one bit. It says what happened too: a clue that is there can only be filed, then taken back or withdrawn, and so on.
- At which part of a second something happened changes nothing that follows. ``logs.unpack`` draws that later, on the processor.
- What a showing is worth depends on when the three neighbors began. So nobody keeps a list of showings.

Not every detail of ``play`` is the same. If several neighbors begin to show a clue in one second, here the one in the first
seat comes first, and there those who file it come before those who take it back.
"""

from collections.abc import Callable, Iterator
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from games import LENGTH, Seats
from logs import WORD, WORDS, Log
from persuade import CLOSE, DELAY, FAINT, LEAP, LEAST, LIKED, Mixed
from players import BEATS, MEMORY, Player
from repeats import SHOWINGS, SINCE
from scipy import stats

from socialsim.arrays import Array

SECONDS = int(LENGTH)
OPEN, REJECTED, SHOWN, GONE = range(4)  # Not filed yet, and so on.
NEVER = 2000  # A second that no game has.
REACH, KNOTS = 6.5, 8192  # A table of gamma distributions, by standard deviations of a normal one.
COLUMNS = 12  # Of the widest design: out of sight, two kinds of more neighbors, from the start, and 8 minutes.
ROUNDS = 60  # Fits that take longer are left to the processor.
UNSURE = 10.0  # So are those with a larger error, where 32 bits may be too few.


def need_gpu() -> None:
    """Fail if there is no GPU, because without one all of this is much slower than ``players.play``."""
    if not mx.is_available(mx.gpu):
        raise RuntimeError("MLX finds no GPU; leave out --batch, or see the README for what to install")


def _split(keys: mx.array, number: int) -> mx.array:
    return mx.vmap(lambda key: mx.random.split(key, number))(keys)


def _normal(keys: mx.array, shape: tuple[int, ...]) -> mx.array:
    return mx.vmap(lambda key: mx.random.normal(shape, key=key))(keys)


def _gamma(normal: mx.array, shape: float) -> mx.array:
    """Turn normal numbers into those of a gamma distribution with mean 1, at the same quantiles."""
    spots = np.linspace(-REACH, REACH, KNOTS + 1)
    low, high = stats.gamma.ppf(stats.norm.cdf(spots), shape, scale=1 / shape), stats.gamma.isf(stats.norm.sf(spots), shape, scale=1 / shape)
    with np.errstate(divide="ignore"):
        table = mx.array(np.maximum(np.log(np.where(spots < 0, low, high)), -80), mx.float32)
    place = mx.clip((normal + REACH) * (KNOTS / (2 * REACH)), 0, KNOTS - 1e-2)
    left = mx.floor(place).astype(mx.int32)
    return mx.exp(table[left] + (place - left) * (table[left + 1] - table[left]))


class People(NamedTuple):
    """What stays the same during a game, [sets, games * size, clues]. ``part``: which of LIKED equal parts a clue is in."""

    speed: mx.array
    likes: mx.array
    part: mx.array


def _people(shape: tuple[int, int, int], player: Player, keys: mx.array) -> People:
    """Draw how fast everyone files each clue, and how well they like it."""
    games, size, clues = shape
    speed, likes = mx.ones((1, 1, 1, 1)), mx.zeros((1, 1, 1, 1))
    every = _split(keys, 5)
    for place, (spread, variance, alike, each) in enumerate(
        (
            (player.looks.eager, player.variances[0], player.alike[0], (games, size, 1)),
            (player.looks.appeal, player.variances[1], player.alike[1], (games, 1, clues)),
        )
    ):
        common, own = _normal(every[:, 2 * place], each), _normal(every[:, 2 * place + 1], each)
        speed = speed * _gamma(common, spread)
        likes = likes + variance**0.5 * (alike * common + (1 - alike**2) ** 0.5 * own)
    if player.private:
        speed = speed * _gamma(_normal(every[:, 4], shape), 1 / player.private)
    whole = (len(keys), games * size, clues)
    likes = likes.reshape(whole)
    # Equal parts of each set. Sets must not be mixed here.
    order = mx.sort(likes.reshape(len(keys), -1), axis=1)
    part = mx.zeros(whole, mx.int32)
    for cut in np.arange(1, LIKED) / LIKED * (order.shape[1] - 1):
        left = int(cut)
        limit = order[:, left] + float(cut - left) * (order[:, left + 1] - order[:, left])
        part = part + (likes > limit[:, None, None])
    return People(mx.broadcast_to(speed, (len(keys), *shape)).reshape(whole), likes, part)


def _drifts(places: Seats, player: Player, seats: mx.array, keys: mx.array) -> Iterator[mx.array]:
    """Return how tastes differ from usual during each beat, [sets, games * size, clues]."""
    games, size, clues = places.begins.shape
    if not player.drift.size:
        while True:
            yield mx.zeros((1, 1, 1))
    shared, keep = player.drift.shared, float(np.exp(-BEATS / MEMORY))
    every = _split(keys, SECONDS // BEATS)
    noise = mx.zeros((1, 1, 1, 1))
    for beat in range(SECONDS // BEATS):
        fresh = _normal(every[:, beat], (games, 1 if shared else size, clues))
        noise = keep * noise + (1 - keep**2) ** 0.5 * fresh if beat else fresh
        whole = mx.broadcast_to(noise, (len(keys), games, size, clues)).reshape(len(keys), games * size, clues)
        if not shared:
            whole = (whole + mx.take(whole, seats, axis=1).reshape(len(keys), games * size, SHOWINGS, clues).sum(2)) / 2
        yield player.drift.size * whole


class State(NamedTuple):
    """Everything that changes, [sets, games * size, clues].

    ``signal`` is what neighbors see: twice the second at which a clue was first shown, and 1 more if it is shown now.
    ``since``: when it was last shown, rejected or withdrawn. ``before``: neighbors who had shown it when it was rejected.
    """

    stage: mx.array
    signal: mx.array
    since: mx.array
    before: mx.array
    kept: mx.array
    bits: mx.array


class Rules(NamedTuple):
    """What decides who does what. ``seats`` are the three neighbors of each person, counted through all games.

    ``fade``: what a showing adds by second, for clues from the start, for later ones, and 0 for those that are not shown.
    ``pace``: rates by second for clues that were rejected, are shown from the start, are shown later, and were withdrawn.
    ``like_back`` and ``like_leave`` multiply them, by how well each person likes each clue.
    """

    seats: mx.array
    begins: mx.array
    fade: mx.array
    pace: mx.array
    like_back: mx.array
    like_leave: mx.array
    worth: mx.array
    from_start: mx.array
    effect: mx.array
    ratio: mx.array


def _rules(places: Seats, player: Player, part: mx.array, seats: mx.array) -> Rules:
    begins = mx.array(places.begins.reshape(1, -1, places.begins.shape[2]))
    whole = np.arange(SECONDS) + 0.5
    wait = np.clip(np.searchsorted(DELAY, whole) - 1, 0, DELAY.size - 2)
    fades = player.looks.fades[:, np.clip(np.searchsorted(SINCE, whole) - 1, 0, SINCE.size - 2)]
    back, leave, later = (mx.array(factor, mx.float32)[part] for factor in (player.back[1], *player.leave[1]))
    return Rules(
        seats,
        begins,
        mx.array(np.r_[fades[0], fades[1], 0.0], mx.float32),
        mx.array(np.concatenate([player.back[0][wait], *player.leave[0][:, wait], player.return_[wait]]), mx.float32),
        back,
        mx.where(begins, leave, later),
        mx.array(player.looks.worth[:SHOWINGS], mx.float32),
        mx.array(float(player.level[0])),
        mx.array(player.effect, mx.float32),
        mx.array(float(player.ratio)),
    )


@mx.compile
def _step(
    second: mx.array, clock: mx.array, level: mx.array, taste: mx.array, luck: mx.array, speed: mx.array, likes: mx.array, *more: mx.array
) -> tuple[mx.array, ...]:
    """Take everyone through one second. ``luck`` is a random number for each person and clue, and ``more`` is Rules and State."""
    rules, state = Rules(*more[: len(Rules._fields)]), State(*more[len(Rules._fields) :])
    stage, signal = state.stage, state.signal
    near = mx.take(signal, rules.seats, axis=1).reshape(len(signal), -1, SHOWINGS, signal.shape[2])
    first = near // 2
    showing = (near % 2 == 1) & (first < NEVER)
    faded = rules.fade[mx.where(showing, second - first + SECONDS * (first > 0), 2 * SECONDS)]
    began = [first[:, :, place] for place in range(SHOWINGS)]
    count = sum(((one < NEVER).astype(mx.int32) for one in began), mx.array(0))
    pull = mx.array(0.0)
    for place, mine in enumerate(began):
        turn = mx.array(0)
        for other, theirs in enumerate(began):
            if other != place:
                turn = turn + (theirs <= mine if other < place else theirs < mine)
        pull = pull + faded[:, :, place] * mx.where(turn == 0, rules.worth[0], mx.where(turn == 1, rules.worth[1], rules.worth[2]))

    row = mx.where(stage == REJECTED, 0, mx.where(stage == GONE, 3, mx.where(rules.begins, 1, 2)))
    usual = rules.pace[row * SECONDS + mx.clip(second - state.since, 0, SECONDS - 1)]
    back = rules.like_back * mx.exp(taste) * mx.where(count > state.before, rules.ratio, 1.0)
    rate = usual * mx.where(stage == REJECTED, back, mx.where(stage == SHOWN, rules.like_leave * mx.exp(-taste), 1.0))
    rate = mx.where(stage == OPEN, speed * pull * clock, rate)
    chance = -mx.expm1(-rate / 60)
    happens = luck < chance
    there = mx.minimum(mx.minimum(began[0], began[1]), began[2]) == 0
    odds = likes + level + taste + rules.from_start * there + rules.effect[0] * (count >= 2) + rules.effect[1] * (count >= 3)
    # Given that it happens, the same number says whether the clue is kept.
    keeps = (stage == OPEN) & (luck < chance * mx.sigmoid(odds))
    files = happens & (stage == OPEN)
    shows = keeps | (happens & ((stage == REJECTED) | (stage == GONE)))
    after = mx.where(shows, SHOWN, mx.where(files, REJECTED, mx.where(happens, GONE, stage)))
    start = mx.where(shows & (signal // 2 >= NEVER), second + 1, signal // 2)
    return State(
        after,
        2 * start + (after == SHOWN),
        mx.where(happens, second + 1, state.since),
        mx.where(files, count, state.before),
        state.kept | keeps,
        state.bits | mx.left_shift(happens.astype(mx.uint32), (second % WORD).astype(mx.uint32)),
    )


def _seats(places: Seats) -> mx.array:
    """Return the three neighbors of each person, counted through all games, in the order of their seats."""
    games, size, _ = places.begins.shape
    near = np.sort(places.neighbors, axis=2)
    sees = np.zeros((games, size, size + 1), bool)
    np.put_along_axis(sees, near, True, axis=2)
    if near.shape[2] != SHOWINGS or sees[..., size].any() or not np.array_equal(sees[..., :size], sees[..., :size].swapaxes(1, 2)):
        raise ValueError(f"everyone needs {SHOWINGS} neighbors who see them too")
    return mx.array((near + size * np.arange(games)[:, None, None]).reshape(-1))


def play_many(places: Seats, player: Player, keys: Array, luck: Callable[[int], Array] | None = None) -> list[Log]:
    """Play the games once for each key, [sets, 2]. ``luck`` gives the numbers of each second, [sets, games * size, clues], in tests."""
    games, size, clues = shape = places.begins.shape
    whole, seats = (len(keys), games * size, clues), _seats(places)
    # A key for who people are, one for how their tastes drift, and one for each second.
    every = _split(mx.array(keys), 2 + SECONDS)
    people = _people(shape, player, every[:, 0])
    rules, drifts = _rules(places, player, people.part, seats), _drifts(places, player, seats, every[:, 1])
    begins = mx.broadcast_to(mx.array(places.begins.reshape(1, games * size, clues)), whole)
    nothing = mx.zeros(whole, mx.int32)
    state = State(
        mx.where(begins, SHOWN, OPEN), mx.where(begins, 1, 2 * NEVER), nothing, nothing, mx.zeros(whole, mx.bool_), mx.zeros(whole, mx.uint32)
    )
    draw = mx.vmap(lambda key: mx.random.uniform(shape=whole[1:], key=key))
    words, taste = [], mx.array(0.0)
    for second in range(SECONDS):
        if second % BEATS == 0:
            taste = next(drifts)
        minute = second // 60
        clock, level = (mx.array(float(value)) for value in (player.looks.clock[minute], player.level[1 + minute]))
        numbers = draw(every[:, 2 + second]) if luck is None else mx.array(luck(second), mx.float32)
        state = State(*_step(mx.array(second), clock, level, taste, numbers, people.speed, people.likes, *rules, *state))
        if (second + 1) % WORD == 0:
            words.append(state.bits)
            state = state._replace(bits=mx.zeros(whole, mx.uint32))
        if (second + 1) % BEATS == 0:
            mx.async_eval(*state, *words, taste)
    words.extend([mx.zeros(whole, mx.uint32)] * (WORDS - len(words)))  # No second is left for these.
    bits, kept = np.array(mx.stack(words, axis=-1)), np.array(state.kept.reshape(len(keys), *shape))
    return [Log.pack(one, which) for one, which in zip(bits, kept, strict=True)]


def _invert(matrix: mx.array) -> mx.array:
    """Invert symmetric matrices with positive eigenvalues, [..., N, N], by elimination. MLX 0.33 cannot do that on an Nvidia GPU."""
    size = matrix.shape[-1]
    for place in range(size):
        spot = mx.arange(size) == place
        column, row = matrix[..., :, place : place + 1], matrix[..., place : place + 1, :]
        pivot = 1 / matrix[..., place : place + 1, place : place + 1]
        row = mx.where(spot, pivot, row * pivot)
        matrix = mx.where(spot[:, None], row, mx.where(spot, 0.0, matrix) - column * row)
    return matrix


def _times(left: mx.array, right: mx.array) -> mx.array:
    return mx.swapaxes(left, -1, -2) @ right


def _flat_times(rows: mx.array, matrix: mx.array) -> mx.array:
    """Multiply rows of all games, [fits, games, N, COLUMNS], by one matrix of each fit. In one piece, because pieces are slow on a GPU."""
    fits, games, number, columns = rows.shape
    return (rows.reshape(fits, games * number, columns) @ matrix).reshape(fits, games, number, -1)


class _Fits(NamedTuple):
    """Where the fits have got to, [fits, ...]. ``last`` and ``miss`` are the variances before these, and how far off they were."""

    slope: mx.array
    person: mx.array
    clue: mx.array
    variances: mx.array
    last: mx.array
    miss: mx.array
    error: mx.array
    settled: mx.array


@mx.compile
def _improve(step: mx.array, design: mx.array, used: mx.array, answer: mx.array, *state: mx.array) -> tuple[mx.array, ...]:
    """Take one step of ``persuade.mixed``. The names are the same there, and its comments apply."""
    slope, by_person, by_clue, variances, last, off, error, settled = state
    fits, games, people, clues = used.shape
    flat = design.reshape(fits, -1, COLUMNS)
    first, second = variances[:, 0, None, None], variances[:, 1, None, None]
    chance = mx.sigmoid((flat @ slope[..., None]).reshape(used.shape) + by_person[..., None] + by_clue[:, :, None])
    weight, left = used * chance * (1 - chance), used * (answer - chance)
    heavy = flat * weight.reshape(fits, -1, 1)
    rows = heavy.reshape(design.shape)
    on_person, on_clue = rows.sum(3), rows.sum(2)
    of_clues = weight.sum(2) + 1 / second
    pull = (left.reshape(fits, 1, -1) @ flat)[:, 0] - FAINT * slope
    pull_person, pull_clue = left.sum(3) - by_person / first, left.sum(2) - by_clue / second
    share = weight / of_clues[:, :, None]
    diagonal = mx.eye(people) * (weight.sum(3) + 1 / first)[..., None]
    inverse = _invert(diagonal - share @ mx.swapaxes(weight, 2, 3))
    side = on_person - share @ on_clue
    scaled = (on_clue / of_clues[..., None]).reshape(fits, -1, COLUMNS)
    rest = _times(heavy, flat) + FAINT * mx.eye(COLUMNS) - _times(on_clue.reshape(fits, -1, COLUMNS), scaled)
    pull_person = pull_person - (share @ pull_clue[..., None])[..., 0]
    pull = pull - (pull_clue.reshape(fits, 1, -1) @ scaled)[:, 0]
    solved = inverse @ side
    spread = _invert(rest - _times(side.reshape(fits, -1, COLUMNS), solved.reshape(fits, -1, COLUMNS)))
    move = (spread @ (pull - (pull_person.reshape(fits, 1, -1) @ solved.reshape(fits, -1, COLUMNS))[:, 0])[..., None])[..., 0]
    move_person = (inverse @ pull_person[..., None])[..., 0] - _flat_times(solved, move[..., None])[..., 0]
    move_clue = (pull_clue - _flat_times(on_clue, move[..., None])[..., 0] - (move_person[:, :, None] @ weight)[:, :, 0]) / of_clues
    fresh = (slope + move, by_person + move_person, by_clue + move_clue)
    around = mx.diagonal(inverse, axis1=2, axis2=3) + (_flat_times(solved, spread) * solved).sum(3)
    bent = on_clue - _times(weight, solved)
    through = (_flat_times(bent, spread) * bent).sum(3) + (weight * (inverse @ weight)).sum(2)
    known = used.max(2)
    by_clues = ((fresh[2] ** 2 + 1 / of_clues + through / of_clues**2) * known).sum((1, 2)) / known.sum((1, 2))
    new = mx.stack([(fresh[1] ** 2 + around).mean((1, 2)), by_clues], axis=1)
    miss = new / variances - 1
    near = (mx.abs(miss) < CLOSE) | ((variances <= LEAST) & (miss < 0))
    later = step >= 3
    done = later & near.all(1) & (mx.abs(move).max(1) < 10 * CLOSE)
    pace = (miss - off) / (variances - last)
    aim = mx.where(pace < 0, variances - miss / pace, new)
    aim = mx.clip(aim, mx.maximum(variances / LEAP, LEAST), variances * LEAP)
    waits = (done | ~later)[:, None]
    after = (*fresh, mx.where(waits, variances, aim), mx.where(later, variances, last), mx.where(later, miss, off))
    after = (*after, mx.sqrt(mx.diagonal(spread, axis1=1, axis2=2)), done)
    # Those that have settled stay as they are.
    return tuple(mx.where(settled.reshape(-1, *[1] * (now.ndim - 1)), then, now) for then, now in zip(state, after, strict=True))


def _design(codes: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Return the design of the three ``persuade.models`` of each set, [sets * 3, ..., COLUMNS], their rows, and whether a clue was kept."""
    used, kept = codes % 2, codes // 2 % 2
    ever, now, hidden, start, minute = (codes // 4) % 4, (codes // 16) % 4, (codes // 64) % 2, (codes // 128) % 2, codes // 256
    others = [start * used, *((minute == number) * used for number in range(COLUMNS - 4))]
    nobody = mx.zeros_like(codes)
    designs = [
        mx.stack([one.astype(mx.float32) for one in (out, count >= 2, count >= 3, *others)], axis=-1)
        for out, count in ((nobody, ever), (nobody, now), (hidden, ever))
    ]
    rows = mx.stack([used, used * (now > 0), used], axis=1)
    whole = (-1, *codes.shape[1:])
    answer = mx.broadcast_to(kept[:, None], rows.shape)
    return mx.stack(designs, axis=1).reshape(*whole, COLUMNS), rows.reshape(whole).astype(mx.float32), answer.reshape(whole).astype(mx.float32)


def mixed_many(codes: Array) -> list[list[Mixed | None]]:
    """Fit the three models of each set, [sets, games, size, clues], from ``logs.encode``. None stands for fits that the processor should do."""
    sets, games, people, clues = codes.shape
    design, used, answer = _design(mx.array(codes.astype(np.int32)))
    fits = 3 * sets
    zeros = mx.zeros((fits, 2))
    state = _Fits(
        mx.zeros((fits, COLUMNS)),
        mx.zeros((fits, games, people)),
        mx.zeros((fits, games, clues)),
        mx.broadcast_to(mx.array([1.0, 0.5]), (fits, 2)),
        zeros,
        zeros,
        mx.zeros((fits, COLUMNS)),
        mx.zeros(fits, mx.bool_),
    )
    for step in range(ROUNDS):
        state = _Fits(*_improve(mx.array(step), design, used, answer, *state))
        mx.async_eval(*state)
        if step >= 10 and step % 2 == 0 and bool(state.settled.all()):
            break
    slope, person, clue, variances, _, _, error, settled = (np.array(column).astype(float) for column in state)
    found: list[list[Mixed | None]] = []
    for number in range(sets):
        mine: list[Mixed | None] = []
        for model in range(3):
            fit, first = 3 * number + model, 0 if model == 2 else 1  # Only the third asks about people out of sight.
            fine = settled[fit] and np.all(error[fit, first:] < UNSURE) and np.isfinite(slope[fit]).all()
            pair = (float(variances[fit, 0]), float(variances[fit, 1]))
            mine.append(Mixed(slope[fit, first:], error[fit, first:], person[fit], clue[fit], pair) if fine else None)
        found.append(mine)
    return found

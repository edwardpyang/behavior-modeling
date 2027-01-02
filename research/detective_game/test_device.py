"""Everything here is made up. Without a GPU, MLX runs the same code on the processor, only slowly."""

import json
from dataclasses import replace

import detective_game
import game_speed
import numpy as np
import pytest
import test_detective_game as usual
from again import GROUPS, NOT_FITTED, Again, ask, repeat_batches
from game_speed import PLAYER, made_up
from games import LENGTH, Seats, read_games, seats
from logs import WORDS, Log, encode, keys_of, unpack
from persuade import LIKED, answer, filings, mixed, models, sight
from players import Drift, play
from scipy import stats

from socialsim.repeat import repeat

mx = pytest.importorskip("mlx.core")
import device  # noqa: E402

BUSY = PLAYER._replace(
    looks=replace(PLAYER.looks, fades=4 * PLAYER.looks.fades),
    level=np.r_[0.5, np.linspace(-0.5, 0.5, 8)],
    back=(4 * PLAYER.back[0], PLAYER.back[1]),
    leave=(4 * PLAYER.leave[0], PLAYER.leave[1]),
    return_=8 * PLAYER.return_,
    effect=(0.7, 0.4),
    ratio=2.0,
)


def device_play(places, player, generator):
    """Do what ``play`` does, on the device."""
    (log,) = device.play_many(places, player, keys_of([generator]))
    return unpack(places, log, generator)


def four(games, clues, seed=1):
    """Return games of four people who all see each other."""
    near = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    begins = np.random.default_rng(seed).random((games, 4, clues)) < 0.3
    return Seats(np.tile(near, (games, 1, 1)), np.full((games, 4, 6), 4), begins, np.zeros(games, bool), np.zeros(games, bool))


def by_hand(places, player, speed, likes, part, tastes, luck):
    """Play one clue of one game after another, with lists, and return the seconds of everything that anybody does."""
    steps = lambda table, edges, wait: table[max(int(np.searchsorted(edges, wait + 0.5)) - 1, 0)]  # noqa: E731
    did, games, clues = {}, len(places.begins), places.begins.shape[2]
    for game in range(games):
        for clue in range(clues):
            begins = places.begins[game, :, clue]
            stage = ["shown" if one else "open" for one in begins]
            first = {seat: 0 for seat in range(4) if begins[seat]}
            since, before, saw = [0] * 4, [0] * 4, [[] for _ in range(4)]
            for seat in range(4):
                saw[seat] = [other for other in range(4) if other != seat and begins[other]]
            for second in range(int(LENGTH)):
                moves = []
                for seat in range(4):
                    row = 4 * game + seat
                    mine, taste = (row, clue), tastes[second // 10][row, clue]
                    if stage[seat] == "open":
                        rate = 0.0
                        for turn, other in enumerate(saw[seat]):
                            if stage[other] == "shown":
                                fades = player.looks.fades[int(first[other] > 0)]
                                rate += player.looks.worth[turn] * steps(fades, device.SINCE, second - first[other])
                        rate *= speed[mine] * player.looks.clock[second // 60]
                    elif stage[seat] == "rejected":
                        rate = steps(player.back[0], device.DELAY, second - since[seat]) * player.back[1][part[mine]] * np.exp(taste)
                        rate *= player.ratio if len(saw[seat]) > before[seat] else 1
                    elif stage[seat] == "shown":
                        kind = 0 if begins[seat] else 1
                        rate = steps(player.leave[0][kind], device.DELAY, second - since[seat]) * player.leave[1][kind][part[mine]] * np.exp(-taste)
                    else:
                        rate = steps(player.return_, device.DELAY, second - since[seat])
                    chance = 1 - np.exp(-rate / 60)
                    if luck[second][mine] >= chance:
                        continue
                    did.setdefault((game, seat, clue), []).append(second)
                    if stage[seat] == "open":
                        odds = likes[mine] + player.level[1 + second // 60] + taste + player.level[0] * any(begins[other] for other in saw[seat])
                        odds += player.effect[0] * (len(saw[seat]) >= 2) + player.effect[1] * (len(saw[seat]) >= 3)
                        moves.append((seat, "shown" if luck[second][mine] < chance / (1 + np.exp(-odds)) else "rejected"))
                        before[seat] = len(saw[seat])
                    else:
                        moves.append((seat, "gone" if stage[seat] == "shown" else "shown"))
                for seat, to in moves:
                    stage[seat], since[seat] = to, second + 1
                    if to == "shown" and seat not in first:
                        first[seat] = second + 1
                        for other in range(4):
                            if other != seat:
                                saw[other].append(seat)
    return did


@pytest.mark.parametrize("drift", [Drift(0, True), Drift(1.5, True), Drift(1.5, False)])
def test_everyone_does_what_a_plain_loop_says(drift):
    """Both get the same random numbers, so what happens must be the same, to the second."""
    places, player = four(3, 15), BUSY._replace(drift=drift)
    keys = keys_of([np.random.default_rng(number) for number in (5, 6)])
    luck = np.random.default_rng(7).random((int(LENGTH), 2, 12, 15), dtype=np.float32)
    logs = device.play_many(places, player, keys, lambda second: luck[second])
    every = device._split(mx.array(keys), 2 + int(LENGTH))
    people = [np.array(column) for column in device._people(places.begins.shape, player, every[:, 0])]
    drifts = device._drifts(places, player, device._seats(places), every[:, 1])
    tastes = [np.broadcast_to(np.array(next(drifts)), (2, 12, 15)) for _ in range(48)]
    kinds = set()
    for number, log in enumerate(logs):
        speed, likes, part = (column[number] for column in people)
        wanted = by_hand(places, player, speed, likes, part, [taste[number] for taste in tastes], luck[:, number])
        made = unpack(places, log, np.random.default_rng(1))
        got = {}
        for spot in np.ndindex(places.begins.shape):
            times = [*made.on[spot], *made.off[spot]] + ([] if places.begins[spot] or made.kept[spot] else [made.decided[spot]])
            mine = sorted(int(time) for time in times if np.isfinite(time) and time > 0)
            if mine:
                got[spot] = mine
                kinds.add((bool(places.begins[spot]), bool(made.kept[spot]), min(len(mine), 4)))
        assert got == wanted
    assert len(kinds) >= 10  # Clues from the start, kept and rejected ones, each with up to four changes or more.


def test_what_a_log_says():
    """One person begins with a clue, one keeps it, one rejects it and takes it back, and one rejects it for good."""
    places = four(1, 1)._replace(begins=np.array([[[True], [False], [False], [False]]]))
    bits = np.zeros((4, WORDS), np.uint32)
    for person, seconds in enumerate([(31, 32, 479), (0, 64), (100, 200, 300), (5,)]):
        for second in seconds:
            bits[person, second // 32] |= np.uint32(1 << second % 32)
    made = unpack(places, Log.pack(bits, np.array([[[False], [True], [False], [False]]])), np.random.default_rng(1))
    floor = lambda values: [int(value) if np.isfinite(value) else None for value in np.ravel(values)]  # noqa: E731
    assert floor(made.decided) == [None, 0, 100, 5]
    assert floor(made.back) == [None, None, 200, None]
    assert [floor(row) for row in made.on[0, :, 0]] == [[0, 32], [0, None], [200, None], [None, None]]
    assert [floor(row) for row in made.off[0, :, 0]] == [[31, 479], [64, None], [300, None], [None, None]]
    assert made.on[0, 0, 0, 0] == 0
    assert made.on[0, 1, 0, 0] == made.decided[0, 1, 0]
    assert made.on[0, 2, 0, 0] == made.back[0, 2, 0]


@pytest.mark.parametrize(
    "check", [usual.test_simulated_games_keep_to_the_rules, usual.test_rates_are_those_that_were_asked_for], ids=["rules", "rates"]
)
def test_what_holds_for_play_holds_here(check, monkeypatch):
    monkeypatch.setattr(usual, "play", device_play)
    check(made_up(12))


@pytest.mark.parametrize("shape", [0.3, 2.0, 1e4])
def test_speeds_have_gamma_distributions(shape):
    """Look them up at known quantiles, far into both tails."""
    spots = np.linspace(-5, 5, 2001)
    wanted = np.where(spots < 0, stats.gamma.ppf(stats.norm.cdf(spots), shape), stats.gamma.isf(stats.norm.sf(spots), shape)) / shape
    assert np.array(device._gamma(mx.array(spots, mx.float32), shape)) == pytest.approx(wanted, rel=2e-4, abs=1e-12)


def test_people_differ_as_asked():
    """People and clues have one effect each, in each set, and sets have nothing in common."""
    shape = games, size, clues = 40, 20, 80
    player = PLAYER._replace(private=0.0, variances=(0.8, 0.4), alike=(0.6, -0.5))
    keys = mx.array(keys_of([np.random.default_rng(number) for number in range(4)]))
    speed, likes, part = (np.array(column).reshape(4, *shape) for column in device._people(shape, player, keys))
    for values in (np.log(speed), likes):  # A sum of both effects, so nothing is left without them.
        rest = values - values.mean(3, keepdims=True) - values.mean(2, keepdims=True) + values.mean((2, 3), keepdims=True)
        assert np.abs(rest).max() < 1e-4
    person, clue = likes.mean(3), likes.mean(2)
    assert person.var() - clue.var(2).mean() / clues == pytest.approx(0.8, rel=0.1)
    assert clue.var() == pytest.approx(0.4 + 0.8 / size, rel=0.1)
    assert speed.mean() == pytest.approx(1, abs=0.05)
    # Logarithms of gamma numbers are not normal, so this is a little less than what was asked for.
    for axis, alike in ((3, 0.6), (2, -0.5)):
        fast, liked = ((values - values.mean((2, 3), keepdims=True)).mean(axis).ravel() for values in (np.log(speed), likes))
        assert np.corrcoef(fast, liked)[0, 1] == pytest.approx(alike, abs=0.08)
    between = np.corrcoef(person.reshape(4, -1))
    assert np.abs(between - np.eye(4)).max() < 0.13
    for one, mine in zip(likes, part, strict=True):  # Equal parts of each set, and not of all of them.
        assert np.array_equal(mine, np.searchsorted(np.quantile(one, np.arange(1, LIKED) / LIKED), one))
    alone = np.array(device._people(shape, player._replace(private=0.5), keys).speed).reshape(4, *shape) / speed
    assert (alone.mean(), alone.var()) == (pytest.approx(1, abs=0.01), pytest.approx(0.5, rel=0.03))


@pytest.mark.parametrize(("shared", "company"), [(True, 1), (False, 0.5)])
def test_drifts_have_the_size_and_company_that_was_asked_for(shared, company):
    places = made_up(20)
    keys = mx.array(keys_of([np.random.default_rng(number) for number in range(2)]))
    drifts = device._drifts(places, PLAYER._replace(drift=Drift(1.5, shared)), device._seats(places), keys)
    drift = np.stack([np.array(next(drifts)) for _ in range(48)], axis=-1).reshape(2, 20, 20, 80, 48)
    assert drift.std() == pytest.approx(1.5, rel=0.04)
    other = drift[:, :, places.neighbors[0, :, 0]]
    assert np.corrcoef(drift.ravel(), other.ravel())[0, 1] == pytest.approx(company, abs=0.03)
    assert np.corrcoef(drift[..., 0].ravel(), drift[..., 12].ravel())[0, 1] == pytest.approx(np.exp(-1), abs=0.06)
    assert np.corrcoef(drift[0].ravel(), drift[1].ravel())[0, 1] == pytest.approx(0, abs=0.06)


@pytest.mark.parametrize("name", ["steady", "drifting", "sparse", "undecided"])
def test_fits_are_those_of_the_processor(name):
    """To 1% of a standard error. What cannot be fitted in 32 bits is left to the processor."""
    players = {
        "steady": PLAYER,
        "drifting": PLAYER._replace(drift=Drift(2.0, False)),
        "sparse": PLAYER._replace(looks=replace(PLAYER.looks, fades=PLAYER.looks.fades / 10)),
        "undecided": PLAYER._replace(level=np.full(9, 50.0)),  # Everything is kept.
    }
    places = made_up(30)
    records = [play(places, players[name], np.random.default_rng(number)) for number in range(2)]
    found = [filings(places, record, sight(places, record)) for record in records]
    fits = device.mixed_many(np.stack([encode(one) for one in found]))
    fitted = 0
    for record, one, mine in zip(records, found, fits, strict=True):
        for (rows, design), fit in zip(models(one), mine, strict=True):
            if fit is None:
                continue
            fitted += 1
            game, person, clue = (column[rows] for column in one.spot)
            known = mixed(one.kept[rows].astype(float), design, (game, person, clue), places.begins.shape)
            assert np.abs((fit.slope - known.slope) / known.error).max() < 0.01
            assert fit.error == pytest.approx(known.error, rel=0.01)
            assert np.abs(fit.person - known.person).max() < 0.01
            assert np.abs(fit.clue - known.clue).max() < 0.01
        here, there = answer(places, record, mine), answer(places, record)
        assert here.values == pytest.approx(there.values, abs=0.01, nan_ok=True)
    assert fitted == (6 if name in ("steady", "drifting") else 0)  # The others have columns about which no row says anything.


def test_batches_and_workers_change_nothing():
    work = Again(made_up(4), (BUSY, PLAYER._replace(drift=Drift(1.0, False))), "world")
    one = repeat_batches(work, 5, workers=1, batch=5)
    two = repeat_batches(work, 5, workers=2, batch=2)
    assert np.array_equal([facts for _, facts in one], [facts for _, facts in two])
    # Fits add up numbers in the same order in any batch, but are not promised to the last digit.
    assert np.array([answers for answers, _ in one]) == pytest.approx(np.array([answers for answers, _ in two]), abs=1e-3, nan_ok=True)
    assert len({tuple(facts) for _, facts in one}) == 5
    other = repeat_batches(replace(work, name="another"), 2, workers=1, batch=2)
    assert other[0][1] != one[0][1]


def test_games_are_as_likely_as_those_of_the_processor():
    """Compare what anybody can count, and a few answers, in 40 sets from each."""
    work = Again(made_up(4), (PLAYER._replace(ratio=2.0), PLAYER._replace(drift=Drift(1.0, True))), "world")
    here, there = (np.array([facts for _, facts in runs])[:, :7] for runs in (repeat_batches(work, 40, 2, 20), repeat(work, 40)))
    error = np.sqrt((here.var(0, ddof=1) + there.var(0, ddof=1)) / 40)
    assert np.abs((here.mean(0) - there.mean(0)) / error).max() < 3.5
    assert here.std(0) / there.std(0) == pytest.approx(1, abs=0.5)


def test_everyone_needs_neighbors_who_see_them_too():
    places = four(1, 3)
    for near in (np.array([[[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 4]]]), np.array([[[1, 2, 3], [0, 2, 3], [0, 1, 3], [1, 2, 2]]])):
        with pytest.raises(ValueError, match="who see them too"):
            device.play_many(places._replace(neighbors=near), PLAYER, np.zeros((1, 2), np.uint32))


def test_command_line(tmp_path, monkeypatch, capsys):
    """The same study as without a GPU, with few games."""
    for seed in range(2):
        (tmp_path / f"block_{seed}.json").write_text(json.dumps({f"dodec_{seed}": usual.block(seed)}))
    made = play(seats(list(read_games(tmp_path))), PLAYER, np.random.default_rng(1))
    monkeypatch.setattr(detective_game, "replay", lambda games, places: made)
    monkeypatch.setattr(detective_game, "WORLDS", {detective_game.STEADY: Drift(0.0, True)})
    monkeypatch.setattr(detective_game, "tune", lambda places, real, start, generators: start)
    if not mx.is_available(mx.gpu):
        with pytest.raises(RuntimeError, match="no GPU"):
            detective_game.main([str(tmp_path), "--batch", "2"])
    monkeypatch.setattr(device, "need_gpu", lambda: None)
    saved = tmp_path / "found.json"
    detective_game.main([str(tmp_path), "--repetitions", "3", "--copies", "0", "--workers", "1", "--batch", "2", "--save", str(saved)])
    assert capsys.readouterr().out.count(" of 3, failed") == 8 * len(GROUPS)
    found = json.loads(saved.read_text())["persuasion"]
    assert found["played by"] == "device.py"
    assert len(found["worlds"][detective_game.STEADY]["answers"]) == 3


def test_fits_made_elsewhere_are_used():
    places = made_up(6)
    record = play(places, PLAYER, np.random.default_rng(1))
    known = answer(places, record)
    other = known.keeps._replace(slope=known.keeps.slope + 1)
    answers, _ = ask(places, record, ((other, None, None), NOT_FITTED, NOT_FITTED))
    assert answers[0][:2] == pytest.approx(known.values[:2] + 1)
    assert answers[0][2:5] == pytest.approx(known.values[2:5])


def test_timing_runs_with_few_games(capsys):
    """Without a GPU this shows that the script works, and nothing about speed."""
    game_speed.main(["--games", "4", "--sets", "3", "--workers", "1", "--batches", "2", "--agree", "4"])
    shown = capsys.readouterr().out
    assert shown.count("times as fast") == 1
    assert "of 18 fits left to the processor" in shown
    assert shown.count("take back: another ever showed it") == 2

"""Everything here is made up: no test needs the published records."""

import json
from dataclasses import replace

import detective_game
import numpy as np
import pytest
import statsmodels.api as sm
from again import GROUPS, ask, of_side, part, together
from detective_game import QUESTIONS, STEADY, WORLDS, compare, main
from games import LENGTH, Cases, Game, Record, Seats, cases, read_games, replay, seats
from persuade import DELAY, LIKED, _more_now, answer, mixed, sight
from players import Drift, Player, like, play, portray, tune
from repeats import CLOCK, LARGEST_SHAPE, SINCE, Fit, _shape, fit, showings, simulate, with_worth
from scipy.optimize import minimize

FADES = np.array([[0.02, 0.05, 0.1, 0.2, 0.3, 0.35, 0.35, 0.3, 0.2, 0.15, 0.08], [0.05, 0.4, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.06]])
ACTS = Fit(np.ones(3), FADES, np.linspace(0.8, 1.2, 8), 2.0, 3.0, np.ones(1), np.ones(1), 0)
SLOW = np.array([0.3, 0.1, 0.05, 0.04, 0.03, 0.03, 0.02])
ACTOR = Player(
    ACTS,
    (0.8, 0.4),
    (0.0, 0.0),
    np.r_[0.0, np.full(8, 0.8)],
    (SLOW, np.linspace(0.5, 1.5, LIKED)),
    (np.stack([2 * SLOW, SLOW]), np.tile(np.linspace(1.5, 0.5, LIKED), (2, 1))),
    SLOW,
    private=0.0,
)


def block(seed, drops=()):
    """Return the records of two games as they are published: 20 people in a ring, who also see the person across."""
    generator = np.random.default_rng(seed)
    players = {}
    for side in "tc":
        clues = generator.permutation([f"{side}clue_{number}" for number in range(80)])
        for number in range(20):
            alters = [f"{side}{other % 20}|{seed}" for other in (number - 1, number + 1, number + 10)]
            players[f"{side}{number}|{seed}"] = {
                "data.position": f"{side}{number}",
                "data.alterIDs": alters,
                "data.initialState": {"promising_leads": {"clueIDs": clues[4 * number : 4 * number + 4].tolist()}},
            }
    log = [
        {
            "name": "drop",
            "playerId": who,
            "createdAt": f"2020-07-08T14:{second // 60:02d}:{second % 60:02d}.000Z",
            "data": {"clue": clue, "dest": dest},
        }
        for second, who, clue, dest in drops
    ]
    stages = [{"name": "memo", "startTimeAt": "2020-07-08T13:59:00.000Z"}, {"name": "response", "startTimeAt": "2020-07-08T14:00:00.000Z"}]
    return {"players": players, "log": [{"name": "navigation"}, *log], "stages": stages}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    found = tmp_path_factory.mktemp("games")
    for seed in range(12):
        name = "caveman" if seed % 2 else "dodec"
        (found / f"block_{seed}.json").write_text(json.dumps({f"{name}_{seed}": block(seed)}))
    return found


@pytest.fixture(scope="module")
def places(folder):
    return seats(list(read_games(folder)))


def test_games_by_hand(tmp_path):
    """Person 0 begins with clue A. 1 and 19 see it. 1 keeps it, withdraws it and shows it again. 2 rejects it and takes it back."""
    clue = str(np.random.default_rng(0).permutation([f"tclue_{number}" for number in range(80)])[0])
    lead, dead = "promising_leads", "dead_ends"
    drops = [(30, "t1|0", clue, lead), (40, "t2|0", clue, dead), (50, "t11|0", clue, lead), (60, "t12|0", clue, lead), (70, "t2|0", clue, lead)]
    drops += [(80, "t1|0", clue, dead), (90, "t10|0", clue, dead), (100, "t3|0", clue, dead), (110, "t3|0", clue, lead), (470, "t0|0", clue, dead)]
    drops += [(105, "t3|0", clue, dead), (120, "t1|0", clue, lead), (125, "t1|0", clue, lead), (481, "t19|0", clue, lead)]
    (tmp_path / "block_0.json").write_text(json.dumps({"dodec": block(0, drops)}))
    games = list(read_games(tmp_path))
    assert [game.side for game in games] == ["linked clues", "separate clues"]
    assert not games[0].clustered
    assert [len(game.drops) for game in games] == [14, 0]
    places = seats(games)
    record = replay(games, places)
    which = sorted(f"tclue_{number}" for number in range(80)).index(clue)
    on, off = (times[0, :, which].tolist() for times in (record.on, record.off))
    never = np.inf
    assert (on[0], off[0]) == ([0, never], [470, never])
    assert (on[1], off[1]) == ([30, 120], [80, never])
    assert (on[2], on[3], on[11], on[19]) == ([70, never], [110, never], [50, never], [never, never])
    filed = {seat: (record.decided[0, seat, which], record.kept[0, seat, which], record.back[0, seat, which]) for seat in (1, 2, 3, 10, 11, 12)}
    assert filed == {
        1: (30, True, never),
        2: (40, False, 70),
        3: (100, False, 110),
        10: (90, False, never),
        11: (50, True, never),
        12: (60, True, never),
    }
    assert np.isinf(record.decided[0, [0, 19], which]).all()
    assert places.neighbors[0, 0].tolist() == [19, 1, 10]
    assert places.far[0, 0].tolist() == [2, 9, 11, 18, 20, 20]  # Four people are two steps away, and two places are not used.

    found = cases(places, record)
    rows = {
        person: (found.seen[row].tolist(), found.gone[row].tolist(), found.took[row])
        for person in range(20)
        for row in np.flatnonzero((found.person == person) & (found.clue == which))
    }
    assert rows[2] == ([30, 60, never], [80, never, never], 70)  # What 3 showed later does not count.
    assert rows[10] == ([0, 50, never], [470, never, never], never)
    assert cases(places, record, filing=True).took[np.flatnonzero((found.person == 2) & (found.clue == which))] == [40]


def test_what_was_withdrawn_is_shown_no_more():
    """The reviewer's example: A shows a clue from 0 to 5, and B from 10. Someone takes it up at 20."""
    on = np.full((1, 4, 1, 1), np.inf)
    on[0, :, 0, 0] = [0, 10, np.inf, 20]
    off = np.full_like(on, np.inf)
    off[0, 0] = 5
    begins = np.array([[[True], [False], [False], [False]]])
    others = np.array([[[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]])
    places = Seats(others, np.full((1, 4, 6), 4), begins, np.zeros(1, bool), np.zeros(1, bool))
    decided = on[..., 0]
    view = sight(places, Record(on, off, decided, np.isfinite(decided), np.full_like(decided, np.inf)))
    assert view.ever(decided)[0, 3, 0] == 2
    assert view.now(decided)[0, 3, 0] == 1
    found = cases(places, Record(on, off, decided, np.isfinite(decided), np.full_like(decided, np.inf)))
    row = np.flatnonzero(found.person == found.person.max())[0]
    assert found.gone[row].tolist() == [5, np.inf, np.inf]
    rows = showings(found, withdrawn=True)
    assert (60 * rows.time.sum((1, 2)))[rows.case == row].tolist() == pytest.approx([5, 10])
    assert rows.took[rows.case == row].tolist() == [False, True]


def test_time_at_risk_adds_up():
    seen = np.array([[0, 100.5, np.inf], [37.2, np.inf, np.inf], [470, 475, 479]])
    made = Cases(seen, np.full_like(seen, np.inf), np.array([130.25, np.inf, np.inf]), *np.zeros((3, 3), int))
    rows = showings(made)
    assert (60 * rows.time.sum((1, 2))).tolist() == pytest.approx([130.25, 29.75, 442.8, 10, 5, 1])
    assert rows.turn.tolist() == [0, 1, 0, 0, 1, 2]
    assert rows.later.tolist() == [0, 1, 1, 1, 1, 1]
    assert rows.took.tolist() == [True, True, False, False, False, False]
    assert (SINCE[rows.since[:2]], CLOCK[rows.clock[:2]])[0].tolist() == [120, 20]
    assert CLOCK[rows.clock[:2]].tolist() == [120, 120]
    assert 60 * rows.time[1, 3, 1] == pytest.approx(9.5)  # 10 to 20 seconds after 100.5, in the second minute.
    assert showings(made, (10, 30)).turn.tolist() == [0, 3, 0, 0, 1, 4]


def test_the_fit_is_the_most_likely_answer(places):
    """With people and clues alike, compare with a general optimizer on the likelihood written out."""
    alike = replace(ACTS, worth=np.array([1, 0.6, 0.3]), eager=LARGEST_SHAPE, appeal=LARGEST_SHAPE)
    drawn = simulate(places, alike, np.random.default_rng(1))
    found = fit(drawn)
    rows = showings(drawn)

    def loss(log_worth):
        worth = np.r_[1, np.exp(log_worth)]
        rate = worth[rows.turn] * found.fades[rows.later, rows.since] * found.clock[rows.clock]
        total = np.einsum("rsc,rs,c,r->", rows.time, found.fades[rows.later], found.clock, worth[rows.turn])
        return total - np.log(np.bincount(rows.case[rows.took], rate[rows.took], drawn.took.size)[drawn.took <= LENGTH]).sum()

    best = minimize(loss, np.zeros(2), method="BFGS")
    assert found.worth[1:] == pytest.approx(np.exp(best.x), rel=0.05)
    assert min(found.eager, found.appeal) > 20


@pytest.mark.parametrize("second", [0.5, 1, 1.6])
def test_known_worth_is_found(places, second):
    found = np.array([fit(simulate(places, with_worth(ACTS, second, second), np.random.default_rng(seed))).worth[1] for seed in range(8)])
    assert found.mean() == pytest.approx(second, abs=5 * found.std(ddof=1) / 8**0.5)
    assert found.std(ddof=1) / 8**0.5 < 0.08


def test_speed_is_found(places):
    """How a showing fades, and how busy each minute is, come back from simulated games."""
    found = [fit(simulate(places, ACTS, np.random.default_rng(seed))) for seed in range(6)]
    fades, clock = (np.mean([getattr(one, name) for one in found], axis=0) for name in ("fades", "clock"))
    assert fades[:, 2:] == pytest.approx(FADES[:, 2:], rel=0.25)
    assert clock == pytest.approx(ACTS.clock, rel=0.15)


def test_private_opinions_look_like_repeats_that_work_less(places):
    worth = [fit(simulate(places, ACTS, np.random.default_rng(seed), private=1.5)).worth[1] for seed in range(4)]
    assert np.mean(worth) < 0.7


def test_shapes_of_gamma_distributions():
    draws = np.random.default_rng(1).gamma(3, 1 / 3, 200_000)
    assert _shape(draws, np.log(draws)) == pytest.approx(3, rel=0.02)
    assert _shape(np.ones(5), np.zeros(5)) == LARGEST_SHAPE


def test_the_mixed_model_matches_a_plain_one():
    """With hardly any spread, it is a logistic regression. With much, check that its answer solves the equations."""
    generator = np.random.default_rng(1)
    shape = games, people, clues = 30, 20, 40
    spot = np.nonzero(generator.random(shape) < 0.6)
    design = np.column_stack([np.ones(spot[0].size), generator.random(spot[0].size) < 0.4, generator.standard_normal(spot[0].size)])
    odds = design @ np.array([0.3, 0.7, -0.5])
    plain = generator.random(odds.size) < 1 / (1 + np.exp(-odds))
    found = mixed(plain.astype(float), design, spot, shape)
    known = sm.Logit(plain, design).fit(disp=0)
    assert found.slope == pytest.approx(known.params, abs=0.01)
    assert found.error == pytest.approx(known.bse, rel=0.06)
    assert max(found.variances) < 0.03

    person, clue = generator.normal(0, 1, (games, people)), generator.normal(0, 0.7, (games, clues))
    odds = odds + person[spot[0], spot[1]] + clue[spot[0], spot[2]]
    answers = (generator.random(odds.size) < 1 / (1 + np.exp(-odds))).astype(float)
    found = mixed(answers, design, spot, shape)
    assert found.slope == pytest.approx([0.3, 0.7, -0.5], abs=0.15)
    # This method is known to find too little spread, which is why simulated players are tuned.
    assert np.all((np.array(found.variances) / (1, 0.49) > 0.6) & (np.array(found.variances) / (1, 0.49) < 1.1))
    left = answers - 1 / (1 + np.exp(-(design @ found.slope + found.person[spot[0], spot[1]] + found.clue[spot[0], spot[2]])))
    for effects, place, variance in ((found.person, spot[1], found.variances[0]), (found.clue, spot[2], found.variances[1])):
        total = np.zeros_like(effects)
        np.add.at(total, (spot[0], place), left)
        assert total == pytest.approx(effects / variance, abs=1e-3)


def games_of(places, player, number, seed=0):
    return [play(places, player, np.random.default_rng(seed + turn)) for turn in range(number)]


def average(places, player, number, seed=0):
    return np.mean([answer(places, one).values for one in games_of(places, player, number, seed)], axis=0)


def test_persuasion_is_found_if_it_is_there_and_not_if_it_is_not(places):
    nothing = average(places, ACTOR, 8)
    strong = average(places, ACTOR._replace(effect=(1.0, 0.5), ratio=3.0), 8)
    assert nothing == pytest.approx([0, 0, 0, 0, 0, 1, 1, 1], abs=0.35)
    assert strong[[0, 5]] == pytest.approx([1, 3], abs=0.6)
    assert (strong - nothing)[[0, 2, 5, 6]].min() > 0.5
    # What nobody can see does far less, though it says something about the clue.
    assert (strong - nothing)[7] < 0.5 * (strong - nothing)[5]


@pytest.mark.parametrize("shared", [True, False])
def test_tastes_that_drift_together_can_pass_for_persuasion(places, shared):
    drifting = average(places, ACTOR._replace(drift=Drift(3.0, shared), level=ACTOR.level * 2), 8)
    steady = average(places, ACTOR, 8)
    assert drifting[5] > steady[5] + 0.15
    if shared:  # Then it also shows in people out of sight.
        assert drifting[7] > steady[7] + 0.15


def test_simulated_games_keep_to_the_rules(places):
    made = play(places, ACTOR, np.random.default_rng(1))
    filed = np.isfinite(made.decided)
    begins = places.begins
    assert not filed[begins].any()
    assert filed[~begins].mean() > 0.1
    assert np.all(made.on[begins][:, 0] == 0)
    assert np.all(np.isinf(made.back[made.kept | ~filed]))
    changed = np.isfinite(made.back)
    assert changed.sum() > 20
    assert np.all(made.back[changed] > made.decided[changed])
    # People show what they kept or took back, from that moment on, until they withdraw it. Then they may show it again.
    assert np.array_equal(np.isfinite(made.on[..., 0]) & ~begins, made.kept | changed)
    assert np.array_equal(made.on[made.kept][:, 0], made.decided[made.kept])
    assert np.array_equal(made.on[changed][:, 0], made.back[changed])
    width = made.on.shape[3]
    over = np.isfinite(made.off)
    assert np.all(made.off[over] > made.on[over])
    later = np.isfinite(made.on[..., 1:])
    assert later.sum() > 20
    assert np.all(made.on[..., 1:][later] > made.off[..., : width - 1][later])
    # Nobody files a clue that no neighbor showed them before.
    first = sight(places, made).on[..., 0].min(-1)
    assert np.all(first[filed] < made.decided[filed])


def test_rates_are_those_that_were_asked_for(places):
    """Count what people do without looking at how it depends on anything."""
    fast = ACTOR._replace(
        back=(np.full(7, 0.3), np.ones(LIKED)), leave=(np.array([np.full(7, 0.2), np.full(7, 0.1)]), np.ones((2, LIKED))), return_=np.full(7, 0.4)
    )
    events, minutes = np.zeros(4), np.zeros(4)
    for made in games_of(places, fast, 6):
        no = np.isfinite(made.decided) & ~made.kept
        kinds = (
            (no, made.decided, made.back),
            (places.begins, made.on[..., 0], made.off[..., 0]),
            (~places.begins, made.on[..., 0], made.off[..., 0]),
            (places.begins, made.off[..., 0], made.on[..., 1]),
        )
        for place, (rows, begin, end) in enumerate(kinds):
            rows = rows & np.isfinite(begin)
            events[place] += np.isfinite(end[rows]).sum()
            minutes[place] += (np.minimum(end[rows], LENGTH) - begin[rows]).sum() / 60
    assert events / minutes == pytest.approx([0.3, 0.2, 0.1, 0.4], rel=0.06)


def test_drifts_have_the_size_and_company_that_was_asked_for(places):
    from players import _tastes

    for shared, company in ((True, 1), (False, 0.5)):
        drift = _tastes(places, Drift(1.5, shared), np.random.default_rng(1))
        assert drift is not None
        assert drift.std() == pytest.approx(1.5, rel=0.03)
        other = np.take_along_axis(drift, places.neighbors[:, :, 0][:, :, None, None], axis=1)
        assert np.corrcoef(drift.ravel(), other.ravel())[0, 1] == pytest.approx(company, abs=0.03)
        assert np.corrcoef(drift[..., 0].ravel(), drift[..., 12].ravel())[0, 1] == pytest.approx(np.exp(-1), abs=0.05)
    assert _tastes(places, Drift(0, True), np.random.default_rng(1)) is None


def test_changes_of_mind_by_hand():
    """Person 2 rejects every clue at 100. Another neighbor shows the first 20 from 160 to 220, and some are taken back."""
    never, clues = np.inf, 40
    begins = np.zeros((1, 4, clues), bool)
    begins[0, 0] = True
    on, off = np.full((1, 4, clues, 1), never), np.full((1, 4, clues, 1), never)
    on[0, 0] = 0
    on[0, 1, :20], off[0, 1, :20] = 160, 220
    decided, back, kept = np.full((1, 4, clues), never), np.full((1, 4, clues), never), np.zeros((1, 4, clues), bool)
    decided[0, 1, :20], kept[0, 1, :20] = 160, True
    decided[0, 2] = 100
    back[0, 2, :5], back[0, 2, 5:8], back[0, 2, 20:25] = 190, 250, 190
    others = np.array([[[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]])
    places = Seats(others, np.full((1, 4, 6), 4), begins, np.zeros(1, bool), np.zeros(1, bool))
    record = Record(on, off, decided, kept, back)
    found = answer(places, record)
    assert (found.again, found.changed) == (20, 8)
    more = _more_now(sight(places, record), (np.zeros(2, int), np.full(2, 2), np.array([0, 30])), np.full(2, 100.0))
    assert np.flatnonzero(more[0]).tolist() == list(range(160, 220))
    assert not more[1].any()


def test_ratios_by_hand():
    from persuade import _ratio

    parts, places = np.array([0, 0, 1]), np.array([2, 2, 2])
    usual, extra = np.zeros((3, DELAY.size - 1)), np.zeros((3, DELAY.size - 1))
    usual[:, 2], extra[:, 2] = [1, 3, 2], [1, 0, 1]
    # In the first part 2 changes in 4 minutes, so half a change is expected in 1. In the second none is.
    assert _ratio(parts, places, np.array([True, True, False]), usual, np.array([True, False, False]), extra) == pytest.approx(2)
    assert np.isnan(_ratio(parts, places, np.zeros(3, bool), usual, np.ones(3, bool), extra))


def test_what_cannot_be_estimated_is_never_significant(places):
    null = np.arange(99.0)
    assert np.isnan(compare(np.nan, null)["p"])
    assert np.isnan(compare(1.0, np.full(9, np.nan))["p"])
    found = compare(97.5, null)
    assert (found["p"], found["null"], found["failed"]) == (pytest.approx(0.02), 49, 0)
    assert compare(-1, null)["p"] == 1
    gaps = compare(200.0, np.r_[null, np.full(11, np.nan)])
    assert gaps["p"] == pytest.approx(12 / 111)  # Failures count against the answer.
    assert gaps["failed"] == pytest.approx(0.1)
    # Nobody rejects anything, and no clue is seen twice.
    made = play(places, ACTOR._replace(level=np.full(9, 50.0)), np.random.default_rng(1))
    assert np.isnan(answer(places, made).values[5:]).all()
    alone = made._replace(decided=np.where(np.cumsum(np.isfinite(made.decided), axis=1) == 1, made.decided, np.inf))
    alone = alone._replace(on=np.where(places.begins[..., None], made.on, np.inf), kept=alone.kept & np.isfinite(alone.decided))
    assert np.isnan(answer(places, alone).values[:4]).all()


def test_tuning_finds_what_was_hidden(places):
    """Players with other habits are moved to those of made-up real ones, and no persuasion is put into them."""
    hidden = ACTOR._replace(variances=(1.5, 0.8), back=(2 * SLOW, ACTOR.back[1]), private=0.6, ratio=2.0)
    real = portray(places, play(places, hidden, np.random.default_rng(5)))
    found = tune(places, real, like(real), lambda turn: np.random.default_rng(100 + turn), rounds=6, sets=2)
    assert (found.ratio, found.effect) == (1, (0, 0))
    again = [portray(places, one) for one in games_of(places, found, 6, 300)]
    assert np.mean([one.found.keeps.variances for one in again], axis=0) == pytest.approx(real.found.keeps.variances, rel=0.3)
    for name, rel in (("kept", 0.15), ("filed", 0.15)):
        assert np.mean([getattr(one.habits, name).sum() for one in again]) == pytest.approx(getattr(real.habits, name).sum(), rel=rel)
    wanted, got = (
        real.habits.back[0].sum() / real.habits.back[1].sum(),
        np.mean([one.habits.back[0].sum() / one.habits.back[1].sum() for one in again]),
    )
    assert got == pytest.approx(wanted, rel=0.3)


def test_tuning_corrects_every_rate(places):
    """Start from players who do everything half as often as the real ones."""
    real = portray(places, play(places, ACTOR, np.random.default_rng(5)))
    start = like(real)
    half = start._replace(back=(start.back[0] / 2, start.back[1]), leave=(start.leave[0] / 2, start.leave[1]), return_=start.return_ / 2)
    found = tune(places, real, half, lambda turn: np.random.default_rng(100 + turn), rounds=3, sets=2)
    assert np.median(found.back[0] / half.back[0]) > 1.4
    assert np.median(found.leave[0] / half.leave[0]) > 1.4
    assert np.median(found.return_ / half.return_) > 1.4


def test_neighbors_are_not_out_of_sight():
    """In groups of four who all see each other, a neighbor's neighbors are neighbors."""
    people = [str(number) for number in range(20)]
    near = {person: [other for other in people if other != person and int(other) // 4 == int(person) // 4] for person in people}
    game = Game("x", "linked clues", True, near, {person: {person} for person in people}, [])
    assert np.all(seats([game]).far == 20)


def test_sides_are_put_back_in_their_places(places):
    made = play(places, ACTOR, np.random.default_rng(1))
    sides = [of_side(places.linked, name) for name in GROUPS[1:]]
    parts = [part(places, made, mine)[1] for mine in sides]
    parts[0] = parts[0]._replace(on=parts[0].on[..., :1], off=parts[0].off[..., :1])
    back = together(sides, parts)
    assert np.array_equal(back.decided, made.decided)
    assert np.array_equal(back.on[sides[1]], made.on[sides[1]])
    assert np.isinf(back.on[sides[0]][..., 1:]).all()
    assert len(ask(places, made)[0]) == 3


def test_command_line(tmp_path, monkeypatch, capsys):
    """These records hold no decisions, so give the command made-up ones."""
    folder = tmp_path / "games"
    folder.mkdir()
    for seed in range(6):
        (folder / f"block_{seed}.json").write_text(json.dumps({f"dodec_{seed}": block(seed)}))
    made = play(seats(list(read_games(folder))), ACTOR, np.random.default_rng(1))
    monkeypatch.setattr(detective_game, "replay", lambda games, places: made)
    monkeypatch.setattr(detective_game, "PRIVATE", (0.0, 1.0))
    monkeypatch.setattr(detective_game, "WORLDS", {name: WORLDS[name] for name in (STEADY, "the whole game drifts, by 1")})
    monkeypatch.setattr(detective_game, "tune", lambda places, real, start, generators: start)
    main([str(folder), "--repetitions", "3", "--drifting", "2", "--copies", "2", "--workers", "1", "--save", str(tmp_path / "found.json")])
    shown = capsys.readouterr().out
    assert "12 games, 240 people" in shown
    assert shown.count("private opinions") == 3
    assert shown.count(QUESTIONS[5]) == 3
    assert shown.count(" of 3, failed") == 24
    found = json.loads((tmp_path / "found.json").read_text())["persuasion"]
    assert [len(world["answers"]) for world in found["worlds"].values()] == [3, 2]

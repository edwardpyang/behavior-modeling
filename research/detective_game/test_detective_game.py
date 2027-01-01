"""Everything here is made up: no test needs the published records."""

import json
from dataclasses import replace

import detective_game
import numpy as np
import pytest
from detective_game import compare, main
from games import LENGTH, Cases, Decisions, decisions, read_games, replay
from persuade import DELAY, LIKED, Keeping, Player, estimate, keeping, liking, minds, part, play
from repeats import CLOCK, LARGEST_SHAPE, SINCE, Fit, _shape, fit, showings, simulate, with_worth, world
from scipy.optimize import minimize

FADES = np.array([[0.02, 0.05, 0.1, 0.2, 0.3, 0.35, 0.35, 0.3, 0.2, 0.15, 0.08], [0.05, 0.4, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.06]])
ACTS = Fit(np.ones(3), FADES, np.linspace(0.8, 1.2, 8), 2.0, 3.0, np.ones(1), np.ones(1), 0)
LIKES = Keeping(np.zeros(2), np.zeros(2), np.r_[0.0, np.full(8, 0.8)], np.zeros(1), np.zeros(1), (0.8, 0.4))
RATES = np.outer(np.linspace(0.5, 1.5, LIKED), [0.3, 0.1, 0.05, 0.04, 0.03, 0.03, 0.02])
ACTOR = Player(ACTS, LIKES, RATES)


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
    return world(list(read_games(folder)))


def test_games_by_hand(tmp_path):
    """Person 0 begins with clue A. 1 and 19 see it. 1 keeps it at 30 seconds, 2 rejects it and takes it back after 3 shows it."""
    clue = str(np.random.default_rng(0).permutation([f"tclue_{number}" for number in range(80)])[0])
    lead, dead = "promising_leads", "dead_ends"
    drops = [(30, "t1|0", clue, lead), (40, "t2|0", clue, dead), (50, "t11|0", clue, lead), (60, "t12|0", clue, lead), (70, "t2|0", clue, lead)]
    drops += [(80, "t1|0", clue, dead), (90, "t10|0", clue, dead), (100, "t3|0", clue, dead), (110, "t3|0", clue, lead), (480, "t0|0", clue, dead)]
    drops += [(105, "t3|0", clue, dead), (120, "t1|0", clue, lead)]  # Rejected twice, and shown for a second time.
    (tmp_path / "block_0.json").write_text(json.dumps({"dodec": block(0, drops)}))
    linked, separate = read_games(tmp_path)
    assert (linked.side, separate.side) == ("linked clues", "separate clues")
    assert not linked.clustered
    assert (len(linked.drops), len(separate.drops)) == (12, 0)
    found = {person.split("|")[0]: shown for (person, name), shown in replay(linked).items() if name == clue}
    assert found["t1"] == ([0], 30)
    assert found["t19"] == ([0], np.inf)
    assert found["t10"] == ([0, 50], np.inf)
    # 2 sees 1, 3 and 12. Only what they showed before 2 took it up counts.
    assert found["t2"] == ([30, 60], 70)
    assert found["t3"] == ([70], 110)
    assert found["t11"] == ([30], 50)
    assert "t0" not in found
    made = decisions([linked])
    rows = {tuple(row[:1]): row for row in zip(made.decided, made.kept, made.back, made.seen.tolist(), strict=True) if np.isfinite(row[0])}
    assert rows[(40.0,)] == (40, False, 70, [30, 60, 110])
    assert rows[(90.0,)] == (90, False, np.inf, [0, 50, np.inf])
    assert rows[(100.0,)] == (100, False, 110, [70, np.inf, np.inf])
    assert rows[(30.0,)] == (30, True, np.inf, [0, 50, 70])
    assert len(rows) == 6


def test_time_at_risk_adds_up():
    seen = np.array([[0, 100.5, np.inf], [37.2, np.inf, np.inf], [470, 475, 479]])
    made = Cases(seen, np.array([130.25, np.inf, np.inf]), *np.zeros((5, 3), int))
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


def test_persuasion_is_found_if_it_is_there_and_not_if_it_is_not(places):
    strong = ACTOR._replace(keeps=LIKES._replace(effect=np.array([1.0, 0.5])), ratio=3.0)
    answers = {}
    for name, truth in (("nothing", ACTOR), ("strong", strong)):
        made = [play(places, truth, np.random.default_rng(seed)) for seed in range(5)]
        answers[name] = np.array([[*player.keeps.effect, changes.ratio] for player, changes in map(estimate, made)])
    assert answers["nothing"].mean(0) == pytest.approx([0, 0, 1], abs=0.35)
    assert answers["strong"][:, 0].mean() == pytest.approx(1, abs=0.3)
    assert answers["strong"][:, 2].mean() == pytest.approx(3, abs=0.9)
    assert (answers["strong"].mean(0) - answers["nothing"].mean(0) > [0.6, 0, 1]).all()


def test_speed_and_liking_can_go_together(places):
    """Estimates of a clue rest on few people, so they show less of a correlation than there is."""
    found = []
    for both in (-0.9, 0.9):
        made = [play(places, ACTOR._replace(alike=(both, both)), np.random.default_rng(seed)) for seed in range(3)]
        found.append(np.mean([estimate(one)[0].alike for one in made], axis=0))
    against, along = found
    assert np.all(along - against > [0.6, 0.15])


def test_games_to_compare_with_have_no_persuasion(places):
    strong = ACTOR._replace(keeps=LIKES._replace(effect=np.array([1.5, 0.5])), ratio=4.0)
    found = detective_game.persuasion("all", places, play(places, strong, np.random.default_rng(1)), 4, 2)
    null = np.mean(found["null"], axis=0)
    assert found["real"][0] > 1 > 0.5 > abs(null[0])
    assert found["real"][2] > 2.5 > 1.6 > null[2]


def test_simulated_games_keep_to_the_rules(places):
    made = play(places, ACTOR, np.random.default_rng(1))
    filed = np.isfinite(made.decided)
    assert filed.mean() > 0.3
    assert np.all(made.seen[filed, 0] < made.decided[filed])
    assert np.all(made.back[made.kept | ~filed] == np.inf)
    changed = np.isfinite(made.back)
    assert changed.sum() > 20
    assert np.all(made.back[changed] > made.decided[changed])
    taken = simulate(places, ACTS, np.random.default_rng(1))
    assert np.all(np.where(np.isfinite(taken.seen), taken.seen, 0) < taken.took[:, None])
    # Everyone begins with four clues that three neighbors see.
    assert (taken.seen[:, 0] == 0).sum() == 24 * 20 * 4 * 3


def test_changes_of_mind_by_hand():
    """Four people reject a clue at second 100. Two then see another neighbor at 160."""
    seen = np.array([[0, np.inf, np.inf], [0, np.inf, np.inf], [0, 160, np.inf], [50, 160, np.inf]])
    back = np.array([130, np.inf, 170, np.inf])
    numbers = np.arange(4)
    made = Decisions(seen, np.full(4, 100.0), np.zeros(4, bool), back, numbers, numbers, numbers, np.zeros(4, bool))
    found = minds(made, np.zeros(4, int))
    assert (found.rejected, found.shown_again, found.changed) == (4, 2, 1)
    # Before another showing: one change after 30 seconds, and 7.5 minutes of waiting, by delay.
    waits = np.array([4 * 5, 4 * 10, 4 * 15, 3 * 30, 60, 120, 140]) / 60
    place = np.searchsorted(DELAY, 30) - 1
    assert found.rates[0] == pytest.approx(np.eye(7)[place] / waits[place])
    assert found.usual == 0  # Nobody changed their mind that late without it.


def test_the_effect_of_neighbors_matches_plain_counts():
    """Without differences between people or clues, the log odds are those of a table."""
    generator = np.random.default_rng(4)
    size = 20_000
    count = generator.integers(1, 4, size)
    seen = np.where(np.arange(3) < count[:, None], np.c_[generator.integers(0, 2, size), np.ones((size, 2))], np.inf)
    kept = generator.random(size) < np.array([0.5, 0.6, 0.8])[count - 1]
    numbers = np.arange(size)
    made = Decisions(seen, np.full(size, 30.0), kept, np.full(size, np.inf), numbers % 400, numbers // 20, numbers * 0, kept)
    found = keeping(made._replace(decided=np.resize(np.arange(8) * 60 + 30.0, size)))
    share = np.array([kept[count == number].mean() for number in (1, 2, 3)])
    assert found.effect == pytest.approx(np.diff(np.log(share / (1 - share))), abs=0.02)
    assert found.error == pytest.approx([0.035, 0.037], abs=0.004)
    assert max(found.variances) < 0.05
    assert np.bincount(liking(made, found)).size <= LIKED


def test_what_no_record_shows_gets_an_enormous_error(places):
    made = play(places, ACTOR, np.random.default_rng(1))
    found = keeping(made._replace(seen=np.where(np.arange(3) < 2, made.seen, np.inf)))
    assert found.effect[1] == pytest.approx(0, abs=1e-6)
    assert found.error[1] > 100
    assert found.error[0] < 1


def test_parts_are_numbered_anew(places):
    made = play(places, ACTOR, np.random.default_rng(1))
    half = part(made, made.linked)
    assert half.linked.all()
    assert half.person.max() + 1 == 12 * 20
    assert np.array_equal(half.decided, made.decided[made.linked])


def test_comparisons_by_hand():
    null = np.column_stack([np.arange(99.0), np.zeros(99)])
    first, second = compare([97.5, -1.0], null)
    assert first["p"] == pytest.approx(0.02)
    assert first["null"] == 49
    assert second["p"] == 1


def test_command_line(tmp_path, monkeypatch, capsys):
    """These records hold no decisions, so give the command made-up ones."""
    folder = tmp_path / "games"
    folder.mkdir()
    for seed in range(4):
        (folder / f"block_{seed}.json").write_text(json.dumps({f"dodec_{seed}": block(seed)}))
    places = world(list(read_games(folder)))
    made, taken = play(places, ACTOR, np.random.default_rng(1)), simulate(places, ACTS, np.random.default_rng(1))
    monkeypatch.setattr(detective_game, "decisions", lambda games: made)
    monkeypatch.setattr(detective_game, "cases", lambda games: taken)
    monkeypatch.setattr(detective_game, "PRIVATE", (0.0, 1.0))
    main([str(folder), "--repetitions", "2", "--copies", "2", "--workers", "1", "--save", str(tmp_path / "found.json")])
    shown = capsys.readouterr().out
    assert "games 8, people 160" in shown
    assert shown.count("private opinions") == 3
    assert shown.count("change their mind") == 3
    assert len(json.loads((tmp_path / "found.json").read_text())["persuasion"]["all"]["null"]) == 2

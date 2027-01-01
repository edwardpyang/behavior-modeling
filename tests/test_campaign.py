from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest
import statsmodels.api as sm

from socialsim import (
    Campaign,
    CampaignDraw,
    DailyEdges,
    ExposureTable,
    Network,
    exposure_table,
    fit_trend,
    repeated_response,
    rng,
    run_outbreaks,
    share_reached,
)
from socialsim.epidemic import NEVER

DAYS, PEOPLE = 8, 24
WORLD = np.random.default_rng(6)
TOWN = Network(("a", "b"), np.arange(PEOPLE) % 2, WORLD.random((DAYS, PEOPLE)) < 0.9, np.array([[0.15, 0.08], [0.08, 0.2]]), 0.4)
PLAIN = Campaign(TOWN, np.array([0.3]), 2)
RISING = np.array([0.05, 0.2, 0.6])
CAMPAIGNS = {
    "every exposure alike": PLAIN,
    "several needed": replace(PLAIN, response=RISING),
    "losing interest": replace(PLAIN, response=RISING[::-1]),
    "willingness": replace(PLAIN, willingness=WORLD.gamma(1, 1, PEOPLE).round(1)),
    "ads": replace(PLAIN, starters=0, ads=np.linspace(0.2, 0, DAYS)),
    "attention": replace(PLAIN, attention=0.5),
    "records": replace(PLAIN, recorded=0.4),
    "shown for two days": replace(PLAIN, response=np.array([0.6]), shows=2),
    "named starters": replace(PLAIN, starters=np.array([3, 7])),
    "all at once": Campaign(
        TOWN,
        RISING,
        np.array([3, 7]),
        willingness=WORLD.gamma(1, 1, PEOPLE),
        ads=np.full(DAYS, 0.1),
        attention=0.7,
        recorded=0.6,
        shows=3,
    ),
}


def one_by_one(campaign, generator):
    """Go through a campaign one exposure at a time, with plain Python and the definitions alone."""
    days, size = campaign.network.present.shape
    edges = campaign.network.draw(generator)
    meets = defaultdict(list)
    for day, left, right in zip(edges.day.tolist(), edges.left.tolist(), edges.right.tolist(), strict=True):
        meets[day, left].append(right)
        meets[day, right].append(left)
    first = campaign.starters
    taken = dict.fromkeys(generator.permutation(size)[:first].tolist() if isinstance(first, int) else first.tolist(), 0)
    source, contacts, noticed = {}, [0] * size, [0] * size
    for day in range(days):
        new = {}
        for person in range(size):
            if person in taken:
                continue
            events = [
                other
                for other in meets[day, person]
                if other in taken and 1 <= day - taken[other] <= (campaign.shows if campaign.shows is not None else days)
            ]
            if campaign.ads is not None and campaign.network.present[day, person] and generator.random() < campaign.ads[day]:
                events.append(None)
            generator.shuffle(events)
            for other in events:
                takes = False
                if other is None or generator.random() < campaign.attention:
                    noticed[person] += 1
                    chance = campaign.response[min(noticed[person], len(campaign.response)) - 1]
                    if campaign.willingness is not None:
                        chance = 1 - (1 - chance) ** campaign.willingness[person]
                    takes = generator.random() < chance
                if other is not None and (takes or generator.random() < campaign.recorded):
                    contacts[person] += 1
                if takes:
                    new[person] = day
                    if other is not None:
                        source[person] = other
                    break
        taken |= new
    return CampaignDraw(
        np.array([taken.get(person, NEVER) for person in range(size)]),
        np.array([source.get(person, NEVER) for person in range(size)]),
        np.array(contacts),
        np.array(noticed),
    )


def seen(draw):
    """Return many numbers about one campaign: who and when, from whom, and how often."""
    by_day = np.bincount(draw.taken[draw.taken != NEVER], minlength=DAYS)
    table = np.zeros((2, 2, 8))
    counts = np.minimum(np.array([draw.contacts, draw.noticed]), 7)
    for row in range(2):
        np.add.at(table, (row, (draw.source != NEVER).astype(int), counts[row]), 1)
    from_whom = np.bincount(draw.source[draw.source != NEVER], minlength=PEOPLE)
    return np.r_[by_day, by_day.sum() ** 2, table.ravel(), from_whom, draw.taken != NEVER, (draw.contacts * draw.noticed).sum()].astype(float)


@pytest.mark.parametrize("name", CAMPAIGNS)
def test_draws_agree_with_going_through_every_exposure(name):
    campaign, number = CAMPAIGNS[name], 2500
    found = np.array([seen(campaign.draw(rng.stream(1, turn, name))) for turn in range(number)])
    by_hand = np.array([seen(one_by_one(campaign, rng.stream(2, turn, name))) for turn in range(number)])
    gap = found.mean(0) - by_hand.mean(0)
    error = ((found.var(0) + by_hand.var(0)) / number) ** 0.5
    # About a hundred numbers for each of ten campaigns. Rare ones are not normal, so a little is added.
    assert np.all(np.abs(gap) < 4.8 * error + 3 / number)
    assert found[:, :DAYS].sum(1).mean() > 3


def path(*pairs, days, people):
    day, left, right = np.array(sorted(pairs)).T
    return DailyEdges(day, left, right, n_days=days, n_people=people)


def everyone(people, days):
    return Network(("all",), np.zeros(people, int), np.ones((days, people), bool), np.zeros((1, 1)))


def test_it_passes_from_person_to_person_a_day_later():
    chain = path((0, 0, 1), (1, 1, 2), (1, 0, 1), (2, 1, 2), (3, 1, 2), days=4, people=3)
    drawn = Campaign(everyone(3, 4), np.array([1.0]), np.array([0])).spread(chain, np.random.default_rng(1))
    # Person 0 shows it from day 1 and person 1 from day 2.
    assert drawn.taken.tolist() == [0, 1, 2]
    assert drawn.source.tolist() == [NEVER, 0, 1]
    assert drawn.contacts.tolist() == drawn.noticed.tolist() == [0, 1, 1]


@pytest.mark.parametrize("needed", [1, 2, 3, 4, 5])
def test_it_takes_exactly_the_exposures_that_are_needed(needed):
    """Person 3 meets two people on day 1, one on day 2 and two on day 3."""
    meets = path((1, 0, 3), (1, 1, 3), (2, 0, 3), (3, 1, 3), (3, 2, 3), days=4, people=4)
    response = np.r_[np.zeros(needed - 1), 1]
    drawn = Campaign(everyone(4, 4), response, np.arange(3)).spread(meets, np.random.default_rng(1))
    assert drawn.taken[3] == [1, 1, 2, 3, 3][needed - 1]
    assert drawn.noticed[3] == drawn.contacts[3] == needed


def test_people_who_are_not_willing_never_take_it_up():
    willing = np.arange(PEOPLE) % 2
    drawn = replace(PLAIN, response=np.array([1.0]), starters=np.array([1]), willingness=willing, ads=np.ones(DAYS)).draw(np.random.default_rng(1))
    assert np.array_equal(drawn.taken != NEVER, willing == 1)
    assert share_reached(drawn) == 0.5


def test_ads_reach_only_those_who_are_there():
    drawn = replace(PLAIN, response=np.array([1.0]), starters=0, ads=np.eye(1, DAYS, 2)[0]).draw(np.random.default_rng(1))
    assert np.array_equal(drawn.taken == 2, TOWN.present[2])


def test_the_campaign_does_not_change_who_meets():
    edges = TOWN.draw(rng.stream(1, 0, "x"))
    generator = rng.stream(1, 0, "x")
    TOWN.draw(generator)
    again = PLAIN.spread(edges, generator)
    assert all(np.array_equal(one, other) for one, other in zip(again, PLAIN.draw(rng.stream(1, 0, "x")), strict=True))


def test_contacts_of_people_who_are_not_there_are_refused():
    with pytest.raises(ValueError, match="cover"):
        PLAIN.spread(path((0, 0, 1), days=DAYS, people=PEOPLE + 1), np.random.default_rng(1))


def test_the_table_by_hand():
    drawn = CampaignDraw(
        taken=np.array([0, 3, 4, NEVER, NEVER, 2]),
        source=np.array([NEVER, 0, 1, NEVER, NEVER, NEVER]),  # The last one took it up after an ad.
        contacts=np.array([0, 1, 3, 2, 0, 1]),
        noticed=np.zeros(6, int),
    )
    table = exposure_table(drawn)
    assert table.exposed.tolist() == [[4, 2, 1]]
    assert table.took.tolist() == [[1, 0, 1]]
    split = exposure_table(drawn, np.array([0, 0, 1, 0, 1, 1]), 3)
    assert split.exposed.tolist() == [[2, 1, 0], [2, 1, 1], [0, 0, 0]]
    assert split.took.tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 0]]


def test_the_table_finds_the_response():
    network = Network(("all",), np.zeros(1500, int), np.ones((20, 1500), bool), np.array([[3 / 1500]]))
    campaign = Campaign(network, np.array([0.05, 0.1, 0.3, 0.02]), 50)
    tables = [exposure_table(campaign.draw(rng.stream(1, turn, "x"))) for turn in range(40)]
    exposed, took = (np.sum([part[0, :4] for part in parts], axis=0) for parts in zip(*tables, strict=True))
    assert exposed.min() > 1000
    assert np.all(np.abs(took / exposed - campaign.response) < 5 * (campaign.response / exposed) ** 0.5)


def test_repeated_response():
    assert repeated_response(0.2, 0, 3) == pytest.approx([0.2] * 3)
    assert repeated_response(0.2, 1, 3) == pytest.approx([0.2, 1 - 0.8**2, 1 - 0.8**3])
    assert np.all(np.diff(repeated_response(0.2, -0.5)) < 0)


@pytest.mark.parametrize("trend", [-0.7, 0, 0.4, 1.2])
def test_the_fit_matches_statsmodels(trend):
    generator = np.random.default_rng(3)
    exposed = np.array([[4000, 2500, 1200, 500, 100, 7], [900, 300, 200, 0, 0, 0], [50, 10, 0, 0, 0, 0]])
    took = generator.binomial(exposed, [repeated_response(first, trend, 6) for first in (0.03, 0.1, 0.5)])
    row, column = np.nonzero(exposed)
    design = np.column_stack([np.eye(3)[row], np.log(column + 1)])
    answers = np.column_stack([took[row, column], exposed[row, column] - took[row, column]])
    expected = sm.GLM(answers, design, sm.families.Binomial(sm.families.links.CLogLog())).fit(tol=1e-12)
    found = fit_trend(ExposureTable(exposed, took))
    assert found.trend == pytest.approx(expected.params[-1], abs=1e-6)
    assert found.se == pytest.approx(expected.bse[-1], rel=1e-5)
    assert found.trend == pytest.approx(trend, abs=4 * found.se)


@pytest.mark.parametrize(
    ("exposed", "took"),
    [
        ([[]], [[]]),
        ([[10, 5]], [[0, 0]]),
        ([[10, 5]], [[3, 0]]),
        ([[10, 5]], [[0, 3]]),
        ([[10]], [[3]]),
    ],
)
def test_no_finite_trend_is_said_to_be_none(exposed, took):
    assert np.isnan(fit_trend(ExposureTable(np.array(exposed), np.array(took)))).all()


def test_kinds_in_which_nobody_took_it_up_change_nothing():
    exposed, took = np.array([[400, 200, 90]]), np.array([[40, 30, 20]])
    found = fit_trend(ExposureTable(exposed, took))
    assert np.isfinite(found.trend)
    assert fit_trend(ExposureTable(np.r_[exposed, [[70, 30, 0]], [[0, 0, 0]]], np.r_[took, np.zeros((2, 3), int)])) == found


def test_certain_answers_are_no_problem():
    found = fit_trend(ExposureTable(np.array([[100, 90, 40]]), np.array([[10, 50, 40]])))
    assert found.trend > 1
    assert np.isfinite(found.se)


def test_choices_can_be_campaigns():
    found = run_outbreaks({"one": PLAIN, "ten": replace(PLAIN, starters=10)}, share_reached, 40, workers=2)
    assert found["ten"].mean() > found["one"].mean()
    assert found["one"][0] == share_reached(PLAIN.draw(rng.stream(0, 0, "draw", "one")))


@pytest.mark.parametrize(
    "wrong",
    [
        {"response": np.array([])},
        {"response": np.array([1.1])},
        {"response": np.array([np.nan])},
        {"response": np.array([[0.1]])},
        {"starters": -1},
        {"starters": PEOPLE + 1},
        {"starters": np.array([1, 1])},
        {"starters": np.array([PEOPLE])},
        {"starters": np.array([0.5])},
        {"willingness": np.ones(3)},
        {"willingness": -np.ones(PEOPLE)},
        {"ads": np.full(DAYS, 1.1)},
        {"ads": np.ones(PEOPLE)},
        {"attention": 1.1},
        {"recorded": -0.1},
        {"shows": 0},
    ],
)
def test_impossible_campaigns_are_refused(wrong):
    with pytest.raises(ValueError):
        replace(PLAIN, **wrong)


@pytest.mark.parametrize("wrong", [(0, 0, 5), (1, 0, 5), (0.5, np.inf, 5), (0.5, 0, 0)])
def test_impossible_responses_are_refused(wrong):
    with pytest.raises(ValueError, match="first must"):
        repeated_response(*wrong)


@pytest.mark.parametrize("kind", [np.zeros(3, int), np.full(PEOPLE, 2), np.zeros(PEOPLE)])
def test_impossible_kinds_are_refused(kind):
    with pytest.raises(ValueError, match="kind"):
        exposure_table(PLAIN.draw(np.random.default_rng(1)), kind, 2)

# behavior-modeling

`socialsim` simulates a world whose truth you know, records it imperfectly, and measures what your statistics recover.

Use it to ask questions like these about a study of recorded events:

- How far could unequal reporting or mislabeling move my result?
- Which explanations can my data never tell apart?
- Do my intervals and p-values still work if the same people appear in many records?

```mermaid
flowchart LR
  world[World<br/>true events] --> engine{Engine}
  engine --> truth[(Truth)]
  truth --> pipeline[Pipeline<br/>reporting, labels, missingness]
  pipeline --> records[(Records)]
  records --> estimator[Estimator]
  truth --> score[Bias, coverage,<br/>false positives]
  estimator --> score
```

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
make check
```

Build a world with a true odds ratio of 1.5, then record some pairs more often than others:

```python
import numpy as np
from socialsim import *

world = World.create(
    groups=["A", "B", "C"],
    intensity=[60] * 100,  # expected events in each of 100 strata
    actors=[0.5, 0.3, 0.2],
    targets=[0.4, 0.4, 0.2],
).with_odds_ratio("A", "C", 1.5)

reporting = np.full((3, 3), 0.6)
reporting[0, 2] = 0.4  # events by A against C are recorded less often
question = OddsRatio(actor="A", target="C")

experiment = Experiment(
    cells={
        "all recorded": Cell(world),
        "unequal reporting": Cell(world, Pipeline((Reporting(reporting),))),
    },
    analyses={"MH": Analysis(question, mantel_haenszel)},
    repetitions=500,
    seed=1,
)
print(experiment.run().table())
```

```text
cell               analysis  measure     truth  recorded  bias    coverage  rejected      failed
all recorded       MH        odds ratio  1.500  1.500     +0.004  93.8%     100.0% ±0.0%  0
unequal reporting  MH        odds ratio  1.500  1.000     -0.405  0.0%      4.6% ±1.8%    0
```

The second row looks like no association, although the truth is 1.5. More data would not help, because `recorded` is what unlimited records would show. Bias is on the log scale.

### Shares and rates

The same experiment can ask for a share of events, or a rate per member of a known population:

```python
population = np.full((100, 3), 250)  # people in each stratum and group
share = Share(actor="A", target="C")
rate = Rate(target="C", population=population, versus=("A", "B"))

lost_by_actor = Pipeline((Reporting(np.array([[0.3], [0.6], [0.6]])),))
for name, asked in {"odds ratio": question, "share": share, "rate ratio": rate}.items():
    steps = ratio_by_stage(world, lost_by_actor, asked)
    print(f"{name:10s} true {steps[0][1]:.2f}, recorded {steps[-1][1]:.2f}")
```

```text
odds ratio true 1.50, recorded 1.50
share      true 0.60, recorded 0.43
rate ratio true 0.62, recorded 0.58
```

Here half of A's events go missing, whoever the target is. That cancels from the odds ratio, because B and C, which the question pools, lose the same share. If they did not, it might not cancel: see [the design notes](docs/design.md#decisions). It does not cancel from the share. Add `standard=weights` for a standardized figure, such as an age-adjusted rate.

### What the records can never tell you

`equivalent_null` builds a world with *no* association that produces the same records:

```python
null, other_pipeline = equivalent_null(world, Pipeline())
same = np.allclose(Pipeline().expected(world.expected()), other_pipeline.expected(null.expected()))
print("same expected records:", same)
print("true odds ratios:", round(question.value(world.expected(), world.groups), 2), "and", round(question.value(null.expected(), null.groups), 2))
```

```text
same expected records: True
true odds ratios: 1.5 and 1.0
```

`recording_ratio_to_explain` turns a real estimate into the unequal recording that would explain it away.

### Contagion

Events can also cause events. An `Outbreak` says how many people each case infects in each setting, and `Tracing` says what contact tracing sees:

```python
outbreak = Outbreak.create(["home", "elsewhere"], mean=[0.3, 0.3], dispersion=[2.0, 0.1], cases=300)
for name, tracing in {"complete": Tracing(), "home first": Tracing(links=[1.0, 0.25])}.items():
    cell = OutbreakCell(outbreak, tracing)
    mean, dispersion = (ask.value(cell.recorded(), cell.groups) for ask in (Reproduction(), Dispersion()))
    print(f"{name:10s} mean {mean:.2f}, dispersion {dispersion:.2f}")
```

```text
complete   mean 0.60, dispersion 0.55
home first mean 0.38, dispersion 1.47
```

A small dispersion means that a few cases cause most infections. Here incomplete tracing hides that. `ChainCell` follows whole chains and the clusters that tracing would find.

### Dates

When did infection happen, compared with symptoms? Records rarely say. They give a window of days, and the days on which two people fell ill. `Pairs` states the truth, `Dates` makes such records, with errors, and the usual methods can be compared:

```python
pairs = Pairs(mean=-1.2, sd=2.2, incubation_mean=5.8, incubation_shape=3.7, pairs=100)
uncertain = [0.4, 0.2, 0.1, 0.1, 0.1, 0.1]  # chance of a window of 1, 2, 3, ... days
question = ShareBefore()
print(f"true share before symptoms {pairs.share_before:.2f}")
for name, dates in {
    "windows only": Dates(uncertain),
    "traced from 2 days before": Dates(uncertain, traced_from=-2),
    "outbreak growing 20% a day": Dates(uncertain, followed=0.2),
}.items():
    cell = PairCell(pairs, dates)
    found = [Analysis(question, method).recorded(cell.recorded(), cell.groups) for method in (joint_fit, window_start, window_end)]
    print(f"{name:27s} joint fit {found[0]:.2f}, start of window {found[1]:.2f}, end {found[2]:.2f}")
```

```text
true share before symptoms 0.71
windows only                joint fit 0.71, start of window 0.72, end 0.50
traced from 2 days before   joint fit 0.53, start of window 0.61, end 0.33
outbreak growing 20% a day  joint fit 0.83, start of window 0.83, end 0.64
```

These are answers from unlimited records, so more data would not bring the methods together. With real pairs, use `PairRecords.create` and `fit_times`, and `share_bounds` for what the days say without a model.

### Networks

Who meets whom, when the same people come back every day? A `Network` names both people in every contact, and a `NetworkCell` says who was seen. Pairs can repeat what they did the day before, which leaves the expected contacts alone:

```python
present = np.ones((14, 60), bool)  # 60 people on 14 days, all present
seen = np.ones((14, 60))
group = np.repeat([0, 1], 30)
unequal = np.where(group == 0, 0.4, 1.0) * seen  # people in A are seen on 40% of days
chance = np.array([[0.2, 0.05], [0.05, 0.2]])  # that two people meet on a day, by group
fresh, repeating = (Network(("A", "B"), group, present, chance, persistence) for persistence in (0.0, 0.6))
cells = {
    "new contacts every day": NetworkCell(fresh, seen),
    "contacts that repeat": NetworkCell(repeating, seen),
    "A often not seen": NetworkCell(fresh, unequal),
}
naive = Analysis(SameGroupShare(), standardized)  # its error takes contacts as independent
print(Experiment(cells, {"naive": naive}, repetitions=500, seed=1).run().table())

for name in ("new contacts every day", "contacts that repeat"):
    draw = cells[name].draw_edges(np.random.default_rng(1))
    found = summarize_edges(draw.recorded, group, present, draw.visible, draw.valid_day)
    print(f"{name}: {np.mean(found['repeat_share']):.0%} of pairs meet again the next day")
```

```text
cell                    analysis  measure           truth  recorded  bias    coverage  rejected  failed
new contacts every day  naive     same-group share  0.795  0.795     +0.001  95.8%     -         0
contacts that repeat    naive     same-group share  0.795  0.795     -0.000  74.0%     -         0
A often not seen        naive     same-group share  0.795  0.849     +0.375  0.2%      -         0
new contacts every day: 17% of pairs meet again the next day
contacts that repeat: 68% of pairs meet again the next day
```

Repeated contacts leave the estimate right and its interval too narrow. Unequal recording moves the estimate itself.

### Epidemics

How long does an infection take to spread? An `Epidemic` moves a `Course` of infection through a `Network`. Ask for the time of each outbreak and not of an average one, and count those that die out:

```python
present = np.ones((250, 1000), bool)  # 1,000 people on 250 days
town = Network(("all",), np.zeros(1000, int), present, np.array([[0.01]]))  # about 10 contacts a day
course = Course(incubation_mean=5.8, incubation_shape=3.65, peak=-1.7, sd=2.2, risk=0.035)
epidemic = Epidemic(town, course, first_cases=3)
print(f"infections per case {epidemic.early().sum():.2f}")

days = [days_to_reach(epidemic.draw(np.random.default_rng(number)), 0.1) for number in range(200)]
low, middle, high = np.nanpercentile(days, [2.5, 50, 97.5])
print(f"10% infected after {middle:.0f} days ({low:.0f} to {high:.0f}); never in {np.isnan(days).mean():.0%} of outbreaks")

late = (0.05, 0.15, 0.25, 0.2, 0.15, 0.1, 0.06, 0.04)  # chance of 0, 1, 2, ... days from symptoms to report
latest = Analysis(DailyGrowth(), GrowthFit(days=14, latest=True))
for dated in ("report", "symptoms"):
    cell = EpidemicCell(epidemic, Reports(share=0.3, delay=late, dated=dated, until=40))
    print(
        f"growth by day of {dated}: true {DailyGrowth().value(cell.truth(), cell.groups):.2f}, recorded {latest.recorded(cell.recorded(), cell.groups):.2f}"
    )
```

```text
infections per case 1.61
10% infected after 29 days (18 to 54); never in 8% of outbreaks
growth by day of report: true 1.11, recorded 1.11
growth by day of symptoms: true 1.11, recorded 0.99
```

Contacts can change from day to day, people can differ in protection, and some can catch it elsewhere. So an `Epidemic` can compare what might be done:

```python
from dataclasses import replace

pause, half_immune, abroad = np.ones(250), np.zeros(1000), np.zeros(250)
pause[21:49] = 0.5  # half the contacts in weeks four to seven
half_immune[::2] = 1
abroad[::7] = 2  # two people a week catch it elsewhere
choices = {
    "nothing": epidemic,
    "fewer contacts for four weeks": replace(epidemic, contacts=pause),
    "half are immune": replace(epidemic, protection=half_immune),
    "half are immune, and some bring it in": replace(epidemic, protection=half_immune, arrivals=abroad),
}
for name, shares in run_outbreaks(choices, repetitions=200, workers=2).items():
    print(f"{name}: {shares.mean():.0%} infected on average")
```

```text
nothing: 60% infected on average
fewer contacts for four weeks: 42% infected on average
half are immune: 1% infected on average
half are immune, and some bring it in: 11% infected on average
```

These inputs are made up. Results like these compare choices, and depend on the inputs: run each choice over every input you find plausible before you rank them.

### Something people pass on

An infection needs one contact. People may need several before they pass on a post or an offer, or tire of it. A `Campaign` takes a chance for each exposure, and `fit_trend` estimates from records how that chance changes: 0 if every exposure works alike, above 0 if people need several, below 0 if they lose interest.

```python
from socialsim import *
import numpy as np

people = SparseNetwork(("all",), np.zeros(5000, int), np.ones((28, 5000), bool), np.array([[4 / 5000]]), persistence=0.5)
several = Campaign(people, repeated_response(first=0.03, trend=0.8), starters=20)
choices = {
    "20 people start it": several,
    "60 people start it": replace(several, starters=60),
    "20 people, and an ad every day for 1 in 20": replace(several, ads=np.full(28, 0.05)),
}
for name, shares in run_outbreaks(choices, share_reached, repetitions=100).items():
    print(f"{name}: {shares.mean():.0%} reached on average, from {np.quantile(shares, 0.05):.0%} to {np.quantile(shares, 0.95):.0%}")

trend = fit_trend(exposure_table(several.draw(np.random.default_rng(1))))
print(f"trend {trend.trend:.2f}, give or take {1.96 * trend.se:.2f}")
```

```text
20 people start it: 63% reached on average, from 42% to 82%
60 people start it: 99% reached on average, from 99% to 100%
20 people, and an ad every day for 1 in 20: 100% reached on average, from 100% to 100%
trend 0.80, give or take 0.06
```

Growth and infections per case are exact, so estimates can be scored against them. An outbreak among 8 million people in 8 groups with 5 levels of activity took 7 seconds. For so many people, give `present` as `np.broadcast_to(True, (days, people))`, which takes almost no memory. The last lines are for unlimited records, read when 40 cases have been reported: counted by day of symptoms, cases that are growing 11% a day seem to be falling.

## Two engines

| Engine            | Events                                         | Use it for                                       |
| ----------------- | ---------------------------------------------- | ------------------------------------------------ |
| `AggregateEngine` | Independent                                    | Reporting, labeling, missingness, power. Fast.   |
| `AgentEngine`     | Caused by, or happening to, people who persist | Repeat people, and habits that link their events |

Both use the same observation kernel and give the same expected counts.

## Studies

### Can records reverse the truth?

[research/death_certificates](research/death_certificates/README.md) uses published CDC figures. Death certificates mislabel many American Indian or Alaska Native people, so recorded mortality is 16% lower than White mortality when the corrected figure is 16% higher. Given the corrected rates and the measured errors, `socialsim` reproduces the recorded ratio in every age band.

### What do police records miss?

[research/crash_records](research/crash_records/README.md) uses hospital admissions in England that were matched to police records. Of cyclists admitted, 61% were hurt without colliding with anything. In police records it is 9%, and weighting cyclists up does not change that, because what police miss depends on the road user and the crash together.

### Does testing decide who seems to spread COVID-19?

[research/covid_contacts](research/covid_contacts/README.md) uses contact tracing from Zhejiang, China. Contacts of patients with symptoms were infected four times as often, though two other studies found about 1.6 times. Had only contacts with symptoms been tested, it could have looked like eight times, and a difference of two could have appeared from nothing.

### Does incomplete tracing hide superspreading?

[research/superspreading](research/superspreading/README.md) uses published COVID-19 figures for Hong Kong. Missing social contacts can hide superspreading, leave it alone or exaggerate it, depending on why some cases infect more. Missing the cases that infected nobody hides it every time.

### How long does an infection take to spread?

[research/spread](research/spread/README.md) uses a made-up town with infection timing from the study below. When one person starts it, almost four in ten outbreaks die out, and 95% of the rest take 28 to 76 days to reach 10% of 2,000 people. If people meet the same four others every day, it nearly stops at equal risk per contact, and goes further and faster at equal early growth.

### Did most infections happen before symptoms?

[research/presymptomatic](research/presymptomatic/README.md) examines a published figure for the Delta variant in Guangdong, China: 73% of infections came before the infector's symptoms. The days alone allow 38% to 91%. A fitted curve gives 78%, and grouping pairs that may not be independent widens its interval to 65% to 95%. There are signs that the share rose during the outbreak, but they depend on how the pairs are divided.

### How many people did a wave infect?

[research/exit_wave](research/exit_wave/README.md) takes published online surveys from Sichuan, China, after controls ended in December 2022. The published 64% and 74% count different things. Counted alike, they contradict each other unless the people who answered changed. Under made-up limits on who answers, January's survey alone allows 46% to 90% infected, and both allow 78% to 90%.

### Can reported contacts predict a wave?

[research/hong_kong](research/hong_kong/README.md) takes what people in Hong Kong said about their contacts before and during the COVID-19 wave of 2022, and asks whether it could be checked against how many were infected. It could not: four different accounts of the wave all fit. Early growth is known too roughly, and a close match is easy to find by chance.

The next three studies use made-up data.

### What does knowing both people in a contact add?

[research/contact_networks](research/contact_networks/README.md) compares networks with engines that know only groups, or one person at a time. When pairs kept meeting, the usual interval missed the truth in 30% of datasets and not 5%. Uneven activity did the same harm only when each dataset had new people. It also made the same pairs meet again without any memory.

### Do repeat people break the usual test?

[research/repeat_people](research/repeat_people/README.md) tests a common worry about event data. Repeat people alone did not raise the false-positive rate, whether they were the actors or the targets. Repeat people **with habits** did, from 5% to as much as 79% for actors and 74% for targets.

### Unequal care, or uneven records?

[research/referrals](research/referrals/README.md) builds three worlds in which one patient group appears to be referred less often: doctors treat it differently, its referrals go unrecorded, or it sees different doctors. Within practices the recorded odds ratio is the same in all three. Comparing patients of the same doctor exposes the third. The first two look nearly the same, and exactly the same if the share of referrals entered varies between doctors in a certain way. Then no amount of data separates them, but checking a few dozen charts could.

### Does it help if several neighbors show someone the same thing?

[research/detective_game](research/detective_game/README.md) uses a published experiment in which 2,400 people passed clues to random neighbors. A second showing seemed to work less than a first. But people with opinions of their own give nearly the same picture when every showing works alike, so the records cannot say. People took back a rejected clue 1.46 times as often after another neighbor showed it. That is consistent with persuasion and does not establish it, because neighbors whose tastes drift together do much the same.

### Do people need several nudges before they share something?

[research/sharing](research/sharing/README.md) asks what records of a campaign could say about that. The amount of data is not the problem: with one campaign that 300 people take up, the fit found that people "need several" or "lose interest" in 98% of repetitions or more when it was true. Differences between people are. When active people were also more willing, the usual fit was sure that people need several nudges although one was enough. Comparing people of similar activity repaired that. When willingness varied for no visible reason, the fit said that people lose interest, and nothing repaired it.

## Limits

- Events in a stratum depend on group, zone and habit only. There is no movement or adaptive behavior yet.
- A `Network` has contacts once a day at most, without order or duration. Its cost grows with the square of the number of people. For thousands of people who each meet few, use a `SparseNetwork`: the same settings and distribution, and a cost that grows with the contacts.
- An `Epidemic` has no overlapping circles of contacts, and no infections without symptoms. Contacts can change for everyone at once, and not for some. Protection does not fade. It needs everyone present every day.
- A `Campaign` counts every contact with someone who shows it, also with the same person again. Nobody gives it up, and the response does not change over time.
- An `Outbreak` has no immunity, and does not use networks. It says how many people cases infect, not when or whom. `Pairs` says when, for one infector and one infected person, and does not change during an outbreak.
- Estimands are odds ratios, shares, rates, and ratios of shares or rates. Differences are not built in. A rate takes its population as right.
- A simulation shows what could produce a pattern. It cannot show what did.

## More

- [docs/design.md](docs/design.md): the model, its assumptions, and when Rust would be worth it
- [docs/plans/socialsim-v1-plan.md](docs/plans/socialsim-v1-plan.md): what is built and what is next
- [AGENTS.md](AGENTS.md): conventions

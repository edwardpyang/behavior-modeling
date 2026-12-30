import json

import numpy as np
import pytest
from repeat_people import GROUPS, QUESTION, made_up_world, main, repeat_share

from socialsim import AgentEngine, Analysis, Cell, Experiment


def test_every_cell_is_null():
    world = made_up_world()
    assert world.expected().sum() == pytest.approx(25_000)
    assert QUESTION.value(world.expected(), GROUPS) == pytest.approx(1)


@pytest.mark.parametrize("side", ["actor", "target"])
def test_repeats_need_a_habit_to_inflate_false_positives(side):
    world = made_up_world()
    options = {habit: Cell(world, engine=AgentEngine(100, 0.1, habit, side)) for habit in (0.0, 0.9)}
    assert all(repeat_share(world, cell) > 0.9 for cell in options.values())
    results = Experiment({str(habit): cell for habit, cell in options.items()}, {"mh": Analysis(QUESTION)}, 200, seed=3).run()
    without, with_habit = results.summary()
    assert without.rejection < 0.10
    assert with_habit.rejection > 0.50


def test_command_line_output(tmp_path, capsys):
    path = tmp_path / "result.json"
    main(["--repetitions", "2", "--output", str(path)])
    saved = json.loads(path.read_text())
    assert len(saved["summary"]) == 64
    assert "Mantel-Haenszel" in capsys.readouterr().out
    assert np.isfinite(list(saved["repeat_share"].values())).all()

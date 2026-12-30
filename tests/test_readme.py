import re
from pathlib import Path

README = Path(__file__).parents[1] / "README.md"


def test_readme_examples_run_and_print_what_they_say(capsys):
    text = README.read_text()
    code = re.findall(r"```python\n(.*?)```", text, re.S)
    shown = re.findall(r"```text\n(.*?)```", text, re.S)
    assert code
    assert len(code) == len(shown)
    scope: dict = {}
    for block, expected in zip(code, shown, strict=True):
        exec(block, scope)
        assert capsys.readouterr().out.strip() == expected.strip()

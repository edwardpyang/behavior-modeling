## Brief overview

Python style, based on PEP 8 and PEP 257. `ruff` and `pyrefly` enforce the mechanical parts. This file covers what they don't decide.

## Tooling is the source of truth

- Line length is set in `pyproject.toml`. Don't hand-wrap, and don't fight the formatter.
- Use modern syntax: `X | Y`, `list[str]`, `type` aliases. No `from __future__ import annotations`.

## Naming

- `snake_case` functions and variables, `PascalCase` classes, `UPPER_SNAKE_CASE` constants, `_private` internals.
- No single-character names, except loop indices, `einsum` subscripts, and the cells `a, b, c, d` of a 2x2 table.

## Layout and imports

- Standard library, then third-party, then `socialsim`. Absolute imports only.

## Type hints

- Annotate every signature, including `-> None`. Use `Any` only where genuinely needed.
- Give a NumPy result an annotated name (`result: Array = np.einsum(...)`) before returning it.
- Use `Protocol` for seams: `Engine`, `Stage`, `Estimator`.

## Docstrings and comments

- Public modules, classes and functions get a docstring with an imperative summary line.
- State array shapes in docstrings, such as `[S, G, G]`.
- Comments explain why, not what. No commented-out code.

## Correctness

- Catch narrow exceptions and re-raise with `from err`. No mutable default arguments.
- Validate at the boundary (`World.create`, stage inputs), then trust the values inside.

## Brief overview

- After each milestone, run `make check` and fix every failure before starting the next one.
- When a change touches random streams or parallel code, also run the affected test files on their own.
- Statistical tests use fixed seeds and limits wide enough that a correct change to the draw order rarely fails them. If one fails, find out why before widening it.
- Report what the checks returned: counts, and every failure or skip by name. Never call a milestone complete while its gate fails.

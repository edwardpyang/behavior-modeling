## Brief overview

Every piece of knowledge has one authoritative representation.

- **Logic:** extract a computation when it appears twice for the same reason. A third copy is a hard signal.
- **Constants:** name thresholds, levels and tolerances once, at the top of the module that owns them.
- **Observation rules:** they live in the pipeline kernel. Never re-implement one inside an engine or a study.
- **Not everything alike is duplicated.** If two copies would change for different reasons, leave them apart. A little duplication is cheaper than the wrong abstraction.
- Put helpers in the module that owns the concept, not in a generic `utils`. Search for existing logic first.

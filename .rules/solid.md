## Brief overview

Keep modules cohesive and loosely coupled, with protocols and not class hierarchies.

- **Single responsibility:** `world` says what happens, `observe` how it is recorded, `engine` how it is drawn, `estimand` what is asked, `estimate` how it is answered, `identify` what cannot be answered, `experiment` repeats and scores.
- **Open/closed:** a new engine, stage or estimator is a new class or function that satisfies the protocol. It never needs an `isinstance` check elsewhere.
- **Substitution:** any `Engine` works in any `Cell`. It must honor the expected counts in `World.expected()`.
- **Narrow interfaces:** each protocol has one method. Keep it that way.
- **Dependency inversion:** `Experiment` receives engines and estimators. It does not choose them.

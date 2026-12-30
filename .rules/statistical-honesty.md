## Brief overview

A simulation can look convincing and be wrong. These rules keep its claims checkable.

- **Report simulation error** with every rejection rate or bias. Do not call a difference real when it is within that error.
- **Say plainly when a result is significant**, and when it is not. A high p-value does not show that there is no difference.
- **Check against something independent:** another library, a closed form, or a known limit. A test that repeats the implementation proves nothing.
- **Never require recovery of what is not identified.** When different worlds give the same records, show that (`equivalent_null`) or give bounds. Do not tune until an estimator "recovers" the truth.
- **Count failures.** Dropping repetitions with no estimate changes the question.
- **Label made-up inputs as made up**, in the code, the table and the text.
- **A simulation shows what could happen**, not what did. Do not read a mechanism from a match with real records.
- **State what an engine leaves out** in its docstring and in `docs/design.md`.

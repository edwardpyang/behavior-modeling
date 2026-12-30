## Brief overview

Applies to work with architectural decisions, multi-file changes or new dependencies.

## Review before implementing

- After drafting a plan, review it for risks, gaps, edge cases, tradeoffs and test coverage. Revise it, then review again. At least one revision cycle is required.
- Stop when no unresolved risk or gap could make the implementation fail.

## Status lifecycle

- Every plan has a `**Status:**` line directly under its title: `📋 Not started`, `⏳ Partially implemented` or `✅ Completed`, with a date.
- Update it in the change that lands the code, at every milestone. A merged plan with a stale status causes re-implementation.
- Mark `✅ Completed` only when the work in scope has shipped and its files and tests exist.
- Keep the earlier status as an italic `_Original status: …_` line.

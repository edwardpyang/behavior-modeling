"""Do something many times, on one or more processor cores."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

CHUNKS_PER_WORKER = 8

_work: Callable[[int], Any] | None = None  # What this worker process repeats.


def _remember(work: Callable[[int], Any]) -> None:
    global _work
    _work = work


def _do(number: int) -> Any:
    assert _work is not None
    return _work(number)


def repeat(work: Callable[[int], Any], repetitions: int, workers: int = 1) -> list[Any]:
    """Return ``work(0)``, ``work(1)`` and so on, in order.

    Each worker gets ``work`` once and keeps it. So large populations are not sent again for each part of the work, and what
    they have worked out already is used again.
    """
    if workers == 1:
        return [work(number) for number in range(repetitions)]
    chunk = max(1, repetitions // (workers * CHUNKS_PER_WORKER))
    with ProcessPoolExecutor(workers, initializer=_remember, initargs=(work,)) as pool:
        return list(pool.map(_do, range(repetitions), chunksize=chunk))

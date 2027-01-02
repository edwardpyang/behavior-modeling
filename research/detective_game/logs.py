"""What goes between the processor and ``device``: keys, what happened in each set of games, and what the fits need.

Nothing here needs MLX, so the processes that score do not load it.
"""

from typing import NamedTuple, Self

import numpy as np
from games import Record, Seats
from persuade import Filings

from socialsim.arrays import Array

WORD = 32  # Seconds in one number of the log of a person and a clue.
WORDS = 16  # Numbers in such a log, an even one. The last is always empty.


class Log(NamedTuple):
    """What happened in one set of games: a bit for each second in which someone did something with a clue.

    Most of it is empty, so only pairs of numbers with a bit in them are kept. ``place`` counts them through all people and
    clues. ``kept``, [games, size, clues], says which clues were filed as a lead.
    """

    place: Array
    pairs: Array
    kept: Array

    @classmethod
    def pack(cls, bits: Array, kept: Array) -> Self:
        """Leave out what is empty of ``bits``, [..., WORDS]."""
        pairs = np.ascontiguousarray(bits).view(np.uint64).ravel()
        place = np.flatnonzero(pairs)
        return cls(place, pairs[place], kept)


def keys_of(generators: list[np.random.Generator]) -> Array:
    """Draw a key for each set from its own stream, [sets, 2]."""
    return np.stack([generator.integers(0, 2**32, 2, dtype=np.uint32) for generator in generators])


def unpack(places: Seats, log: Log, generator: np.random.Generator) -> Record:
    """Turn what happened in one set into a record. Everything gets a random part of its second."""
    shape = places.begins.shape
    cells, begins, keeps = places.begins.size, places.begins.ravel(), log.kept.ravel()
    row, bit = np.nonzero(np.unpackbits(log.pairs.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little"))
    cell, pair = np.divmod(log.place[row], WORDS // 2)
    moment = pair * 2 * WORD + bit + generator.random(cell.size)
    turn = np.arange(cell.size) - np.searchsorted(cell, cell)
    filed = (turn == 0) & ~begins[cell]
    decided, back = np.full(cells, np.inf), np.full(cells, np.inf)
    decided[cell[filed]] = moment[filed]
    # Count how often each was shown or withdrawn: the start was the first time, and a rejection is none.
    turn = turn + begins[cell] - (~begins & ~keeps)[cell]
    again = (turn == 0) & ~keeps[cell]
    back[cell[again]] = moment[again]
    moves = turn >= 0
    width = int(turn.max(initial=0)) // 2 + 1
    times = np.full((cells, 2 * width), np.inf)
    times[begins, 0] = 0
    times[cell[moves], turn[moves]] = moment[moves]
    return Record(
        times[:, 0::2].reshape(*shape, width),
        times[:, 1::2].reshape(*shape, width),
        decided.reshape(shape),
        log.kept,
        back.reshape(shape),
    )


def encode(filed: Filings) -> Array:
    """Put everything that the models need to know into one number for each person and clue, or 0, [games, size, clues]."""
    found = np.zeros(filed.asked.shape, np.uint16)
    code = 1 + 2 * filed.kept + 4 * filed.ever + 16 * filed.now + 64 * filed.hidden + 128 * filed.start + 256 * filed.minute
    found[filed.spot] = code
    return found

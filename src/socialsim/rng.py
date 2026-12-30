"""Named random streams.

A stream is identified by (seed, repetition, component, scope), never by worker or execution order,
so results do not depend on how many processes run an experiment.
"""

import hashlib

import numpy as np

ALGORITHM = "numpy.Philox/SeedSequence"


def _key(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=4).digest(), "big")


def stream(seed: int, repetition: int, component: str, scope: str = "") -> np.random.Generator:
    """Return the generator for one component of one repetition.

    ``scope`` is normally the experiment cell's name. Leave it empty to give every cell the same random
    numbers, which sharpens comparisons between cells but makes their errors correlated.
    """
    sequence = np.random.SeedSequence(seed, spawn_key=(repetition, _key(component), _key(scope)))
    return np.random.Generator(np.random.Philox(sequence))

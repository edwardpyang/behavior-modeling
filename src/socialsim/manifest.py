"""A record of exactly what was run."""

import hashlib
import json
import platform
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from importlib.metadata import version
from typing import Any

import numpy as np

from socialsim import rng
from socialsim.arrays import Array

SCHEMA = 2
# Larger arrays are identified by checksum instead of being written out.
MAX_INLINE_VALUES = 64
CHUNK_VALUES = 2**16  # Values to add to a checksum at once.


def _checksum(values: Array) -> str:
    """Return the checksum of an array's bytes, in row order, without writing out one that only repeats values."""
    digest = hashlib.sha256()
    for chunk in np.nditer(values, ["external_loop", "buffered", "zerosize_ok"], order="C", buffersize=CHUNK_VALUES):
        digest.update(np.asarray(chunk).tobytes())
    return digest.hexdigest()


def describe(value: Any) -> Any:
    """Return a JSON-ready description of a configuration object."""
    if isinstance(value, np.ndarray):
        if value.size <= MAX_INLINE_VALUES:
            return describe(value.tolist())
        return {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": _checksum(value)}
    if is_dataclass(value) and not isinstance(value, type):
        return {"type": type(value).__name__} | {item.name: describe(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): describe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [describe(item) for item in value]
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, np.generic):
        value = value.item()
    return str(value) if isinstance(value, float) and not np.isfinite(value) else value


def manifest(config: Any) -> dict[str, Any]:
    """Wrap a described configuration with its checksum and the software that ran it."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return {
        "schema": SCHEMA,
        "packages": {name: version(name) for name in ("socialsim", "numpy", "scipy")},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "rng": rng.ALGORITHM,
        "config_sha256": digest,
        "config": config,
    }

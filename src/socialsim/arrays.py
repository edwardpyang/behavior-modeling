"""Arrays as every module uses them, and settings that keep arrays nobody can change."""

from dataclasses import fields
from functools import cache
from importlib.metadata import version
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

type Array = NDArray[Any]
type Generator = np.random.Generator


@cache
def _version() -> str:
    return version("socialsim")


def _distinct(values: Array) -> Array:
    """Return the part of an array that holds all of its values. One from ``np.broadcast_to`` repeats them along some axes."""
    return values[tuple(slice(None) if step else slice(1) for step in values.strides)]


def _read_only(once: Array, shape: tuple[int, ...]) -> Array:
    """Close an array to changes, and repeat it to this shape without writing it out."""
    once.setflags(write=False)
    return once if once.shape == shape else np.broadcast_to(once, shape)


def own(values: ArrayLike, dtype: type | None = None) -> Array:
    """Return a copy that nobody can change. An array that only repeats values stays as small as it is."""
    array = np.asarray(values)
    return _read_only(np.array(_distinct(array), dtype), array.shape)


def _fixed(value: Any) -> Any:
    """Return settings that cannot change: arrays as ``own`` copies, and lists as tuples."""
    if isinstance(value, np.ndarray):
        return own(value)
    return tuple(_fixed(item) for item in value) if type(value) in (list, tuple) else value


class _Sent(NamedTuple):
    """An array on its way to another process."""

    once: Array
    shape: tuple[int, ...]


def _sent(value: Any) -> Any:
    """Return settings as they are sent, with arrays inside tuples too."""
    if isinstance(value, np.ndarray):
        return _Sent(_distinct(value), value.shape)
    return tuple(_sent(item) for item in value) if type(value) is tuple else value


def _received(value: Any) -> Any:
    """Undo ``_sent``, and close arrays to changes again, which pickling forgets."""
    if isinstance(value, _Sent):
        return _read_only(*value)
    return tuple(_received(item) for item in value) if type(value) is tuple else value


class Settings:
    """Base of frozen dataclasses that hold arrays.

    They keep copies of their own, which cannot be changed, also after copying or pickling. So what was checked, what was
    worked out from the arrays and what the manifest says stay true. Use ``dataclasses.replace`` to get changed settings.

    Pickling is for sending settings to other processes, and not for storing them. Another version may hold other things
    or draw in another way, so it refuses them.

    A class with its own ``__post_init__`` must pass every array that it keeps through ``own``.
    """

    def __post_init__(self) -> None:
        """Keep own copies."""
        for item in fields(self):  # type: ignore[arg-type]
            object.__setattr__(self, item.name, _fixed(getattr(self, item.name)))

    def __getstate__(self) -> tuple[str, dict[str, Any]]:
        """Send arrays that only repeat values as they are held, and not written out in full."""
        return _version(), {name: _sent(value) for name, value in self.__dict__.items()}

    def __setstate__(self, state: Any) -> None:
        """Take them back, unless another version sent them."""
        # Before version 0.6.0 there was no version, and arrays could still be changed afterwards.
        sender = state[0] if isinstance(state, tuple) else "before 0.6.0"
        if sender != _version():
            raise ValueError(f"these settings were pickled by socialsim {sender}, and this is {_version()}: make them again from their inputs")
        self.__dict__.update({name: _received(value) for name, value in state[1].items()})

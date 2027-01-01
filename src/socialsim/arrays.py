"""Arrays as every module uses them, and settings that keep arrays nobody can change."""

from dataclasses import fields
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

type Array = NDArray[Any]
type Generator = np.random.Generator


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


class Settings:
    """Base of frozen dataclasses that hold arrays.

    They keep copies of their own, which cannot be changed, also after copying or pickling. So what was checked, what was
    worked out from the arrays and what the manifest says stay true. Use ``dataclasses.replace`` to get changed settings.

    A class with its own ``__post_init__`` must pass every array that it keeps through ``own``.
    """

    def __post_init__(self) -> None:
        """Keep own copies."""
        for item in fields(self):  # type: ignore[arg-type]
            object.__setattr__(self, item.name, _fixed(getattr(self, item.name)))

    def __getstate__(self) -> dict[str, Any]:
        """Send arrays that only repeat values as they are held, and not written out in full."""
        return {name: _Sent(_distinct(value), value.shape) if isinstance(value, np.ndarray) else value for name, value in self.__dict__.items()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Take them back, and close them to changes again, which pickling forgets."""
        self.__dict__.update({name: _read_only(*value) if isinstance(value, _Sent) else value for name, value in state.items()})

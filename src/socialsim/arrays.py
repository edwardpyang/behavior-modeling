"""Array aliases shared by every module."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[Any]
type Generator = np.random.Generator

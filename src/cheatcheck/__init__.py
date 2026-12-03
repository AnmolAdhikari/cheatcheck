"""cheatcheck: can your dataset be solved without reading it?

Finds giveaway words and partial-input shortcuts in labelled text datasets, with proper statistics.
"""

from ._data import make_example
from ._scan import Report, scan
from ._tokenize import tokenize

__version__ = "0.1.0"
__all__ = ["scan", "Report", "tokenize", "make_example", "__version__"]

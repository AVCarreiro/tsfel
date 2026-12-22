from importlib.metadata import PackageNotFoundError, version

from tsfel.constants import *
from tsfel.datasets import *
from tsfel.feature_extraction import *
from tsfel.utils import *

try:
    __version__ = version("tsfel")
except PackageNotFoundError:
    __version__ = "unknown"

# Imported on first use, because scikit-learn takes long to import
_TRANSFORMERS = ("DropCorrelated", "SelectRelevant", "TSFELTransformer")


def __getattr__(name):
    if name in _TRANSFORMERS:
        from tsfel import transformers

        return getattr(transformers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *_TRANSFORMERS])

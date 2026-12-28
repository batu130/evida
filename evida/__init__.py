"""EVIDA: EVIdence with Dependence Adjustment, an inherently interpretable classifier for tables with missing values."""
from ._backend import BACKEND
from ._classifier import EVIDA, Explanation
from ._encoding import Indicators

__version__ = "1.2.0"
__all__ = ["EVIDA", "Explanation", "Indicators", "BACKEND", "__version__"]

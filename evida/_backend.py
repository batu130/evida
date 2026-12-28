"""Choose the numerical kernels: the compiled extension or, without it, NumPy.

``_L`` holds the seven kernels, ``_p`` passes an array to them and ``_d`` a floating point number.
Set the environment variable ``EVIDA_BACKEND=numpy`` to force the NumPy kernels.
"""
import ctypes
import os
import warnings

BACKEND = "c"
try:
    if os.environ.get("EVIDA_BACKEND", "").lower() == "numpy":
        raise ImportError("NumPy kernels requested")
    from . import _core

    _L = ctypes.CDLL(_core.__file__)
    for _name in ("lg", "lg2", "pen"):
        getattr(_L, _name).restype = ctypes.c_double
    _d = ctypes.c_double

    def _p(a):
        return None if a is None else a.ctypes.data_as(ctypes.c_void_p)

except (ImportError, OSError, AttributeError) as error:
    from ._fallback import _L

    BACKEND = "numpy"
    _d = float
    if os.environ.get("EVIDA_BACKEND", "").lower() != "numpy":
        warnings.warn(f"EVIDA runs with its NumPy kernels, which are slower to train ({error}).", RuntimeWarning)

    def _p(a):
        return a

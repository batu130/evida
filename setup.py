import sys

from setuptools import Extension, setup

windows = sys.platform == "win32"
kernels = ["lg", "lg2", "pen", "pr", "scan", "pairev", "pairgain"]
extension = Extension(
    "evida._core",
    ["evida/_core.c"],
    extra_compile_args=["/O2"] if windows else ["-O3", "-ffast-math"],
    export_symbols=kernels if windows else [],
    libraries=[] if windows else ["m"],
    define_macros=[("Py_LIMITED_API", "0x030A0000")],
    py_limited_api=True,
    optional=True,  # without a compiler the NumPy kernels are used
)
setup(ext_modules=[extension], options={"bdist_wheel": {"py_limited_api": "cp310"}})

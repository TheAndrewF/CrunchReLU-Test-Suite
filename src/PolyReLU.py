"""Deprecated PolyReLU-named entry point for the CrunchReLU Test Suite.

PolyReLU was renamed to CrunchReLU in v0.3.0. This shim is preserved as a
remembrance so existing commands and imports keep working; prefer
``python src/CrunchReLU.py`` and ``import CrunchReLU``.
"""
import warnings

warnings.warn(
    "`src/PolyReLU.py` is deprecated; PolyReLU was renamed to CrunchReLU "
    "in v0.3.0. Use `src/CrunchReLU.py` instead.",
    DeprecationWarning,
    stacklevel=1,
)

try:  # imported from the repository root as a package/namespace
    from .CrunchReLU import *  # noqa: F401,F403,E402
    from .CrunchReLU import __all__  # noqa: F401,E402
except ImportError:  # executed directly (python src/PolyReLU.py) or src on sys.path
    from CrunchReLU import *  # noqa: F401,F403,E402
    from CrunchReLU import __all__  # noqa: F401,E402

if __name__ == "__main__":
    main()

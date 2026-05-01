"""mvsuite — AI Music Video Automation Suite.

Public surface is intentionally small: the CLI (`mvsuite.cli`) and the GUI
entrypoint (`mvsuite.gui.app`) are the supported user-facing layers. Everything
else is library code consumed by those two layers and by external scripts.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mvsuite")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["__version__"]

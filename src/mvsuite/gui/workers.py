"""Qt worker threads.

We never run the heavy pipeline functions on the GUI thread — every long-
running operation goes through `JobThread`. The thread emits Qt signals so
widgets can update progress bars and re-enable buttons safely.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QThread, Signal


class JobThread(QThread):
    """Run a callable in a background thread, with progress + result signals."""

    progress = Signal(str, float)        # (message, fraction in [0,1] or -1)
    finished_ok = Signal(object)         # return value of the callable
    failed = Signal(str)                 # exception message

    def __init__(self, fn: Callable[..., object], *args, **kwargs) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def _emit_progress(self, msg: str, frac: float) -> None:
        self.progress.emit(msg, frac)

    def run(self) -> None:
        try:
            # Inject our progress callback if the target accepts one.
            if "progress" in self._fn.__code__.co_varnames:                     # type: ignore[attr-defined]
                self._kwargs.setdefault("progress", self._emit_progress)
            result = self._fn(*self._args, **self._kwargs)
            self.finished_ok.emit(result)
        except Exception as e:                                                  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")

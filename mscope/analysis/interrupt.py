"""Ctrl-C has to give the terminal back.

A worker blocked in a network read, a process-pool manager joining that
worker, or a capture backend stopped from the main thread will sit there
forever. The first signal still becomes KeyboardInterrupt so batch and live
can save their status. If that cleanup does not finish, the process exits.
A second signal exits immediately.
"""

from __future__ import annotations

import os
import signal
import sys
import threading

FORCE_EXIT_SECONDS = 5.0

_active: InterruptGuard | None = None
_console_handler = None


class InterruptGuard:
    def __init__(self) -> None:
        self.count = 0
        self._console_hits = 0
        self._previous = None
        self._cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._installed = False

    def install(self) -> None:
        global _active
        if threading.current_thread() is not threading.main_thread():
            return
        _active = self
        self._previous = signal.getsignal(signal.SIGINT)
        try:
            signal.signal(signal.SIGINT, self._handle)
        except ValueError:
            self._previous = None
            return
        self._installed = True
        if sys.platform == "win32":
            _install_console_handler()

    def close(self) -> None:
        global _active
        if _active is self:
            _active = None
        self.cancel()
        if not self._installed:
            return
        self._installed = False
        previous = self._previous
        self._previous = None
        if previous is None:
            return
        try:
            signal.signal(signal.SIGINT, previous)
        except ValueError:
            pass

    def arm(self) -> None:
        """Exit if cleanup is still running when the deadline passes."""
        with self._lock:
            if self._thread is not None:
                return
            cancel = threading.Event()
            self._cancel = cancel

            def _expire() -> None:
                if cancel.wait(FORCE_EXIT_SECONDS):
                    return
                os._exit(130)

            self._thread = threading.Thread(target=_expire, name="mscope-interrupt", daemon=True)
            self._thread.start()

    def cancel(self) -> None:
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()

    def _handle(self, signum, frame) -> None:
        del signum, frame
        self.count += 1
        if self.count >= 2:
            os._exit(130)
        self.arm()
        raise KeyboardInterrupt


def _install_console_handler() -> None:
    """Windows delivers Ctrl-C on a console thread, not by interrupting a read.

    Returning 0 lets Python raise KeyboardInterrupt when the main thread can
    see it. The deadline still fires when that thread is blocked in a decode.
    A second press exits before the deadline.
    """
    global _console_handler
    if _console_handler is not None:
        return
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
    def _handle(ctrl_type: int) -> int:
        if int(ctrl_type) not in (0, 1):
            return 0
        guard = _active
        if guard is None:
            return 0
        with guard._lock:
            guard._console_hits += 1
            hits = guard._console_hits
        if hits >= 2:
            os._exit(130)
        guard.arm()
        return 0

    if not kernel.SetConsoleCtrlHandler(_handle, 1):
        return
    _console_handler = _handle

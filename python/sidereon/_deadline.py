"""The time limit of one whole download."""

from __future__ import annotations

import math
import socket
import threading
import time
from types import TracebackType
from typing import Any, Mapping, Optional, Type


def check_total_timeout(seconds: Optional[float]) -> None:
    """Refuse a limit that is no time. None is no limit."""
    if seconds is not None and not seconds > 0:
        raise ValueError("total_timeout_s must be positive, or None for no limit")


class DownloadDeadline:
    """Ends a download after a time, also one from which bytes still arrive.

    The limits of the HTTP and FTP clients hold for one read. A server that sends
    a byte now and then keeps them waiting, also inside a header. When the time is
    over, the connections given to :meth:`watch` are shut down, which ends a read
    that waits in another thread.
    """

    def __init__(self, seconds: Optional[float]) -> None:
        check_total_timeout(seconds)
        self._seconds = math.inf if seconds is None else float(seconds)
        self._end = time.monotonic() + self._seconds
        self._lock = threading.Lock()
        self._connections: list[socket.socket] = []
        self._timer: Optional[threading.Timer] = None

    def __enter__(self) -> "DownloadDeadline":
        if self._seconds <= threading.TIMEOUT_MAX:
            timer = threading.Timer(self.left(), self._cut)
            timer.daemon = True
            try:
                timer.start()
            except RuntimeError:
                # No new thread while the interpreter ends: the download checks
                # the time itself between two reads.
                pass
            else:
                self._timer = timer
        return self

    def __exit__(
        self,
        kind: Optional[Type[BaseException]],
        error: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        if self._timer is not None:
            self._timer.cancel()
        with self._lock:
            self._connections.clear()

    @property
    def expired(self) -> bool:
        return time.monotonic() >= self._end

    def left(self) -> float:
        """The seconds that are left, at least 0."""
        return max(0.0, self._end - time.monotonic())

    def within(self, seconds: float) -> float:
        """``seconds``, or less if less time is left; never 0, which is no
        waiting at all for a socket."""
        return min(seconds, max(self.left(), 0.001))

    def watch(self, connection: Optional[socket.socket]) -> None:
        """Shut ``connection`` down when the time is over."""
        if connection is None:
            return
        with self._lock:
            self._connections.append(connection)
        if self.expired:
            self._cut()

    def extensions(self) -> Mapping[str, Any]:
        """Request extensions for ``httpx`` that give every new connection to
        :meth:`watch`."""
        return {"trace": self._trace}

    def _trace(self, event: str, info: Mapping[str, Any]) -> None:
        if event.endswith((".connect_tcp.complete", ".start_tls.complete")):
            self.watch(info["return_value"].get_extra_info("socket"))

    def _cut(self) -> None:
        with self._lock:
            connections, self._connections = self._connections, []
        for connection in connections:
            try:
                # Of the base class: that of a TLS socket would drop its state
                # under the thread that reads.
                socket.socket.shutdown(connection, socket.SHUT_RDWR)
            except (OSError, TypeError):
                pass  # closed already

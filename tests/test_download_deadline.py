"""The limit for the total time of a download over HTTP, on real connections."""

import socket
import threading
import time

import httpx
import pytest
import sidereon
import sidereon.data as data
import sidereon.distribution as distribution
from sidereon._deadline import DownloadDeadline

HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"


@pytest.fixture
def dripping():
    """A server that sends `start` and then a byte now and then, without end."""
    stopped, listeners, connections = threading.Event(), [], []

    def serve(start):
        listener = socket.create_server(("127.0.0.1", 0))
        listeners.append(listener)

        def answer(connection):
            with connection:
                try:
                    connection.recv(4096)
                    connection.sendall(start)
                    while not stopped.wait(0.02):
                        connection.sendall(b"x")
                except OSError:
                    pass

        def accept():
            while True:
                try:
                    connection, _ = listener.accept()
                except OSError:
                    return
                connections.append(connection)
                threading.Thread(target=answer, args=(connection,), daemon=True).start()

        threading.Thread(target=accept, daemon=True).start()
        return f"http://127.0.0.1:{listener.getsockname()[1]}/a", connections

    yield serve
    stopped.set()
    for listener in listeners:
        try:
            listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        listener.close()


@pytest.mark.parametrize(
    "start", [b"HTTP/1.1 200 OK\r\nX-Long: ", HEAD + b"\r\n"], ids=["header", "body"]
)
def test_a_plain_download_ends_with_its_time(dripping, start):
    url, connections = dripping(start)
    started = time.monotonic()
    with pytest.raises(data.NetworkError, match="did not end within 0.5 s") as end:
        data._attempts(
            lambda deadline: data._download_once(url, 5.0, 1 << 20, deadline),
            url,
            {"total_timeout_s": 0.5},
        )
    assert 0.5 <= time.monotonic() - started < 4.0
    assert len(connections) == 1
    described = distribution.describe_failure(end.value)
    assert (described.type, described.detail) == ("transport_failure", "timeout")


@pytest.mark.parametrize("kept", [False, True], ids=["new", "kept"])
def test_an_exact_download_ends_with_its_time(dripping, monkeypatch, kept):
    url, connections = dripping(HEAD + b"\r\n")
    monkeypatch.setattr(
        distribution, "_request_target", lambda address, _source: (address, "none")
    )
    with httpx.Client() as client, pytest.raises(distribution.TransportFailure) as end:
        distribution._download_http(
            url,
            distribution.DistributionSource.DIRECT,
            distribution.EarthdataAuth(),
            5.0,
            0.5,
            3,
            0.0,
            1 << 20,
            client if kept else None,
            None,
        )
    assert end.value.kind == "timeout"
    assert len(connections) == 1


@pytest.mark.parametrize("total", [0.5, 2.0**-20])
def test_no_attempt_starts_after_a_wait_to_the_end_of_the_time(monkeypatch, total):
    asked, waits = [], []
    monkeypatch.setattr(time, "sleep", waits.append)

    def once(*_arguments):
        asked.append(1)
        raise data.NetworkError("no answer")

    def exact():
        asked.append(1)
        raise distribution.TransportFailure("connection", "http://127.0.0.1/a")

    options = {"total_timeout_s": total, "retries": 5, "backoff_s": 60.0}
    with pytest.raises(data.NetworkError, match="did not end within"):
        data._attempts(once, "http://127.0.0.1/a", options)
    with DownloadDeadline(total) as deadline:
        with pytest.raises(distribution.TransportFailure) as end:
            distribution._attempts(exact, "http://127.0.0.1/a", 5, 60.0, deadline)
    assert end.value.kind == "timeout"
    assert (len(asked), waits) == (2, [])


@pytest.mark.parametrize("seconds", [0, -1.0, float("nan")])
def test_a_limit_that_is_no_time_is_refused(seconds):
    with pytest.raises(ValueError, match="total_timeout_s"):
        DownloadDeadline(seconds)


@pytest.mark.parametrize(
    "fetch",
    [
        lambda **options: data.fetch_space_weather(**options),
        lambda **options: data.fetch_navcen_constellation_status(**options),
        lambda **options: data.fetch_dted(50.5, 8.5, **options),
        lambda **options: data.fetch_constellation(sidereon.GnssSystem.GPS, **options),
    ],
    ids=["space_weather", "navcen", "dted", "celestrak"],
)
def test_such_a_limit_is_refused_before_the_cache_is_read(fetch, tmp_path):
    with pytest.raises(ValueError, match="total_timeout_s"):
        fetch(cache_dir=str(tmp_path), offline=True, total_timeout_s=0)


def test_no_limit_and_a_connection_that_comes_too_late():
    with DownloadDeadline(None) as deadline:
        assert not deadline.expired and deadline.within(30.0) == 30.0
    ours, other = socket.socketpair()
    with ours, other, DownloadDeadline(1e-6) as deadline:
        while not deadline.expired:
            pass
        deadline.watch(ours)
        assert other.recv(1) == b""


def test_the_default_is_fifteen_minutes():
    assert data._DEFAULT_TOTAL_TIMEOUT_S == 900.0

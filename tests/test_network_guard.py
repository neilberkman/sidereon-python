"""A test without the ``network`` marker reaches this host only."""

import socket

import httpx
import pytest

REFUSED = "without the network marker"


def test_other_hosts_are_refused():
    # Names and addresses that are reserved for documentation.
    with pytest.raises(pytest.fail.Exception, match=REFUSED):
        httpx.get("https://example.invalid/", trust_env=False)
    with pytest.raises(pytest.fail.Exception, match=REFUSED):
        socket.create_connection(("192.0.2.1", 80), timeout=0.01)
    with socket.socket() as client:
        client.settimeout(0.01)
        for connect in (client.connect, client.connect_ex):
            with pytest.raises(pytest.fail.Exception, match=REFUSED):
                connect(("192.0.2.1", 80))


def test_this_host_is_allowed():
    with socket.create_server(("127.0.0.1", 0)) as server:
        with socket.create_connection(server.getsockname(), timeout=5):
            pass

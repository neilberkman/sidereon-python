"""Refuse connections to other hosts in tests without the ``network`` marker."""

import ipaddress
import pathlib
import socket
import sys

import pytest

# The tests of interface/ use the modules of the check.
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))


def _is_local(host):
    if isinstance(host, bytes):
        host = host.decode("ascii")
    if host in (None, "", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _only_local_connections(request, monkeypatch):
    if request.node.get_closest_marker("network"):
        return

    def guard(owner, name, host_of):
        original = getattr(owner, name)

        def guarded(*args, **options):
            host = host_of(args)
            if not _is_local(host):
                # Not an OSError: the code under test would take it for a failed
                # request and repeat it.
                pytest.fail(f"connection to {host!r} without the network marker")
            return original(*args, **options)

        monkeypatch.setattr(owner, name, guarded)

    def address_host(args):
        # An address of another family, such as a path, stays on this host.
        return args[1][0] if isinstance(args[1], tuple) else None

    guard(socket, "getaddrinfo", lambda args: args[0])
    guard(socket.socket, "connect", address_host)
    guard(socket.socket, "connect_ex", address_host)

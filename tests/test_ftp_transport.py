"""Anonymous-FTP transport for cataloged ``ftp://`` archives.

Parity with the Elixir interface's 0.36.1 transport: the Wuhan ``wum_nrt``
hourly line is FTP-only, and its acquisition must carry the same bounded
semantics as HTTP - byte caps, a 550 mapped to archive absence like a 404,
and directory URLs fetching ``LIST`` text. The fake FTP client below is
duck-typed to the small surface the transport uses, so everything but the
socket is under test; the ``network``-marked test exercises the real WHU
archive.
"""

import datetime as dt
import ftplib
import gzip
import socket
import threading
import time

import pytest
from sidereon import data, distribution

WUM_DATE = dt.date(2026, 8, 3)
WUM_PATH = "/pub/gps/products/mgex/2430/WUM0MGXNRT_20262150500_02D_05M_ORB.SP3.gz"


def _wum_nrt_sp3_text():
    """Synthesize an archive-shaped WUM NRT product: SP3-d, agency WHU,
    576 epochs (half-open two-day grid at 300 s) from the filename epoch."""
    start = dt.datetime(2026, 8, 3, 5, 0, 0)
    gps_seconds = int((start - dt.datetime(1980, 1, 6)).total_seconds())
    week, tow = divmod(gps_seconds, 7 * 86_400)
    mjd_day = (start.date() - dt.date(1858, 11, 17)).days
    mjd_fraction = (
        start - dt.datetime.combine(start.date(), dt.time())
    ).seconds / 86_400

    lines = [
        f"#dP{start.year:4d} {start.month:2d} {start.day:2d} {start.hour:2d}"
        f" {start.minute:2d} {start.second:11.8f}     576   u+U IGS20 FIT  WHU",
        f"## {week:4d} {float(tow):15.8f} {300.0:14.8f} {mjd_day:5d}"
        f" {mjd_fraction:.13f}",
        "+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000",
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
        "%i    0    0    0    0      0      0      0      0         0",
        "%i    0    0    0    0      0      0      0      0         0",
        "/* TEST WUM NRT FIXTURE",
        "/*",
        "/*",
        "/*",
    ]
    for index in range(576):
        epoch = start + dt.timedelta(seconds=300 * index)
        seconds = epoch.second + epoch.microsecond / 1_000_000
        lines.append(
            f"*  {epoch.year:4d} {epoch.month:2d} {epoch.day:2d} {epoch.hour:2d}"
            f" {epoch.minute:2d} {seconds:11.8f}"
        )
        lines.append("PG01  15000.000000 -20000.000000   5000.000000    123.456789")
    lines.append("EOF")
    return "\n".join(lines) + "\n"


class _FakeFtp:
    """Duck-typed stand-in for ``ftplib.FTP`` serving a canned tree."""

    tree = {}
    connected_hosts = []

    def __init__(self, host, timeout=None):
        type(self).connected_hosts.append((host, timeout))

    def login(self):
        return "230"

    def voidcmd(self, _command):
        return "200"

    def retrbinary(self, command, sink, blocksize=8192):
        path = command.removeprefix("RETR ")
        payload = self._lookup(path)
        for offset in range(0, len(payload), blocksize):
            sink(payload[offset : offset + blocksize])
        return "226"

    def retrlines(self, command, collect):
        path = command.removeprefix("LIST ")
        payload = self._lookup(path)
        for line in payload.decode().splitlines():
            collect(line)
        return "226"

    def _lookup(self, path):
        try:
            return self.tree[path]
        except KeyError:
            raise distribution._FtpNotFound(
                f"550 {path}: No such file or directory"
            ) from None

    def quit(self):
        return "221"

    def close(self):
        return None


@pytest.fixture
def fake_ftp(monkeypatch):
    _FakeFtp.tree = {}
    _FakeFtp.connected_hosts = []
    monkeypatch.setattr(distribution, "_ftp_connect", _FakeFtp)
    return _FakeFtp


def test_wum_nrt_acquires_over_ftp_with_exact_provenance(fake_ftp, tmp_path):
    fake_ftp.tree[WUM_PATH] = gzip.compress(_wum_nrt_sp3_text().encode())

    product = data.ops_ultra_sp3("wum_nrt", WUM_DATE, issue="0500")
    request = distribution.request(product, [distribution.Distribution.direct()])
    acquired = distribution.acquire(request, cache_dir=str(tmp_path))

    assert acquired.provenance.resolved_identity.analysis_center == "wum_nrt"
    assert acquired.provenance.resolved_identity.solution_class == "near_real_time"
    assert fake_ftp.connected_hosts[0][0] == "igs.gnsswhu.cn"

    # Cache-first on the second acquisition: no new FTP connection.
    connections = len(fake_ftp.connected_hosts)
    distribution.acquire(request, cache_dir=str(tmp_path))
    assert len(fake_ftp.connected_hosts) == connections


def test_ftp_550_maps_to_archive_absence(fake_ftp, tmp_path):
    product = data.ops_ultra_sp3("wum_nrt", WUM_DATE, issue="0500")
    request = distribution.request(product, [distribution.Distribution.direct()])
    with pytest.raises(distribution.ProductNotPublished):
        distribution.acquire(request, cache_dir=str(tmp_path), retries=1)


def test_ftp_download_respects_the_byte_cap(fake_ftp, tmp_path):
    fake_ftp.tree[WUM_PATH] = b"x" * 4096

    product = data.ops_ultra_sp3("wum_nrt", WUM_DATE, issue="0500")
    request = distribution.request(product, [distribution.Distribution.direct()])
    # Oversize surfaces exactly as it does on the HTTP path: wrapped into the
    # acquisition's typed validation failure.
    with pytest.raises(distribution.ProductValidationFailure, match="byte limit"):
        distribution.acquire(
            request, cache_dir=str(tmp_path), retries=1, max_archive_bytes=1024
        )


def test_ftp_directory_urls_fetch_list_text(fake_ftp):
    listing = (
        b"-r--r--r--    1 0        0         1865742 Aug 04 06:30 "
        b"WUM0MGXNRT_20262150500_02D_05M_ORB.SP3.gz\n"
    )
    fake_ftp.tree["/pub/gps/products/mgex/2430/"] = listing

    download = distribution._download_ftp_once(
        "ftp://igs.gnsswhu.cn/pub/gps/products/mgex/2430/", 30.0, 1 << 20
    )
    objects = data.parse_archive_listing(download.archive.decode())
    newest = data.newest_published_product("wum_nrt", "sp3", objects)
    assert newest.issue == "0500"


@pytest.mark.network
def test_live_whu_listing_over_real_ftp():
    download = distribution._download_ftp_once(
        "ftp://igs.gnsswhu.cn/pub/gps/products/mgex/2430/", 30.0, 1 << 22
    )
    objects = data.parse_archive_listing(download.archive.decode())
    newest = data.newest_published_product("wum_nrt", "sp3", objects)
    assert newest is not None


# --- replies of a server that misbehaves ---------------------------------


class _Server:
    """A local FTP server whose control connections run `script(connection)`."""

    def __init__(self, script):
        self.script = script
        self.connections = 0
        self.stopped = threading.Event()
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            self.connections += 1
            with connection:
                try:
                    self.script(self, connection)
                except OSError:
                    pass  # The client has closed the connection.

    def stop(self):
        self.stopped.set()
        # On Linux `close` alone does not end an `accept` in another thread: the port
        # stays open, and whoever connects to it later gets the script of this test.
        try:
            self.listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # macOS: a listener is not connected, and `close` ends the `accept`.
        self.listener.close()
        self.thread.join(5.0)
        assert not self.thread.is_alive()


@pytest.fixture
def ftp_server(monkeypatch):
    servers = []

    def start(script):
        server = _Server(script)
        servers.append(server)
        monkeypatch.setattr(ftplib.FTP, "port", server.port)
        return server

    yield start
    for server in servers:
        server.stop()


def test_a_stopped_server_listens_no_more():
    server = _Server(_greets(b"220 Ready.\r\n"))
    server.stop()
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", server.port), timeout=1.0)


def _greets(greeting):
    return lambda _server, connection: connection.sendall(greeting)


def _repeats(part, pause=0.0):
    def script(server, connection):
        while not server.stopped.wait(pause):
            connection.sendall(part)

    return script


def _given_up(kind="connection", **options):
    """The transport failure of a fetch, which has to end within 5 s."""
    outcome = []

    def fetch():
        try:
            _fetch(retries=1, **options)
        except Exception as error:  # noqa: BLE001 - the test looks at it
            outcome.append(error)

    worker = threading.Thread(target=fetch, daemon=True)
    worker.start()
    worker.join(5.0)
    assert not worker.is_alive()
    (error,) = outcome
    assert isinstance(error, distribution.TransportFailure)
    assert error.kind == kind


def _fetch(retries=3, timeout_s=5.0, path="/product.gz", total_timeout_s=None):
    return distribution._download_http(
        f"ftp://127.0.0.1{path}",
        distribution.DistributionSource.DIRECT,
        distribution.EarthdataAuth(),
        timeout_s,
        total_timeout_s,
        retries,
        0.0,
        1 << 20,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("greeting", "kind", "connections"),
    [
        (b"421 Too many users.\r\n", "connection", 3),
        (b"", "connection", 3),
        (b"220-Welcome\r\n", "connection", 3),
        (b"garbage\r\n", "connection", 3),
        (b"\xff\xfe\r\n", "connection", 3),
        (b"2" * 9000 + b"\r\n", "connection", 3),
        (b"530 No anonymous access.\r\n", "ftp_perm", 1),
        # No product was asked for yet: not a missing file.
        (b"550 Go away.\r\n", "ftp_perm", 1),
    ],
    ids=["421", "closed", "cut off", "garbage", "bytes", "long", "530", "550"],
)
def test_a_failed_greeting_is_a_transport_failure(
    ftp_server, greeting, kind, connections
):
    server = ftp_server(_greets(greeting))
    with pytest.raises(distribution.TransportFailure) as caught:
        _fetch()
    assert caught.value.kind == kind
    assert server.connections == connections


@pytest.mark.parametrize(
    ("script", "kind"),
    [
        (_repeats(b"220-Welcome\r\n" * 100), "connection"),
        (_repeats(b"220-Welcome\r\n", pause=0.05), "timeout"),
        (_repeats(b"2", pause=0.05), "timeout"),
    ],
    ids=["endless", "slow lines", "slow line"],
)
def test_a_greeting_without_an_end_is_given_up(ftp_server, script, kind):
    server = ftp_server(script)
    _given_up(kind, timeout_s=0.5)
    assert server.connections == 1


def test_a_reply_after_the_greeting_has_the_same_limits(ftp_server):
    def script(server, connection):
        connection.sendall(b"220-Welcome\r\n 220 inner line\r\n220 Ready.\r\n")
        assert connection.recv(100) == b"USER anonymous\r\n"
        _repeats(b"331-More\r\n" * 100)(server, connection)

    ftp_server(script)
    _given_up()


@pytest.mark.parametrize("missing", [False, True])
def test_a_whole_session_over_sockets(ftp_server, missing):
    content = bytes(range(256)) * 64

    def script(_server, connection):
        replies = connection.makefile("rb")

        def turn(reply, command):
            connection.sendall(reply)
            assert replies.readline() == command

        turn(b"220-Welcome\r\n220 Ready.\r\n", b"USER anonymous\r\n")
        turn(b"331 Password?\r\n", b"PASS anonymous@\r\n")
        turn(b"230 In.\r\n", b"TYPE I\r\n")
        turn(b"200 OK\r\n", b"TYPE I\r\n")
        turn(b"200 OK\r\n", b"PASV\r\n")
        with socket.create_server(("127.0.0.1", 0)) as data_listener:
            port = data_listener.getsockname()[1]
            address = f"127,0,0,1,{port // 256},{port % 256}"
            turn(f"227 ({address})\r\n".encode(), b"RETR /product.gz\r\n")
            if missing:
                connection.sendall(b"550 No such file.\r\n")
            else:
                with data_listener.accept()[0] as transfer:
                    connection.sendall(b"150 Here it comes.\r\n")
                    transfer.sendall(content)
                connection.sendall(b"226 Done.\r\n")
            assert replies.readline() == b"QUIT\r\n"
            connection.sendall(b"221 Bye.\r\n")

    server = ftp_server(script)
    if missing:
        with pytest.raises(distribution.ProductNotPublished):
            _fetch()
    else:
        assert _fetch().archive == content
    assert server.connections == 1


def _answers(connection, turns):
    """Play the server: read each command and send its reply."""
    replies = connection.makefile("rb")
    for command, reply in turns:
        assert replies.readline() == command
        connection.sendall(reply)


_LOGIN = (
    (b"USER anonymous\r\n", b"331 Password?\r\n"),
    (b"PASS anonymous@\r\n", b"230 In.\r\n"),
)
_FILE = (b"/product.gz", b"TYPE I\r\n", b"RETR /product.gz\r\n")
_FOLDER = (b"/products/", b"TYPE A\r\n", b"LIST /products/\r\n")


def _refuses(refused, target, passive):
    """A session in which the reply to `refused` is a 550."""
    _, transfer_type, transfer = target

    def script(_server, connection):
        connection.sendall(b"220 Ready.\r\n")
        with socket.create_server(("127.0.0.1", 0)) as data_listener:
            port = data_listener.getsockname()[1]
            address = {
                b"PASV\r\n": f"227 (127,0,0,1,{port // 256},{port % 256})\r\n",
                b"EPSV\r\n": f"229 Extended (|||{port}|)\r\n",
            }[passive]
            once = (transfer_type, b"200 OK\r\n")
            turns = [*_LOGIN, once]
            if target is _FILE:
                turns.append(once)
            turns += [
                (passive, address.encode()),
                (transfer, b"150 Here it comes.\r\n"),
            ]
            for position, (command, _) in enumerate(turns):
                if command == refused:
                    turns[position:] = [(command, b"550 Refused.\r\n")]
                    if command == b"PASV\r\n":
                        turns.append((b"EPSV\r\n", b"550 Refused.\r\n"))
                    break
            replies = connection.makefile("rb")
            for command, reply in turns:
                assert replies.readline() == command
                connection.sendall(reply)
            if refused == b"data":
                with data_listener.accept()[0] as transfer_connection:
                    transfer_connection.sendall(b"some of it\r\n")
                connection.sendall(b"550 Read error.\r\n")
            replies.readline()

    return script


@pytest.mark.parametrize("passive", [b"PASV\r\n", b"EPSV\r\n"], ids=["ipv4", "ipv6"])
@pytest.mark.parametrize("target", [_FILE, _FOLDER], ids=["file", "folder"])
@pytest.mark.parametrize(
    "refused", ["USER", "PASS", "TYPE", "passive", "transfer", "data"]
)
def test_only_a_550_to_the_command_with_the_name_is_an_absence(
    ftp_server, monkeypatch, refused, target, passive
):
    if passive == b"EPSV\r\n":
        # As over IPv6, where the client sends EPSV alone.
        monkeypatch.setattr(
            distribution._FtpClient,
            "makepasv",
            lambda client: ftplib.parse229(
                client.sendcmd("EPSV"), client.sock.getpeername()
            ),
        )
    path, transfer_type, transfer = target
    command = {
        "USER": _LOGIN[0][0],
        "PASS": _LOGIN[1][0],
        "TYPE": transfer_type,
        "passive": passive,
        "transfer": transfer,
        "data": b"data",
    }[refused]
    server = ftp_server(_refuses(command, target, passive))
    with pytest.raises(distribution.AcquisitionError) as caught:
        _fetch(path=path.decode())
    described = distribution.describe_failure(caught.value)
    if refused == "transfer":
        assert (described.type, described.detail) == ("product_not_published", None)
    else:
        assert (described.type, described.detail) == ("transport_failure", "ftp_perm")
    # Neither is asked for again.
    assert server.connections == 1


@pytest.mark.parametrize("refused", [_LOGIN[1][0], b"RETR"], ids=["login", "file"])
def test_a_refused_login_does_not_lead_to_an_older_product(
    ftp_server, monkeypatch, tmp_path, refused
):
    asked = []

    def script(_server, connection):
        connection.sendall(b"220 Ready.\r\n")
        with socket.create_server(("127.0.0.1", 0)) as data_listener:
            port = data_listener.getsockname()[1]
            answers = {
                b"USER": b"331 Password?",
                b"PASS": b"230 In.",
                b"TYPE": b"200 OK",
                b"PASV": f"227 (127,0,0,1,{port // 256},{port % 256})".encode(),
                b"RETR": b"550 No such file.",
            }
            for line in connection.makefile("rb"):
                name = line.split()[0]
                if name == b"RETR":
                    asked.append(line)
                if line == refused:
                    connection.sendall(b"550 Refused.\r\n")
                    return
                connection.sendall(answers.get(name, b"221 Bye.") + b"\r\n")

    connect = distribution._ftp_connect
    monkeypatch.setattr(
        distribution,
        "_ftp_connect",
        lambda _host, timeout: connect("127.0.0.1", timeout=timeout),
    )
    server = ftp_server(script)
    noon = dt.datetime(2026, 8, 3, 12)
    options = {"cache_dir": str(tmp_path), "backoff_s": 0.0}
    if refused == b"RETR":
        with pytest.raises(data.NoProducts) as absent:
            data.fetch_merged_sp3(noon, centers=["wum_nrt"], **options)
        assert absent.value.reasons[0].reason == "product_not_published"
        assert len(asked) == server.connections > 1
    else:
        with pytest.raises(distribution.TransportFailure) as failed:
            data.fetch_merged_sp3(noon, centers=["wum_nrt"], **options)
        assert failed.value.kind == "ftp_perm"
        assert (server.connections, asked) == (1, [])


@pytest.mark.parametrize("refusal", [b"550 No.", b"502 No.", b"425 No.", b"200 No."])
def test_a_server_that_refuses_pasv_is_asked_with_epsv(ftp_server, refusal):
    def script(_server, connection):
        connection.sendall(b"220 Ready.\r\n")
        with socket.create_server(("127.0.0.1", 0)) as data_listener:
            port = data_listener.getsockname()[1]
            turns = (
                *_LOGIN,
                (b"TYPE I\r\n", b"200 OK\r\n"),
                (b"TYPE I\r\n", b"200 OK\r\n"),
                (b"PASV\r\n", refusal + b"\r\n"),
                (b"EPSV\r\n", f"229 Extended (|||{port}|)\r\n".encode()),
                (b"RETR /product.gz\r\n", b"150 Here it comes.\r\n"),
            )
            _answers(connection, turns)
            with data_listener.accept()[0] as transfer:
                transfer.sendall(b"orbit")
            connection.sendall(b"226 Done.\r\n")

    server = ftp_server(script)
    assert _fetch().archive == b"orbit"
    assert server.connections == 1


@pytest.mark.parametrize("target", [_FILE, _FOLDER], ids=["file", "folder"])
def test_a_transfer_that_does_not_end_is_given_up(ftp_server, target):
    path, transfer_type, transfer = target

    def script(server, connection):
        connection.sendall(b"220 Ready.\r\n")
        with socket.create_server(("127.0.0.1", 0)) as data_listener:
            port = data_listener.getsockname()[1]
            once = (transfer_type, b"200 OK\r\n")
            turns = [*_LOGIN, once, *([once] if target is _FILE else [])]
            address = f"227 (127,0,0,1,{port // 256},{port % 256})\r\n"
            turns.append((b"PASV\r\n", address.encode()))
            turns.append((transfer, b"150 Here it comes.\r\n"))
            _answers(connection, turns)
            with data_listener.accept()[0] as data_connection:
                # A listing in one line without an end.
                while not server.stopped.wait(0.02):
                    data_connection.sendall(b"x")

    server = ftp_server(script)
    started = time.monotonic()
    with pytest.raises(distribution.TransportFailure) as caught:
        _fetch(path=path.decode(), total_timeout_s=0.5)
    assert caught.value.kind == "timeout"
    assert 0.5 <= time.monotonic() - started < 4.0
    assert server.connections == 1


def test_the_total_time_holds_for_all_attempts(ftp_server, monkeypatch):
    server = ftp_server(_greets(b"421 Too many users.\r\n"))
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        threading.Event().wait(seconds)

    monkeypatch.setattr(distribution.time, "sleep", sleep)
    with pytest.raises(distribution.TransportFailure) as caught:
        distribution._download_http(
            "ftp://127.0.0.1/product.gz",
            distribution.DistributionSource.DIRECT,
            distribution.EarthdataAuth(),
            5.0,
            0.4,
            3,
            60.0,
            1 << 20,
            None,
            None,
        )
    assert caught.value.kind == "timeout"
    assert server.connections == 1
    # The wait for the next attempt would last longer than the time that is left.
    assert waits == []


def test_a_malformed_epsv_reply_is_a_transport_failure(ftp_server):
    def script(_server, connection):
        connection.sendall(b"220 Ready.\r\n")
        turns = (
            (b"USER anonymous\r\n", b"230 In.\r\n"),
            (b"TYPE I\r\n", b"200 OK\r\n"),
            (b"TYPE I\r\n", b"200 OK\r\n"),
            (b"PASV\r\n", b"502 Not here.\r\n"),
            (b"EPSV\r\n", b"229 Extended (|||abc|)\r\n"),
            (b"QUIT\r\n", b"221 Bye.\r\n"),
        )
        _answers(connection, turns)

    server = ftp_server(script)
    with pytest.raises(distribution.TransportFailure) as caught:
        _fetch()
    assert caught.value.kind == "connection"
    assert server.connections == 3


def test_a_listing_that_is_not_utf_8_is_a_transport_failure(ftp_server):
    def script(_server, connection):
        connection.sendall(b"220 Ready.\r\n")
        with socket.create_server(("127.0.0.1", 0)) as data_listener:
            port = data_listener.getsockname()[1]
            address = f"127,0,0,1,{port // 256},{port % 256}"
            turns = (
                (b"USER anonymous\r\n", b"230 In.\r\n"),
                (b"TYPE A\r\n", b"200 OK\r\n"),
                (b"PASV\r\n", f"227 ({address})\r\n".encode()),
                (b"LIST /products/\r\n", b"150 Here it comes.\r\n"),
            )
            _answers(connection, turns)
            with data_listener.accept()[0] as transfer:
                transfer.sendall(b"-r--r--r-- 1 0 0 5 Aug 04 06:30 \xff\xfe.SP3\r\n")
            connection.sendall(b"226 Done.\r\n")

    ftp_server(script)
    with pytest.raises(distribution.TransportFailure) as caught:
        distribution._download_ftp_once("ftp://127.0.0.1/products/", 5.0, 1 << 20)
    assert caught.value.kind == "connection"

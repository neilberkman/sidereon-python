"""Long calls let other Python threads run, and short calls keep the GIL.

The interpreter's own thread switching is turned off for these tests, so a second
thread advances only when a call releases the GIL. A call that keeps the GIL can
never let it run, however long it takes. A call that releases it is repeated until
the operating system has started the waiting thread in the meantime.
"""

import _thread
import os
import signal
import subprocess
import sys
import textwrap
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES
from test_nequick_arithmetic import (
    FEW,
    NAV,
    OBS,
    SP3,
    broadcast,
    exact_epoch,
    navigation,
    observations,
    precise,
    rinex_options,
    sp3,
    values,
)
from test_reference_models import _galileo_msm
from test_sbas_unassigned_mask import _mask_body

GAL = "GAL    2.8250e+01"
ATTEMPTS = 5_000
LONG_NAV = Path(CORE_FIXTURES) / "nav" / "ESBC00DNK_R_20201770000_01D_MN.rnx"
LONG_OBS = (
    Path(CORE_FIXTURES) / "obs" / "ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"
)
MODERN_NAV = Path(CORE_FIXTURES) / "nav" / "BRD400DLR_S_20261800000_01H_MN_trim.rnx"
SHORT_OBS = Path(CORE_FIXTURES) / "obs" / "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"

pytestmark = pytest.mark.filterwarnings(
    "ignore:spp_robust_fde_driver is deprecated:DeprecationWarning"
)


@pytest.fixture
def no_thread_switching():
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1_000_000.0)
    yield
    sys.setswitchinterval(interval)


def run_beside(call, action=lambda: None, attempts=ATTEMPTS):
    """Repeat ``call`` until another thread has run ``action`` during it.

    Returns the last result, and whether the thread has run.
    """
    gate = threading.Lock()
    gate.acquire()
    done = []

    def wait_then_act():
        with gate:
            action()
            done.append(True)

    thread = threading.Thread(target=wait_then_act)
    thread.start()
    result, ran = None, False
    try:
        # From here on, only `call` can give the GIL to the other thread.
        gate.release()
        for _ in range(attempts):
            result = call()
            if done:
                ran = True
                break
    finally:
        thread.join()
    return result, ran


def solve_static():
    config = precise(GAL, FEW)
    options = s.StaticSolveOptions(initial_position_m=config.initial_guess[:3])
    return lambda: s.solve_static(sp3(), [s.StaticEpoch(config)], options)


def solve_static_broadcast():
    config = broadcast(GAL)
    options = s.StaticSolveOptions(initial_position_m=config.initial_guess[:3])
    return lambda: s.solve_static(navigation(GAL), [s.StaticEpoch(config)], options)


def solve_spp_from_rinex_obs():
    nav, obs = navigation(GAL), observations(OBS)
    options = rinex_options(obs)
    return lambda: s.solve_spp_from_rinex_obs(nav, obs, options)


def qc_fde():
    config = precise(GAL, FEW)
    return lambda: s.qc_fde(sp3(), config)


def qc_fde_broadcast():
    nav, config = navigation(GAL), broadcast(GAL)
    return lambda: s.qc_fde_broadcast(nav, config)


def solve_spp_robust_fde():
    config, robust = precise(GAL, FEW), s.SppRobustConfig()
    return lambda: s.solve_spp_robust_fde(sp3(), config, robust)


def solve_with_fallback():
    nav, config, products = navigation(GAL), precise(GAL), [sp3()]
    return lambda: s.solve_with_fallback(products, nav, config)


def solve_broadcast():
    nav, config = navigation(GAL), broadcast(GAL)
    return lambda: s.solve_broadcast(nav, config)


def solve_with_placement_pseudoranges():
    config = precise(GAL)
    options = s.SppPlacementOptions(
        {o.satellite_id: o.pseudorange_m for o in config.observations}
    )
    return lambda: s.solve_with_placement_pseudoranges(sp3(), config, options)


def ssr_corrected(nav, store):
    action = s.MissingCorrectionAction.FALL_BACK_TO_BROADCAST
    return s.SsrCorrectedEphemeris(nav, store, fallback=s.SsrFallbackPolicy(action))


def broadcast_placement():
    config = broadcast(GAL)
    options = s.SppPlacementOptions(
        {o.satellite_id: o.pseudorange_m for o in config.observations}
    )
    return config, options


def solve_with_sbas_corrections():
    source = s.SbasCorrectedEphemeris(navigation(GAL), s.SbasCorrectionStore(), "S20")
    config, options = broadcast_placement()
    return lambda: s.solve_with_placement_pseudoranges(source, config, options)


def solve_with_ssr_corrections():
    source = ssr_corrected(navigation(GAL), s.SsrCorrectionStore())
    config, options = broadcast_placement()
    return lambda: s.solve_with_placement_pseudoranges(source, config, options)


def solve_spp():
    config = precise(GAL)
    return lambda: s.solve_spp(sp3(), config)


def solve_spp_exact():
    config = precise(GAL)
    epoch = exact_epoch(config)
    return lambda: s.solve_spp_exact(sp3(), config, epoch)


def solve_spp_with_doppler_velocity():
    config = precise(GAL)
    return lambda: s.solve_spp_with_doppler_velocity(sp3(), config, [])


def load_sp3():
    data = SP3.read_bytes()
    return lambda: s.load_sp3(data)


def load_sp3_bytearray():
    data = bytearray(SP3.read_bytes())
    return lambda: s.load_sp3(data)


def write_sp3():
    return lambda: sp3().to_sp3_string()


def merge_sp3():
    return lambda: s.merge_sp3([sp3(), sp3()])


def parse_rinex_nav():
    text = LONG_NAV.read_text()
    return lambda: s.parse_rinex_nav(text)


def load_rinex_obs():
    return lambda: s.load_rinex_obs(LONG_OBS)


def write_rinex_obs():
    obs = s.load_rinex_obs(LONG_OBS)
    return lambda: obs.to_rinex_string()


def tle():
    return s.Tle(
        "1 25544U 98067A   20176.51032407  .00000884  00000-0  23898-4 0  9992",
        "2 25544  51.6445 321.5251 0002572  78.5461  23.3170 15.49458073233206",
        policy=s.TlePolicy.LENIENT,
    )


START_US = 1_593_000_000_000_000
MINUTE_US = 60_000_000


def epochs_us(count):
    return START_US + np.arange(count, dtype=np.int64) * MINUTE_US


def propagate_tle():
    satellite, epochs = tle(), epochs_us(5_000)
    return lambda: satellite.propagate(epochs)


def tle_look_angles():
    satellite, epochs = tle(), epochs_us(1_000)
    station = s.GroundStation(55.0, 8.0, 0.0)
    return lambda: satellite.look_angles(station, epochs)


def constellation_passes():
    fleet = s.Constellation([tle()] * 4)
    station = s.GroundStation(55.0, 8.0, 0.0)
    return lambda: fleet.passes(station, START_US, START_US + 1_440 * MINUTE_US)


def moon_phases():
    return lambda: s.moon_phases(START_US, START_US + 31 * 1_440 * MINUTE_US)


def araim():
    sats = [
        ("G01", [0.0225, 0.9951, -0.0966]),
        ("G02", [0.6750, -0.6900, -0.2612]),
        ("G03", [0.0723, -0.6601, -0.7477]),
        ("G04", [-0.9398, 0.2553, -0.2269]),
        ("G05", [-0.5907, -0.7539, -0.2877]),
    ]
    geometry = s.AraimGeometry(
        [s.AraimRow(sat, los, 0.7) for sat, los in sats],
        s.Wgs84Geodetic(0.0, 0.0, 0.0),
        [s.GnssSystem.GPS],
    )
    model = s.SatelliteIsmModel(0.75, 0.5, 0.5, 1.0e-5)
    ism = s.Ism([s.ConstellationIsm(s.GnssSystem.GPS, 1.0e-4, model)], [])
    allocation = s.IntegrityAllocation.lpv_200()
    return lambda: s.araim(geometry, ism, allocation)


def locate_source_batch():
    corners = [(0.0, 0.0), (410.0, 5.0), (395.0, 300.0), (-10.0, 320.0), (180.0, 140.0)]
    events = np.array(
        [[np.hypot(x - 100.0, y - 90.0) / 343.0 for x, y in corners]] * 200
    )
    sensors = [s.Sensor(corner) for corner in corners]
    return lambda: s.locate_source_batch(sensors, events, 343.0)


LONG_CALLS = [
    solve_static,
    solve_static_broadcast,
    solve_spp_from_rinex_obs,
    qc_fde,
    qc_fde_broadcast,
    solve_spp_robust_fde,
    solve_with_fallback,
    solve_broadcast,
    solve_with_placement_pseudoranges,
    solve_with_sbas_corrections,
    solve_with_ssr_corrections,
    solve_spp,
    solve_spp_exact,
    solve_spp_with_doppler_velocity,
    load_sp3,
    load_sp3_bytearray,
    write_sp3,
    merge_sp3,
    parse_rinex_nav,
    load_rinex_obs,
    write_rinex_obs,
    propagate_tle,
    tle_look_angles,
    constellation_passes,
    moon_phases,
    araim,
    locate_source_batch,
]


def lambert_battin():
    r1 = np.array([2.5, 0.0, 0.0]) * 6378.1363
    r2 = np.array([1.9151111, 1.6069690, 0.0]) * 6378.1363
    v1 = np.array([0.0, 4.999792554221911, 0.0])
    return lambda: s.lambert_battin(r1, r2, v1, 4560.0)


def propagate_tle_to_one_epoch():
    satellite, epochs = tle(), epochs_us(1)
    return lambda: satellite.propagate(epochs)


def tle_pass_in_one_orbit():
    satellite, station = tle(), s.GroundStation(55.0, 8.0, 0.0)
    return lambda: satellite.find_passes(station, START_US, START_US + 95 * MINUTE_US)


def load_short_rinex_obs():
    data = SHORT_OBS.read_bytes()
    return lambda: s.load_rinex_obs(data)


def interpolate_sp3():
    epoch = float(sp3().epochs_j2000_seconds[2]) + 450.0
    satellite = sp3().satellites[0]
    return lambda: sp3().interpolate(satellite, np.array([epoch]))


SHORT_CALLS = [
    lambert_battin,
    propagate_tle_to_one_epoch,
    tle_pass_in_one_orbit,
    load_short_rinex_obs,
    interpolate_sp3,
]


@pytest.mark.usefixtures("no_thread_switching")
@pytest.mark.parametrize("prepare", LONG_CALLS, ids=lambda prepare: prepare.__name__)
def test_another_thread_runs_during_a_long_call(prepare):
    _, ran = run_beside(prepare())
    assert ran


@pytest.mark.usefixtures("no_thread_switching")
@pytest.mark.parametrize("prepare", SHORT_CALLS, ids=lambda prepare: prepare.__name__)
def test_a_short_call_keeps_the_gil(prepare):
    _, ran = run_beside(prepare(), attempts=200)
    assert not ran


@pytest.mark.usefixtures("no_thread_switching")
def test_interrupt_is_raised_after_the_call():
    config = precise(GAL)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_beside(lambda: s.solve_spp(sp3(), config), _thread.interrupt_main)
    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.mark.usefixtures("no_thread_switching")
def test_exceptions_are_raised_as_before():
    config = precise(GAL, (1, 1))

    def call():
        with pytest.raises(s.SolveError) as caught:
            s.solve_spp(sp3(), config)
        return str(caught.value)

    alone = call()
    message, ran = run_beside(call)
    assert ran
    assert message == alone


@pytest.mark.usefixtures("no_thread_switching")
def test_a_source_changed_during_a_solve_leaves_the_solve_as_it_was():
    nav = s.parse_rinex_nav(NAV.read_text())
    config = broadcast(GAL)
    expected = values(s.solve_broadcast(nav, config))
    prefer_modern = s.NavMessagePreference.PREFER_MODERN
    solution, ran = run_beside(
        lambda: s.solve_broadcast(nav, config),
        lambda: nav.set_message_preference(prefer_modern),
    )
    assert ran
    assert nav.message_preference == prefer_modern
    assert values(solution) == expected


MODERN_EPOCH_J2000_S = (
    datetime(2026, 6, 29, 0, 30) - datetime(2000, 1, 1, 12)
).total_seconds()


def store_state(nav):
    satellites = sorted({record.satellite for record in nav.modern_records})
    selected = [
        nav.select_modern_record_at(satellite, MODERN_EPOCH_J2000_S)
        for satellite in satellites
    ]
    return (
        [(r.satellite, r.message, r.week, r.issue) for r in nav.records],
        [(r.satellite, r.message) for r in nav.modern_records],
        [(r.satellite, r.message) for r in selected if r is not None],
        nav.glonass_record_count,
        len(nav.sbas_records),
        nav.message_preference,
        nav.selection_policy,
        nav.leap_seconds,
        repr(nav.iono_corrections),
        repr(nav.skipped),
        repr(nav.departures),
        nav.glonass_frequency_channels,
    )


@pytest.mark.usefixtures("no_thread_switching")
@pytest.mark.parametrize("from_text", [True, False])
def test_a_store_changed_during_a_solve_keeps_its_other_contents(from_text):
    modern = s.parse_rinex_nav(MODERN_NAV.read_text()).modern_records
    assert modern

    def build():
        nav = s.parse_rinex_nav(NAV.read_text())
        if not from_text:
            nav = s.BroadcastEphemeris.from_records(nav.records, modern_records=modern)
        nav.extend_modern_records(modern)
        nav.set_beidou_spp_signals(s.BeidouSppSignal.B2A_DATA, s.BeidouSppSignal.B1C)
        nav.set_selection_policy(s.BroadcastSelectionPolicy.LATEST_USABLE)
        return nav

    changed, plain, config = build(), build(), broadcast(GAL)
    prefer_modern = s.NavMessagePreference.PREFER_MODERN
    plain.set_message_preference(prefer_modern)
    _, ran = run_beside(
        lambda: s.solve_broadcast(changed, config),
        lambda: changed.set_message_preference(prefer_modern),
    )
    assert ran
    state = store_state(changed)
    assert state[2]
    assert state == store_state(plain)
    assert values(s.solve_broadcast(changed, config)) == values(
        s.solve_broadcast(plain, config)
    )


def ssr_store():
    frame_path = Path(CORE_FIXTURES) / "ssr" / "SSRA02IGS0_2026181234930_1060.hex"
    frame = bytes.fromhex(frame_path.read_text(encoding="ascii"))
    message = s.decode_ssr_message(s.decode_rtcm(frame)[0].encode())
    store = s.SsrCorrectionStore()
    return (
        ssr_corrected(navigation(GAL), store),
        lambda: store.ingest_ssr(message, 2425, 344_970.0),
        lambda: store.orbit("G30"),
    )


def sbas_store():
    mask = s.decode_sbas_block(_mask_body([0, 70, 119]), s.SbasWireForm.BODY226)
    store = s.SbasCorrectionStore()
    return (
        s.SbasCorrectedEphemeris(navigation(GAL), store, "S20"),
        lambda: store.ingest(mask, "S20", 2360, 259200.0),
        lambda: store.unassigned_mask_corrections("S20"),
    )


@pytest.mark.usefixtures("no_thread_switching")
@pytest.mark.parametrize("corrections", [sbas_store, ssr_store])
def test_corrections_added_during_a_solve_leave_the_solve_as_it_was(corrections):
    source, add, added = corrections()
    config, options = broadcast_placement()

    def solve():
        return s.solve_with_placement_pseudoranges(source, config, options)

    expected = values(solve())
    assert added() is None
    solution, ran = run_beside(solve, add)
    assert ran
    assert added() is not None
    assert values(solution) == expected


def test_a_source_changed_by_a_callback_of_the_call_is_refused():
    nav = s.parse_rinex_nav(NAV.read_text())
    options = s.RinexSppOptions(signal_policy=s.SignalPolicy.default_for(3.05))
    count = nav.modern_record_count

    def change(*_):
        nav.extend_modern_records([])

    with pytest.raises(RuntimeError, match="Already borrowed"):
        s.spp_inputs_from_rtcm_msm(nav, [_galileo_msm(1, 5)], options, change)
    nav.extend_modern_records([])
    assert nav.modern_record_count == count


# Each program runs in an interpreter of its own with a time limit, because a
# thread that waits while it holds the GIL stops the whole process.
PROGRAM_START = """
import gc, os, signal, sys, threading, time
import sidereon as s
import test_nequick_arithmetic as t
from test_reference_models import _galileo_msm

GAL = "GAL    2.8250e+01"
OPTIONS = s.RinexSppOptions(signal_policy=s.SignalPolicy.default_for(3.05))
TEXT = t.NAV.read_text()

def nav():
    return s.parse_rinex_nav(TEXT)

def change(store):
    store.set_message_preference(s.NavMessagePreference.PREFER_MODERN)

def try_change(store):
    try:
        change(store)
        return "changed"
    except RuntimeError as error:
        return str(error)

def with_callback(store, callback):
    s.spp_inputs_from_rtcm_msm(store, [_galileo_msm(1, 5)], OPTIONS, callback)

def solve_until(store, stop):
    config = t.broadcast(GAL)
    while not stop.is_set():
        s.solve_broadcast(store, config)
"""

CALLBACK_JOINS_WRITER = """
store, results = nav(), []

def callback(*_):
    writer = threading.Thread(target=lambda: results.append(try_change(store)))
    writer.start()
    writer.join()

with_callback(store, callback)
assert results and set(results) == {"Already borrowed"}, results
"""

CROSSED_CALLBACKS = """
one, two = nav(), nav()
both, results = threading.Barrier(2), []

def run(read, write):
    def callback(*_):
        both.wait()
        results.append(try_change(write))
        both.wait()
    with_callback(read, callback)

threads = [threading.Thread(target=run, args=a) for a in ((one, two), (two, one))]
[thread.start() for thread in threads]
[thread.join() for thread in threads]
assert results and set(results) == {"Already borrowed"}, results
"""

WRITER_BESIDE_SOLVES = """
store, stop = nav(), threading.Event()
threads = [threading.Thread(target=solve_until, args=(store, stop)) for _ in range(4)]
[thread.start() for thread in threads]
for _ in range(20):
    change(store)
    time.sleep(0.005)
stop.set()
[thread.join() for thread in threads]
"""

FORK_DURING_READ = """
store, stop = nav(), threading.Event()
thread = threading.Thread(target=solve_until, args=(store, stop))
thread.start()
for _ in range(10):
    time.sleep(0.013)
    child = os.fork()
    if child == 0:
        change(store)
        os._exit(0)
    assert os.waitpid(child, 0)[1] == 0
stop.set()
thread.join()
"""

INTERRUPT_BESIDE_READER = """
signal.signal(signal.SIGINT, signal.default_int_handler)
store, inside, leave = nav(), threading.Event(), threading.Event()

def callback(*_):
    inside.set()
    leave.wait()

thread = threading.Thread(target=with_callback, args=(store, callback))
thread.start()
inside.wait()
assert try_change(store) == "Already borrowed"
try:
    signal.raise_signal(signal.SIGINT)
    time.sleep(30)
except KeyboardInterrupt:
    interrupted = True
leave.set()
thread.join()
assert interrupted
"""

ATTITUDE_PROVIDER = """
orbit = s.OrbitAttitudeTrajectory.from_broadcast(nav(), "G05")
missing = s.OrbitAttitudeTrajectory.from_broadcast(nav(), "C60")
provider = s.GnssAttitudeProvider(s.GnssAttitudeLaw.for_block(s.GnssBlock.GPS_IIR))
start = float(t.broadcast(GAL).t_rx_j2000_s)

class Finalized:
    waiting = set()
    def __init__(self):
        self.cycle = self
        self.waiting.add(id(self))
    def __del__(self):
        [None for _ in range(2_000)]
        self.waiting.discard(id(self))

calls = [
    lambda: provider.attitude(orbit, start),
    lambda: provider.attitude(missing, start),
    lambda: provider.clear_cache(),
    lambda: repr(provider),
    lambda: provider.attitude_batch(orbit, [start, start + 30.0]),
]
gc.set_threshold(3, 2, 2)
sys.setswitchinterval(1e-6)
end = time.monotonic() + 3.0

def run(first):
    count = first
    while time.monotonic() < end:
        if len(Finalized.waiting) < 50:
            Finalized()
        try:
            calls[count % len(calls)]()
        except (s.GnssAttitudeError, RuntimeError):
            pass
        count += 1

threads = [threading.Thread(target=run, args=(k,)) for k in range(4)]
[thread.start() for thread in threads]
[thread.join() for thread in threads]
"""

DAEMON_THREADS_AT_EXIT = """
config, precise, store = t.broadcast(GAL), t.precise(GAL), nav()

def solve():
    while True:
        s.solve_broadcast(store, config)
        s.solve_spp_batch(t.sp3(), [precise] * 4)

for _ in range(4):
    threading.Thread(target=solve, daemon=True).start()
time.sleep(0.2)
"""

DAEMON_THREADS_JOINED_AT_EXIT = """
import atexit

store, stop = nav(), threading.Event()
threads = [
    threading.Thread(target=solve_until, args=(store, stop), daemon=True)
    for _ in range(4)
]

@atexit.register
def join():
    stop.set()
    [thread.join() for thread in threads]
    s.solve_broadcast(store, t.broadcast(GAL))

[thread.start() for thread in threads]
time.sleep(0.1)
"""

DAEMON_THREADS_RAISING_AT_EXIT = """
text = "x" * 300_000
orbit = s.OrbitAttitudeTrajectory.from_broadcast(nav(), "C60")
provider = s.GnssAttitudeProvider(s.GnssAttitudeLaw.for_block(s.GnssBlock.GPS_IIR))
start = float(t.broadcast(GAL).t_rx_j2000_s)

def fail(call, *args):
    while True:
        try:
            call(*args)
        except (s.SidereonError, RuntimeError, ValueError):
            pass

for call in ((s.parse_rinex_nav, text), (provider.attitude, orbit, start)):
    for _ in range(2):
        threading.Thread(target=fail, args=call, daemon=True).start()
time.sleep(0.15)
"""

FORK_DURING_FIRST_SOLVE = """
import warnings

warnings.simplefilter("ignore")
config = t.precise(GAL)

for _ in range(8):
    product, started = s.load_sp3(t.SP3), threading.Event()

    def solve():
        started.set()
        s.solve_spp_batch(product, [config] * 2, parallel=False)

    thread = threading.Thread(target=solve)
    thread.start()
    started.wait()
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(120)  # wall time: a debug build takes long on a busy machine
        s.solve_spp_batch(product, [config] * 2, parallel=False)
        os._exit(0)
    assert os.waitpid(child, 0)[1] == 0
    thread.join()
"""

# A call that takes about 3 s and lets other threads run.
LONG_CALL = """
import ctypes

config, product = t.precise(GAL), s.load_sp3(t.SP3)

def solves(n):
    s.solve_spp_batch(product, [config] * n, parallel=False)

solves(1)
# One solve takes milliseconds in a release build, more than a second in a debug build.
many, took = 0, 0.0
while took < 0.2:
    many = 4 * many or 1
    start = time.monotonic()
    solves(many)
    took = time.monotonic() - start
many = max(1, round(3 * many / took))

def start_long():
    thread = threading.Thread(target=solves, args=(many,), daemon=True)
    thread.start()
    time.sleep(0.2)
    return thread

def reap(child):
    if child == 0:
        os._exit(0)
    assert os.waitpid(child, 0)[1] == 0
"""

FORK_BESIDE_LONG_CALLS = (
    LONG_CALL
    + """
gaps, stop = [0.0], threading.Event()

def tick():
    last = time.monotonic()
    while not stop.is_set():
        time.sleep(0.001)
        now = time.monotonic()
        gaps[0], last = max(gaps[0], now - last), now

ticker = threading.Thread(target=tick)
ticker.start()
first = start_long()
threading.Timer(0.1, solves, (many,)).start()
start = time.monotonic()
reap(os.fork())
waited = time.monotonic() - start
time.sleep(0.5)
assert first.is_alive()
stop.set()
ticker.join()
assert waited < 1.5, waited
assert gaps[0] < 1.0, gaps
os._exit(0)
"""
)

INTERRUPT_DURING_FORK = (
    LONG_CALL
    + """
hits = []

def hook():
    hits.append(1)

os.register_at_fork(after_in_parent=hook)
signal.signal(signal.SIGINT, signal.default_int_handler)
for count in range(3):
    first = start_long()
    threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGINT)).start()
    try:
        if os.fork() == 0:
            os._exit(0)
        time.sleep(2)
        sys.exit("no KeyboardInterrupt")
    except KeyboardInterrupt:
        assert first.is_alive()
    assert len(hits) == count + 1
    first.join()
print("still usable")
"""
)

# Neither code that handles a failed fork nor Python code that C code calls after its
# fork is a hook that the exception has to wait for.
INTERRUPT_BEFORE_OTHER_CODE = (
    LONG_CALL
    + """
import operator, resource

class Alarm(Exception):
    pass

def alarm(*_):
    raise Alarm

def work():
    end = time.monotonic() + 5
    while time.monotonic() < end:
        pass

def failed_fork():
    resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    try:
        if os.fork() == 0:
            os._exit(0)
    except OSError:
        work()
    work()

def fork_called_by_c():
    def after():
        if parent != os.getpid():
            os._exit(0)
        work()

    parent = os.getpid()
    list(map(operator.methodcaller("__call__"), [os.fork, after]))

signal.signal(signal.SIGALRM, alarm)
for run in (fork_called_by_c, failed_fork):
    first = start_long()
    start = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, 0.1)
    try:
        run()
        sys.exit("no Alarm")
    except Alarm:
        waited = time.monotonic() - start
    assert waited < 3, (run, waited)
    first.join()
"""
)

# The child of the handler goes on in the outer fork as its parent.
FORK_IN_A_SIGNAL_HANDLER = (
    LONG_CALL
    + """
inner = []

def handler(*_):
    if not inner:
        inner.append(os.fork())
        if inner[0] == 0:
            os.close(2)  # the hook of `logging` complains about the outer fork

def shortest():
    times = []
    for _ in range(5):
        start = time.monotonic()
        try:
            s.parse_rinex_nav("x" * 200_000)  # long text, refused at once
        except s.SidereonError:
            pass
        times.append(time.monotonic() - start)
    return min(times)

signal.signal(signal.SIGUSR1, handler)
first = start_long()
threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGUSR1)).start()
outer = os.fork()
if outer == 0:
    os._exit(0)
assert os.waitpid(outer, 0)[1] == 0
assert inner
late = shortest() > 0.25
if inner[0] == 0:
    os._exit(late)
assert os.waitpid(inner[0], 0)[1] == 0
assert not late
os._exit(0)
"""
)

# An exception that waits for the end of `os.fork` neither slows a hook nor ends it.
# One hook is there at the first fork, one is not.
INTERRUPT_BEFORE_SLOW_HOOKS = (
    LONG_CALL
    + """
class Alarm(Exception):
    pass

def alarm(*_):
    raise Alarm

def hook():
    start = time.monotonic()
    for _ in range(passes):
        pass
    times.append(time.monotonic() - start)

passes, times = 0, []
signal.signal(signal.SIGALRM, alarm)
for count in (1, 2):
    os.register_at_fork(after_in_parent=hook)
    reap(os.fork())
    # About 0.1, 1 and 10 ms.
    for passes in (10_000, 100_000, 1_000_000):
        first = start_long()
        times.clear()
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        try:
            if os.fork() == 0:
                os._exit(0)
            time.sleep(2)
            sys.exit("no Alarm")
        except Alarm:
            assert len(times) == count, (passes, times)
        first.join()
"""
)

# Python ignores what a signal raises in a hook written in Python, so a signal that is
# still pending in one is lost. The hooks written in C handle no signal.
LATE_INTERRUPTS = """
import functools, os, signal, sys, threading, time, warnings

def hook():
    for _ in range(100_000):
        pass

def start_timer(delay):
    return functools.partial(signal.setitimer, signal.ITIMER_REAL, delay)

class Alarm(Exception):
    pass

def alarm(*_):
    raise Alarm

def fork():
    try:
        if os.fork() == 0:
            os._exit(0)
        time.sleep(1)
        return "lost"
    except Alarm:
        return "raised"

warnings.simplefilter("ignore")
signal.signal(signal.SIGALRM, alarm)
"""

# The hooks before a fork run in the reverse order: that of sidereon, the timer, `sum`.
INTERRUPT_IN_THE_FORK_ITSELF = (
    LATE_INTERRUPTS
    + """
os.register_at_fork(before=functools.partial(sum, range(2_000_000)))
os.register_at_fork(before=start_timer(0.001))
import sidereon
os.register_at_fork(after_in_parent=hook)

results = [fork() for _ in range(20)]
assert results == ["raised"] * 20, results
"""
)

# The hooks before a fork: `free.release`, that of sidereon, `hook`. The other thread
# gets the GIL in a pause of the wait, in which it sends the signal and ends the last
# call. That call reads the marker of a cache entry from a pipe.
INTERRUPT_IN_THE_LAST_PAUSE = (
    LATE_INTERRUPTS
    + """
import datetime, pathlib, tempfile

os.register_at_fork(before=hook)
import sidereon
from sidereon import data, distribution, exact_cache

identity = distribution.identity(data.mgex_sp3("cod", datetime.date(2026, 7, 12)))
free = threading.Lock()
free.acquire()
os.register_at_fork(before=free.release)
sys.setswitchinterval(10)

def call(path):
    try:
        with exact_cache.open_single_flight(
            path, identity, distribution.DistributionSource.IN_MEMORY
        ):
            pass
    except OSError:
        # The marker is empty.
        pass

def interrupt(pipe):
    free.acquire()
    os.kill(os.getpid(), signal.SIGALRM)
    os.close(pipe)

results = []
with tempfile.TemporaryDirectory() as folder:
    for count in range(20):
        path = pathlib.Path(folder, str(count), identity.official_filename)
        marker = path.parent / exact_cache.CONTROL_DIRECTORY / "current.json"
        marker.parent.mkdir(parents=True)
        os.mkfifo(marker)
        reader = threading.Thread(target=call, args=(path,))
        reader.start()
        # Returns when the call reads.
        pipe = os.open(marker, os.O_WRONLY)
        marker.unlink()
        marker.touch()
        thread = threading.Thread(target=interrupt, args=(pipe,))
        thread.start()
        results.append(fork())
        thread.join()
        reader.join()
assert results == ["raised"] * 20, results
"""
)

FORK_IN_C_THEN_FORK = (
    LONG_CALL
    + """
first = start_long()
child = ctypes.PyDLL(None).fork()
if child == 0:
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(120)
    ctypes.pythonapi.PyOS_AfterFork_Child()
    start = time.monotonic()
    reap(os.fork())
    os._exit(time.monotonic() - start > 0.25)
assert os.waitpid(child, 0)[1] == 0
os._exit(0)
"""
)

PROGRAMS = {
    "fork_beside_long_calls": FORK_BESIDE_LONG_CALLS,
    "fork_interrupted": INTERRUPT_DURING_FORK,
    "fork_in_c_then_fork": FORK_IN_C_THEN_FORK,
    "fork_in_a_signal_handler": FORK_IN_A_SIGNAL_HANDLER,
    "fork_interrupted_before_other_code": INTERRUPT_BEFORE_OTHER_CODE,
    "fork_interrupted_before_slow_hooks": INTERRUPT_BEFORE_SLOW_HOOKS,
    "fork_during_first_solve": FORK_DURING_FIRST_SOLVE,
    "daemon_threads_raising_at_exit": DAEMON_THREADS_RAISING_AT_EXIT,
    "daemon_threads_at_exit": DAEMON_THREADS_AT_EXIT,
    "daemon_threads_joined_at_exit": DAEMON_THREADS_JOINED_AT_EXIT,
    "callback_joins_writer": CALLBACK_JOINS_WRITER,
    "crossed_callbacks": CROSSED_CALLBACKS,
    "writer_beside_solves": WRITER_BESIDE_SOLVES,
    "fork_during_read": FORK_DURING_READ,
    "interrupt_beside_reader": INTERRUPT_BESIDE_READER,
    "attitude_provider": ATTITUDE_PROVIDER,
}


def run_program(program):
    path = os.pathsep.join([str(Path(__file__).parent), *filter(None, sys.path)])
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Exception ignored" not in done.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize(
    "program",
    [INTERRUPT_IN_THE_FORK_ITSELF, INTERRUPT_IN_THE_LAST_PAUSE],
    ids=["in_the_fork_itself", "in_the_last_pause"],
)
def test_late_interrupts_of_a_fork_are_raised(program):
    run_program(program)


@pytest.mark.parametrize("name", PROGRAMS)
def test_threads_do_not_stop_the_process(name):
    if name.startswith("fork_") and not hasattr(os, "fork"):
        pytest.skip("needs os.fork")
    if name == "fork_in_c_then_fork" and sys.version_info >= (3, 13):
        pytest.skip("PyOS_AfterFork_Child needs PyOS_BeforeFork")
    run_program(PROGRAM_START + PROGRAMS[name])

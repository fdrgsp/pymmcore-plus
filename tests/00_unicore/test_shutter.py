from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

from pymmcore_plus.experimental.unicore import ShutterDevice, SimpleCameraDevice
from pymmcore_plus.experimental.unicore.core import _unicore
from pymmcore_plus.experimental.unicore.core._unicore import UniMMCore

if TYPE_CHECKING:
    from collections.abc import Callable

DEV = "ShutterDevice"
CAM = "Camera"


class MyShutterDevice(ShutterDevice):
    """Example State device (e.g., filter wheel, objective turret)."""

    _is_open: bool = False

    def set_open(self, open: bool) -> None:
        self._is_open = open

    def get_open(self) -> bool:
        return self._is_open


def _load_state_device(core: UniMMCore, adapter: MyShutterDevice | None = None) -> None:
    """Load either a Python or C++ State device."""
    if DEV in core.getLoadedDevices():
        core.unloadDevice(DEV)

    if adapter is not None:
        core.loadPyDevice(DEV, adapter)
    else:
        core.loadDevice(DEV, "DemoCamera", "DShutter")
    core.initializeDevice(DEV)


@pytest.fixture(params=["python", "cpp"])
def unicore(request: pytest.FixtureRequest) -> UniMMCore:
    """Fixture providing a core with a loaded state device."""
    core = UniMMCore()
    dev = MyShutterDevice() if request.param == "python" else None
    _load_state_device(core, dev)
    # Store the parameter type for easy access in tests
    core._test_device_type = request.param  # type: ignore[assignment]
    return core


def test_shutter_device_basic_functionality(unicore: UniMMCore) -> None:
    """Test basic state device operations."""

    assert not unicore.getShutterDevice()
    unicore.setShutterDevice(DEV)
    assert unicore.getShutterDevice() == DEV
    assert unicore.getShutterOpen() is False
    unicore.setShutterOpen(True)
    assert unicore.getShutterOpen() is True
    unicore.setShutterOpen(False)
    assert unicore.getShutterOpen() is False


def test_set_shutter_device_via_set_property():
    """setProperty('Core', 'Shutter', label) should route to setShutterDevice."""
    core = UniMMCore()
    core.loadPyDevice(DEV, MyShutterDevice())
    core.initializeDevice(DEV)

    core.setProperty("Core", "Shutter", DEV)

    assert core.getShutterDevice() == DEV


def test_set_shutter_open_emits_py_shutter_label() -> None:
    """setShutterOpen(state) emits propertyChanged for the Python shutter's label."""
    core = UniMMCore()
    core.loadPyDevice(DEV, MyShutterDevice())
    core.initializeDevice(DEV)
    core.setShutterDevice(DEV)

    seen: list[tuple[str, str, str]] = []
    core.events.propertyChanged.connect(lambda d, p, v: seen.append((d, p, v)))

    core.setShutterOpen(True)
    assert core.getShutterOpen() is True
    assert seen[-1] == (DEV, "State", "1")


# ----------------------------- auto shutter -----------------------------


class MyCamera(SimpleCameraDevice):
    """A camera recording whether the shutter is open at each exposure."""

    def __init__(self, shutter_open: Callable[[], bool]) -> None:
        super().__init__()
        self.shutter_open = shutter_open
        self.lit: list[bool] = []
        self.error: Exception | None = None

    def get_exposure(self) -> float:
        return 1.0

    def set_exposure(self, exposure: float) -> None: ...

    def sensor_shape(self) -> tuple[int, int]:
        return (4, 4)

    def dtype(self) -> type[np.uint8]:
        return np.uint8

    def snap(self, buffer: np.ndarray) -> dict:
        self.lit.append(self.shutter_open())
        if self.error is not None:
            raise self.error
        time.sleep(0.005)
        buffer[:] = 0
        return {}


class SlowShutter(MyShutterDevice):
    """A shutter that takes a moment to move, recording its moves."""

    def __init__(self) -> None:
        super().__init__()
        self.moves: list[bool] = []
        self.busy_until = 0.0
        self.error: Exception | None = None

    def set_open(self, open: bool) -> None:
        if self.error is not None and not open:
            raise self.error
        super().set_open(open)
        self.moves.append(open)
        self.busy_until = time.perf_counter() + 0.03

    def busy(self) -> bool:
        return time.perf_counter() < self.busy_until


def _auto_core(camera: str, shutter: str) -> UniMMCore:
    core = UniMMCore()
    if shutter == "python":
        core.loadPyDevice(DEV, SlowShutter())
    else:
        core.loadDevice(DEV, "DemoCamera", "DShutter")
    if camera == "python":
        core.loadPyDevice(CAM, MyCamera(lambda: core.getShutterOpen(DEV)))
    else:
        core.loadDevice(CAM, "DemoCamera", "DCam")
    core.initializeAllDevices()
    core.setCameraDevice(CAM)
    core.setShutterDevice(DEV)
    core.setAutoShutter(True)
    core.setExposure(5)
    return core


def _wait_until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.perf_counter() + timeout
    while not condition():
        assert time.perf_counter() < deadline, "timed out"
        time.sleep(0.005)


@pytest.fixture(
    params=[("python", "python"), ("python", "cpp"), ("cpp", "python")],
    ids="-".join,
)
def auto_core(request: pytest.FixtureRequest) -> UniMMCore:
    """A core with a (camera, shutter) pair that MMCore can't auto shutter itself."""
    return _auto_core(*request.param)


def _shutter_moves(core: UniMMCore) -> list[bool]:
    """Record the moves of the shutter, as announced by the core."""
    moves: list[bool] = []

    def _on_changed(label: str, is_open: bool) -> None:
        assert label == DEV
        if not moves or moves[-1] != is_open:  # MMCore announces some moves twice
            moves.append(is_open)

    core.events.shutterOpenChanged.connect(_on_changed)
    return moves


def test_auto_shutter_snap(auto_core: UniMMCore) -> None:
    moves = _shutter_moves(auto_core)

    auto_core.snapImage()

    _wait_until(lambda: moves == [True, False])
    assert auto_core.getShutterOpen() is False
    assert not auto_core.deviceBusy(DEV)  # waited for it to close
    assert auto_core.getImage() is not None
    if auto_core.isPyDevice(CAM):
        assert auto_core._pydevices[CAM].lit == [True]


def test_auto_shutter_waits_before_exposing() -> None:
    core = _auto_core("python", "python")
    camera, shutter = core._pydevices[CAM], core._pydevices[DEV]
    busy: list[bool] = []
    snap = camera.snap
    camera.snap = lambda buffer: (busy.append(shutter.busy()), snap(buffer))[1]

    core.snapImage()
    core.startSequenceAcquisition(2, 0, True)
    _wait_until(lambda: not core.isSequenceRunning())

    assert busy == [False] * 3


def test_auto_shutter_finite_sequence(auto_core: UniMMCore) -> None:
    """The shutter closes when the sequence ends by itself, without a stop."""
    moves = _shutter_moves(auto_core)

    auto_core.startSequenceAcquisition(3, 0, True)
    assert auto_core.getShutterOpen() is True

    _wait_until(lambda: moves == [True, False])
    assert not auto_core.isSequenceRunning()
    assert auto_core.getRemainingImageCount() == 3
    assert auto_core.getShutterOpen() is False
    if auto_core.isPyDevice(CAM):
        assert auto_core._pydevices[CAM].lit == [True] * 3


def test_auto_shutter_live(auto_core: UniMMCore) -> None:
    moves = _shutter_moves(auto_core)

    for _ in range(2):  # restarting right away must not close the new sequence's
        auto_core.startContinuousSequenceAcquisition()
        _wait_until(lambda: auto_core.getRemainingImageCount() > 0)
        assert auto_core.getShutterOpen() is True
        auto_core.stopSequenceAcquisition()
        assert auto_core.getShutterOpen() is False

    _wait_until(lambda: moves == [True, False] * 2)


def test_auto_shutter_off(auto_core: UniMMCore) -> None:
    auto_core.setAutoShutter(False)
    moves = _shutter_moves(auto_core)

    auto_core.snapImage()
    auto_core.startSequenceAcquisition(2, 0, True)
    _wait_until(lambda: not auto_core.isSequenceRunning())
    auto_core.stopSequenceAcquisition()

    assert moves == []


def test_auto_shutter_turned_off_during_a_sequence(auto_core: UniMMCore) -> None:
    """The shutter is the user's from then on, as in MMCore."""
    auto_core.startContinuousSequenceAcquisition()
    auto_core.setAutoShutter(False)
    auto_core.stopSequenceAcquisition()
    assert auto_core.getShutterOpen() is True


def test_auto_shutter_without_a_shutter() -> None:
    core = _auto_core("python", "python")
    core.setShutterDevice("")
    core.snapImage()
    core.startSequenceAcquisition(1, 0, True)
    _wait_until(lambda: not core.isSequenceRunning())
    assert core._pydevices[DEV].moves == []


def test_auto_shutter_is_left_to_mmcore_for_cpp_devices() -> None:
    core = _auto_core("cpp", "cpp")
    with patch.object(core, "_do_shutter_open") as do_open:
        core.snapImage()
        core.startSequenceAcquisition(1, 0, True)
        _wait_until(lambda: not core.isSequenceRunning())
        core.stopSequenceAcquisition()
    do_open.assert_not_called()


def test_auto_shutter_closes_if_the_snap_fails() -> None:
    core = _auto_core("python", "python")
    core._pydevices[CAM].error = RuntimeError("no frame")
    with pytest.raises(RuntimeError, match="no frame"):
        core.snapImage()
    assert core._pydevices[DEV].moves == [True, False]


def test_auto_shutter_closes_if_the_sequence_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(threading, "excepthook", lambda _: None)
    core = _auto_core("python", "python")
    core._pydevices[CAM].error = RuntimeError("no frame")
    core.startContinuousSequenceAcquisition()
    _wait_until(lambda: not core.isSequenceRunning())
    assert core._pydevices[DEV].moves == [True, False]


def test_auto_shutter_closes_if_the_sequence_does_not_start(
    auto_core: UniMMCore,
) -> None:
    moves = _shutter_moves(auto_core)
    with pytest.raises(RuntimeError):
        auto_core.startSequenceAcquisition("not a camera", 2, 0, True)
    _wait_until(lambda: moves in ([], [True, False]))
    assert auto_core.getShutterOpen() is False


def test_auto_shutter_survives_a_refused_second_sequence() -> None:
    core = _auto_core("cpp", "python")
    core.startContinuousSequenceAcquisition()
    with pytest.raises(RuntimeError):
        core.startSequenceAcquisition(2, 0, True)
    assert core.getShutterOpen() is True
    core.stopSequenceAcquisition()
    assert core.getShutterOpen() is False


@pytest.mark.parametrize("camera", ["python", "cpp"])
def test_auto_shutter_late_close_spares_the_next_sequence(camera: str) -> None:
    """A finished sequence must not close the shutter of the one after it."""
    core = _auto_core(camera, "python")
    core.startContinuousSequenceAcquisition()
    assert core._seq_shutter is not None
    first = core._seq_shutter[1]
    core.stopSequenceAcquisition()
    core.startContinuousSequenceAcquisition()

    core._close_sequence_shutter(first)

    assert core.getShutterOpen() is True
    core.stopSequenceAcquisition()
    assert core.getShutterOpen() is False


@pytest.mark.parametrize(
    ("camera", "unload"),
    [("python", "device"), ("python", "all"), ("cpp", "device")],
)
def test_auto_shutter_closes_on_unload(camera: str, unload: str) -> None:
    core = _auto_core(camera, "python")
    shutter = core._pydevices[DEV]
    core.startContinuousSequenceAcquisition()

    if unload == "all":
        core.unloadAllDevices()
    else:
        core.unloadDevice(DEV)
        core.stopSequenceAcquisition()

    assert shutter.moves == [True, False]
    assert DEV not in core.getLoadedDevices()


@pytest.mark.parametrize("camera", ["python", "cpp"])
def test_stopping_survives_a_shutter_that_does_not_close(camera: str) -> None:
    core = _auto_core(camera, "python")
    core._pydevices[DEV].error = RuntimeError("stuck")
    core.startContinuousSequenceAcquisition()

    with patch.object(_unicore.logger, "exception") as log:
        core.stopSequenceAcquisition()
    log.assert_called_once()
    assert not core.isSequenceRunning()

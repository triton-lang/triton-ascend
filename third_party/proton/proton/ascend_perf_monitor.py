"""Serialized Hardware sampling. The device ABI is supplied by CANN and the driver."""
import ctypes as C
import json
import os
from pathlib import Path
import struct
import threading
import time
import warnings

_CHANNELS = range(11, 29)  # Six triplets: AIC, AIV0, AIV1.
_MAX_BYTES = 64 << 20
_MAX_RECORDS = (16 << 20) // 32


def _decode(raw, clocks):
    records = []
    incomplete = 0
    for channel, data in raw.items():
        starts = {}
        cycle = 0
        tail = len(data) % 4
        incomplete += bool(tail)
        for delta, info in struct.iter_unpack("<HH", memoryview(data)[:len(data) - tail]):
            pipe = info >> 12
            if pipe not in (0, 1, 2, 3, 4, 5, 10, 15):
                continue
            cycle += delta
            scope = info & 0x3ff
            if pipe == 15 or not info & 0x400 or scope >= 0x188:
                continue  # Status words and the protocol-v2 drain markers are not user scopes.
            key = (pipe, scope)
            if info & 0x800:
                start = starts.pop(key, None)
                if start is None:
                    incomplete += 1
                else:
                    if len(records) >= _MAX_RECORDS:
                        raise RuntimeError("Decoded record limit exceeded")
                    clock = clocks[(channel - _CHANNELS.start) % 3 != 0]
                    records.append((channel, pipe, scope, start, cycle, clock))
            else:
                incomplete += key in starts
                starts[key] = cycle
        incomplete += len(starts)
    return records, incomplete


class _CommandParams(C.Structure):
    _fields_ = [("path_len", C.c_uint32), ("limit", C.c_uint32), ("data_len", C.c_uint32), ("path", C.c_char * 1024),
                ("data", C.c_char * 4096)]


class _Command(C.Structure):
    _fields_ = [("switch", C.c_uint64), ("switch_hi", C.c_uint64), ("count", C.c_uint32), ("devices", C.c_uint32 * 64),
                ("model", C.c_uint32), ("kind", C.c_uint32), ("cache", C.c_uint32), ("params", _CommandParams)]


class _Start(C.Structure):
    _fields_ = [("kind", C.c_int), ("period", C.c_uint), ("realtime", C.c_uint), ("config", C.c_void_p),
                ("config_size", C.c_uint)]


def _bind(lib, symbol, *args):
    fn = getattr(lib, symbol)
    fn.argtypes, fn.restype = args, C.c_int
    return fn


def _check(rc, operation):
    if rc:
        raise RuntimeError(f"Performance monitor: {operation} failed ({rc})")


class _Driver:

    def __init__(self):
        hal = C.CDLL("libascend_hal.so")
        u, p = C.c_uint32, C.c_void_p
        self.physical = _bind(C.CDLL("libruntime.so"), "rtGetDevicePhyIdByIndex", u, C.POINTER(u))
        self.command = _bind(C.CDLL("libprofapi.so"), "profSetProfCommand", p, u)
        self.info = (_bind(hal, "halGetDeviceInfo", u, C.c_int, C.c_int, C.POINTER(C.c_int64))
                     if hasattr(hal, "halGetDeviceInfo") else None)
        self.start = _bind(hal, "prof_drv_start", u, u, C.POINTER(_Start))
        self.read = _bind(hal, "prof_channel_read", u, u, p, u)
        self.flush = _bind(hal, "halProfDataFlush", u, u, C.POINTER(u))
        self.stop = _bind(hal, "prof_stop", u, u)

    def set_command(self, device, kind):
        cmd = _Command()
        cmd.switch = (1 << 23) | (1 << 32)  # PROF_INSTR | PROF_OP_TIMESTAMP
        cmd.count, cmd.devices[0], cmd.model, cmd.kind = 1, device, 0xffffffff, kind
        _check(self.command(C.byref(cmd), C.sizeof(cmd)), f"command {kind}")

    def clocks(self, device):
        values = []
        for module in (4, 7):  # AICORE / VECTOR_CORE, DRV_INFO_TYPE_FREQUE, in MHz.
            value = C.c_int64()
            rc = self.info(device, module, 4, C.byref(value)) if self.info else None
            if rc != 0 or not 0 < value.value <= 0xffffffff:
                warnings.warn(f"Device {device} module {module}: clock unavailable (rc={rc}, MHz={value.value}); "
                              "reporting cycles without wall time", RuntimeWarning, stacklevel=2)
                value.value = 0
            values.append(value.value)
        return values


class PerfMonitorCollector:
    _lock = threading.Lock()

    def __init__(self):
        self.driver = _Driver()
        self.active = False
        self._stop_lock = threading.Lock()
        warnings.warn("Hardware sampling does not cover all logical blocks; channel IDs are not core IDs.",
                      stacklevel=2)

    def start(self):
        import torch
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent performance monitor captures are not supported")
        self.channels, self.raw, self.errors = [], {}, []
        self.size, self.reader, self.command_started = 0, None, False
        self.done = threading.Event()
        try:
            logical = torch.npu.current_device()
            torch.npu.synchronize(logical)
            physical = C.c_uint32()
            _check(self.driver.physical(logical, C.byref(physical)), "physical device lookup")
            self.logical, self.device = logical, physical.value
            self.clocks = self.driver.clocks(self.device)
            self.driver.set_command(self.device, 1)
            self.command_started = True
            config = (C.c_uint32 * 4)(32, 0, 0, 0)  # period, timeline mode, group type, group number
            params = _Start(0, 0, 1, C.cast(config, C.c_void_p), C.sizeof(config))
            for ch in _CHANNELS:
                _check(self.driver.start(self.device, ch, C.byref(params)), f"start channel {ch}")
                self.channels.append(ch)
            self.reader = threading.Thread(target=self._read)
            self.reader.start()
            self.active = True
        except BaseException:
            try:
                self._close()
                if self.errors:
                    warnings.warn("Performance monitor cleanup after failed start: " + "; ".join(self.errors))
            finally:
                self._lock.release()
            raise

    def _read(self):
        buf = C.create_string_buffer(2 << 20)
        try:
            while True:
                # Nonblocking reads of our own channels only. After flush, drain to empty before closing.
                final = self.done.is_set()
                received = False
                for ch in self.channels:
                    n = self.driver.read(self.device, ch, buf, len(buf))
                    if n < 0 or n > len(buf):
                        raise RuntimeError(f"Failed to read channel {ch}: {n}")
                    if n:
                        if n > _MAX_BYTES - self.size:
                            raise RuntimeError("Raw capture limit exceeded")
                        self.raw.setdefault(ch, bytearray()).extend(memoryview(buf).cast("B")[:n])
                        self.size += n
                        received = True
                if not received:
                    if final:
                        break
                    self.done.wait(0.005)
        except Exception as error:
            self.errors.append(str(error))

    def _close(self):
        try:
            self.done.set()
            if self.reader is not None and self.reader.ident is not None:
                self.reader.join()
            for ch in reversed(self.channels):
                try:
                    _check(self.driver.stop(self.device, ch), f"stop channel {ch}")
                except Exception as error:
                    self.errors.append(str(error))
            if self.command_started:
                try:
                    self.driver.set_command(self.device, 2)
                except Exception as error:
                    self.errors.append(str(error))
        finally:
            self.active = False

    def stop(self):
        with self._stop_lock:
            if not self.active:
                return []
            try:
                return self._finish()
            finally:
                self._lock.release()

    def _finish(self):
        import torch
        flush_errors = {}
        try:
            torch.npu.synchronize(self.logical)
            for ch in self.channels:
                rc = self.driver.flush(self.device, ch, C.byref(C.c_uint32()))
                if rc:
                    flush_errors[ch] = rc
            time.sleep(0.2)
        finally:
            self._close()
        if self.errors:
            raise RuntimeError("; ".join(self.errors))
        if flush_errors:
            warnings.warn(f"Channel flush errors: {flush_errors}; collection may be incomplete")
        records, incomplete = _decode(self.raw, self.clocks)
        root = os.environ.get("PROTON_INSTRUMENTATION_DEBUG_DIR")
        if root:
            directory = Path(root) / str(time.time_ns())
            directory.mkdir(parents=True)
            for ch, data in self.raw.items():
                (directory / f"channel-{ch}.bin").write_bytes(data)
            coverage = {
                "kind": "sampled_hardware_channels", "requested_channels": list(_CHANNELS), "observed_channels":
                sorted({r[0]
                        for r in records}), "all_logical_blocks": False
            }
            (directory / "records.json").write_text(
                json.dumps({
                    "records": records, "stats":
                    {"bytes": self.size, "incomplete": incomplete, "flush_errors": flush_errors}, "coverage": coverage
                }))
        if incomplete or not records:
            raise RuntimeError(
                f"Incomplete/empty performance monitor capture: {self.size} bytes, {incomplete} unmatched words/scopes")
        if len({r[5] for r in records}) != 1:
            raise RuntimeError("Mixed AIC/AIV clock domains")
        return records

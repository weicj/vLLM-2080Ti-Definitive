# SPDX-License-Identifier: Apache-2.0
"""CPU/mock checks for Muse W4A8 TP2 peer mapping under DP>1.

Usage (inside the vLLM runtime image, no GPU required):

    python3 tests/standalone_tests/test_muse_dp_peer.py

The test loads the repository ``w4a8.py`` and ``fractional_q4.py`` directly,
so it exercises the working tree rather than the copy baked into the image.
"""

from __future__ import annotations

import ctypes
import contextlib
import importlib.util
import struct
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
W4A8_PATH = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.py"
FQ_PATH = ROOT / "docker/sm75/runtime/muse/fractional_q4.py"


class _FakeFunc:
    pass


class _FakeLib:
    def __getattr__(self, name: str):
        fn = _FakeFunc()
        fn.argtypes = None
        fn.restype = None
        setattr(self, name, fn)
        return fn


def _load_w4a8():
    spec = importlib.util.spec_from_file_location(
        "muse_w4a8_peer_test", W4A8_PATH
    )
    module = importlib.util.module_from_spec(spec)
    with patch.object(ctypes, "CDLL", return_value=_FakeLib()):
        spec.loader.exec_module(module)
    return module


def _load_fractional_q4(w4a8):
    pkg = types.ModuleType("vllm_sm75_muse")
    pkg.__path__ = []
    pkg.w4a8 = w4a8
    sys.modules["vllm_sm75_muse"] = pkg
    sys.modules["vllm_sm75_muse.w4a8"] = w4a8
    spec = importlib.util.spec_from_file_location(
        "muse_fractional_q4_peer_test", FQ_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTPGroup:
    def __init__(
        self,
        ranks: list[int],
        global_rank: int,
        rank_in_group: int | None = None,
        *,
        world_size: int | None = None,
        has_cpu_group: bool = True,
        unique_name: str = "tp",
    ) -> None:
        self.ranks = list(ranks)
        self.rank = int(global_rank)
        self.rank_in_group = (
            self.ranks.index(global_rank)
            if rank_in_group is None
            else int(rank_in_group)
        )
        self.world_size = (
            len(self.ranks) if world_size is None else int(world_size)
        )
        self.device_group = object()
        self.cpu_group = object() if has_cpu_group else None
        self.unique_name = unique_name


def _fake_all_gather_for(rank_in_group: int, peer_payload: bytes, captured: list):
    def fake_all_gather(gathered, tensor, group=None, **kwargs):
        captured.append(
            {
                "group": group,
                "tensor": tensor.clone(),
                "count": len(gathered),
                "kwargs": kwargs,
            }
        )
        assert len(gathered) == 2
        peer = torch.tensor(list(peer_payload), dtype=tensor.dtype)
        assert peer.numel() == tensor.numel()
        gathered[rank_in_group].copy_(tensor)
        gathered[1 - rank_in_group].copy_(peer)

    return fake_all_gather


def _fake_protocol_all_gather(
    rank_in_group: int, peer_meta_payload: bytes, captured: list
):
    """Single-process peer observer for the paired TP2 protocol.

    One-byte status collectives receive a healthy peer status (0).  Device /
    handle metadata collectives receive ``peer_meta_payload``.
    """

    def fake_all_gather(gathered, tensor, group=None, **kwargs):
        captured.append(
            {
                "group": group,
                "tensor": tensor.clone(),
                "count": len(gathered),
                "kwargs": kwargs,
            }
        )
        assert len(gathered) == 2
        if tensor.numel() == 1:
            peer = torch.zeros_like(tensor)
        else:
            peer = torch.tensor(list(peer_meta_payload), dtype=tensor.dtype)
            assert peer.numel() == tensor.numel()
        gathered[rank_in_group].copy_(tensor)
        gathered[1 - rank_in_group].copy_(peer)

    return fake_all_gather


def _no_global_dist():
    return (
        patch.object(
            torch.distributed,
            "get_rank",
            side_effect=AssertionError("global rank must not be used"),
        ),
        patch.object(
            torch.distributed,
            "get_world_size",
            side_effect=AssertionError("global world size must not be used"),
        ),
    )


def check_dp8_peer_devices(w4a8) -> None:
    rank12 = FakeTPGroup([12, 13], 12)
    captured = []
    global_rank_patch, global_ws_patch = _no_global_dist()
    with (
        patch.object(torch.cuda, "device_count", return_value=16),
        global_rank_patch,
        global_ws_patch,
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                0, struct.pack("<q", 13), captured
            ),
        ),
    ):
        peer = w4a8.exchange_tp_peer_device(12, device=12, tp_group=rank12)
    assert peer == 13, peer
    assert captured[0]["group"] is rank12.cpu_group
    assert captured[0]["count"] == 2
    assert len(captured) == 3
    assert all(item["group"] is rank12.cpu_group for item in captured)
    assert bytes(captured[1]["tensor"].tolist()) == struct.pack("<q", 12)

    rank13 = FakeTPGroup([12, 13], 13)
    captured = []
    global_rank_patch, global_ws_patch = _no_global_dist()
    with (
        patch.object(torch.cuda, "device_count", return_value=16),
        global_rank_patch,
        global_ws_patch,
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                1, struct.pack("<q", 12), captured
            ),
        ),
    ):
        peer = w4a8.exchange_tp_peer_device(13, device=13, tp_group=rank13)
    assert peer == 12, peer
    assert captured[0]["group"] is rank13.cpu_group
    assert len(captured) == 3
    assert all(item["group"] is rank13.cpu_group for item in captured)

    # Single-DP TP2 keeps its original 0/1 device pairing.
    rank0 = FakeTPGroup([0, 1], 0)
    captured = []
    with (
        patch.object(torch.cuda, "device_count", return_value=2),
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                0, struct.pack("<q", 1), captured
            ),
        ),
    ):
        assert (
            w4a8.exchange_tp_peer_device(0, device=0, tp_group=rank0) == 1
        )
    print("PASS DP8 TP2 peer device exchange (global ranks 12/13)")


def check_exchange_handles_uses_tp_group(w4a8) -> None:
    rank12 = FakeTPGroup([12, 13], 12)
    local_handle = bytes(range(64))
    peer_handle = bytes((i * 7 + 3) % 256 for i in range(64))
    captured = []
    global_rank_patch, global_ws_patch = _no_global_dist()
    with (
        patch.object(torch.cuda, "device_count", return_value=16),
        global_rank_patch,
        global_ws_patch,
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                0, peer_handle + struct.pack("<q", 13), captured
            ),
        ),
    ):
        got = w4a8._exchange_handles(
            local_handle,
            12,
            local_dev=12,
            tp_group=rank12,
            expected_peer_dev=13,
        )
    assert got == peer_handle
    assert captured[0]["group"] is rank12.cpu_group
    assert len(captured) == 3
    assert all(item["group"] is rank12.cpu_group for item in captured)
    local_payload = bytes(captured[1]["tensor"].tolist())
    assert len(local_payload) == 72
    assert local_payload[:64] == local_handle
    assert struct.unpack("<q", local_payload[64:])[0] == 12

    # Reversed group order: peer choice must follow rank_in_group, not a
    # global rank or (1 - local_device) assumption.
    reversed_group = FakeTPGroup(
        [13, 12], 12, rank_in_group=1, unique_name="tp-reversed"
    )
    peer_handle2 = bytes((i * 11 + 5) % 256 for i in range(64))
    captured = []
    with (
        patch.object(torch.cuda, "device_count", return_value=16),
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                1, peer_handle2 + struct.pack("<q", 13), captured
            ),
        ),
    ):
        got = w4a8._exchange_handles(
            local_handle,
            12,
            local_dev=12,
            tp_group=reversed_group,
            expected_peer_dev=13,
        )
    assert got == peer_handle2
    assert captured[0]["group"] is reversed_group.cpu_group
    assert len(captured) == 3
    assert all(
        item["group"] is reversed_group.cpu_group for item in captured
    )
    print("PASS _exchange_handles uses TP subgroup and TP peer rank")


def check_barrier_uses_tp_subgroup(w4a8) -> None:
    tp = FakeTPGroup([12, 13], 12)
    calls = []
    with patch.object(
        torch.distributed,
        "barrier",
        side_effect=lambda *args, **kwargs: calls.append((args, kwargs)),
    ):
        w4a8._tp_barrier(tp)
    assert len(calls) == 1
    args, kwargs = calls[0]
    group = kwargs.get("group", args[0] if args else None)
    assert group is tp.cpu_group
    with patch.object(torch.distributed, "barrier") as barrier:
        try:
            w4a8._tp_barrier(FakeTPGroup([0, 1], 0, world_size=4))
        except RuntimeError:
            pass
        else:
            raise AssertionError("non-TP2 barrier must be rejected")
        barrier.assert_not_called()
    print("PASS peer barrier uses TP subgroup, not global group")


def check_invalid_devices_and_uninitialized(w4a8) -> None:
    import vllm.distributed.parallel_state as parallel_state

    tp = FakeTPGroup([12, 13], 12)
    with patch.object(torch.cuda, "device_count", return_value=16):
        for bad in (-1, 16, 100, 1.5, True, "12"):
            try:
                w4a8._validate_device_ordinal(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted invalid device ordinal {bad!r}")
        assert w4a8._validate_device_ordinal(15) == 15
        assert w4a8._validate_device_ordinal(torch.device("cuda", 15)) == 15
        try:
            w4a8._validate_device_ordinal(torch.device("cpu"))
        except ValueError:
            pass
        else:
            raise AssertionError("accepted non-CUDA device")

        for bad_peer in (-1, 16, 99):
            captured = []
            with patch.object(
                torch.distributed,
                "all_gather",
                side_effect=_fake_protocol_all_gather(
                    0, struct.pack("<q", bad_peer), captured
                ),
            ):
                try:
                    w4a8.exchange_tp_peer_device(
                        12, device=12, tp_group=tp
                    )
                except ValueError:
                    pass
                else:
                    raise AssertionError(
                        f"accepted invalid peer device {bad_peer}"
                    )
        captured = []
        with patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                0, bytes(64) + struct.pack("<q", 13), captured
            ),
        ):
            try:
                w4a8._exchange_handles(
                    bytes(64),
                    12,
                    local_dev=12,
                    tp_group=tp,
                    expected_peer_dev=14,
                )
            except RuntimeError:
                pass
            else:
                raise AssertionError("expected peer device mismatch was accepted")

    with (
        patch.object(torch.cuda, "device_count", return_value=16),
        patch.object(
            parallel_state,
            "get_tp_group",
            side_effect=AssertionError("tensor model parallel group is not initialized"),
        ),
    ):
        assert w4a8._get_tp_group() is None
        try:
            w4a8.exchange_tp_peer_device(12)
        except RuntimeError:
            pass
        else:
            raise AssertionError("uninitialized exchange was accepted")
        try:
            w4a8._exchange_handles(bytes(64), 12, local_dev=12)
        except RuntimeError:
            pass
        else:
            raise AssertionError("uninitialized handle exchange was accepted")
    print("PASS invalid device ordinals and uninitialized TP group fall back")


def check_get_peer_comm_cache_and_rejections(w4a8) -> None:
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    tp = FakeTPGroup([12, 13], 12, unique_name="tp")
    created = []
    validation_gathers = []

    class FakeComm:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            created.append(self)

    def echo_all_gather(gathered, tensor, group=None, **kwargs):
        validation_gathers.append(
            (group, tensor.clone(), kwargs)
        )
        assert len(gathered) == 2
        gathered[0].copy_(tensor)
        gathered[1].copy_(tensor)

    with (
        patch.object(w4a8, "PeerAllReduce", FakeComm),
        patch.object(torch.cuda, "device_count", return_value=16),
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=echo_all_gather,
        ),
    ):
        first = w4a8.get_peer_comm(12, 12, 13, tp_group=tp)
        again = w4a8.get_peer_comm(12, 12, 13, tp_group=tp)
        other_peer = w4a8.get_peer_comm(12, 12, 14, tp_group=tp)
        other_group = w4a8.get_peer_comm(
            12,
            12,
            13,
            tp_group=FakeTPGroup(
                [14, 15], 14, rank_in_group=0, unique_name="tp-other"
            ),
        )
        negative = w4a8.get_peer_comm(12, 12, -1, tp_group=tp)
        same_device = w4a8.get_peer_comm(12, 12, 12, tp_group=tp)
        out_of_range = w4a8.get_peer_comm(12, 12, 16, tp_group=tp)
        non_tp2 = w4a8.get_peer_comm(
            0, 0, 1, tp_group=FakeTPGroup([0, 1], 0, world_size=4)
        )
    assert first is again
    assert first is not other_peer
    assert first is not other_group
    assert negative is None
    assert same_device is None
    assert out_of_range is None
    assert non_tp2 is None
    assert len(created) == 3
    assert first.args == (12, 12, 13)
    assert first.kwargs["tp_group"] is tp
    assert other_peer.args == (12, 12, 14)
    assert other_group.args == (12, 12, 13)
    assert all(group is tp.cpu_group for group, _, _ in validation_gathers[:1])
    assert w4a8.peer_comm_disabled()
    print("PASS get_peer_comm cache key includes peer device/TP mapping")


class _EventLog:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: list[tuple[str, int]] = []

    def add(self, name: str, rank: int) -> None:
        with self.lock:
            self.events.append((name, rank))


class _FakePeerLib:
    """Per-rank ctypes library substitute for coordinated init tests."""

    def __init__(
        self,
        rank: int,
        *,
        alloc_rc: int = 0,
        enable_rc: int = 0,
        open_rc: int = 0,
        zero_rc: int = 0,
        supports_close: bool = True,
        supports_free: bool = True,
        close_rc: int = 0,
        event_log: _EventLog | None = None,
    ) -> None:
        self.rank = rank
        self.alloc_rc = alloc_rc
        self.enable_rc = enable_rc
        self.open_rc = open_rc
        self.zero_rc = zero_rc
        self.close_rc = close_rc
        self.event_log = event_log
        self.calls: list[str] = []
        self._ops = {
            "muse_w4a8_alloc_exchange": self._alloc_exchange,
            "muse_w4a8_enable_peer": self._enable_peer,
            "muse_w4a8_open_exchange": self._open_exchange,
            "muse_w4a8_zero": self._zero,
        }
        if supports_close:
            self._ops["muse_w4a8_close_exchange"] = self._close_exchange
        if supports_free:
            self._ops["muse_w4a8_free_exchange"] = self._free_exchange

    def __getattr__(self, name: str):
        ops = self.__dict__.get("_ops", {})
        if name in ops:
            return ops[name]
        raise AttributeError(name)

    def _record(self, name: str) -> None:
        self.calls.append(name)
        if self.event_log is not None:
            self.event_log.add(name, self.rank)

    def _alloc_exchange(self, size, out, handle):
        self._record("alloc")
        if self.alloc_rc:
            return self.alloc_rc
        out._obj.value = 0x100000 + self.rank * 0x1000
        for i in range(64):
            handle[i] = (self.rank * 17 + i) % 256
        return 0

    def _enable_peer(self, peer_dev):
        self._record("enable")
        return self.enable_rc

    def _open_exchange(self, peer_handle, out):
        self._record("open")
        if self.open_rc:
            return self.open_rc
        out._obj.value = 0x200000 + self.rank * 0x1000
        return 0

    def _zero(self, ptr, size):
        self._record("zero")
        return self.zero_rc

    def _close_exchange(self, ptr):
        self._record("close")
        return self.close_rc

    def _free_exchange(self, ptr):
        self._record("free")
        return 0


class _RankRouterLib:
    def __init__(self, sim, libs) -> None:
        self.sim = sim
        self.libs = libs

    def __getattr__(self, name: str):
        lib = self.libs[int(self.sim.local.rank)]
        if not hasattr(lib, name):
            raise AttributeError(name)

        def call(*args, **kwargs):
            target = self.libs[int(self.sim.local.rank)]
            return getattr(target, name)(*args, **kwargs)

        return call


class _TwoRankCollectiveSim:
    """Thread-based two-rank TP group with a timeout-based deadlock check."""

    def __init__(self, timeout: float = 2.0) -> None:
        self.timeout = timeout
        self.cond = threading.Condition()
        self.local = threading.local()
        self.arrivals: dict[int, dict[int, torch.Tensor]] = {}
        self.next_call = {0: 0, 1: 0}
        self.completed = {0: 0, 1: 0}
        self.groups_seen: list[object] = []
        self.barrier_calls: list[object] = []
        self.deadlock = False

    def set_rank(self, rank: int) -> None:
        self.local.rank = int(rank)

    def all_gather(self, gathered, tensor, group=None, **kwargs):
        rank = int(self.local.rank)
        with self.cond:
            seq = self.next_call[rank]
            self.next_call[rank] = seq + 1
            slot = self.arrivals.setdefault(seq, {})
            slot[rank] = tensor.clone()
            self.groups_seen.append(group)
            self.cond.notify_all()
            deadline = time.monotonic() + self.timeout
            while len(slot) < 2:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.deadlock = True
                    raise TimeoutError(
                        f"rank {rank} blocked in TP collective #{seq}"
                    )
                self.cond.wait(remaining)
            payloads = [slot[0], slot[1]]
            if payloads[0].shape != payloads[1].shape:
                raise RuntimeError("mismatched collective payload shapes")
            for i in range(2):
                gathered[i].copy_(payloads[i])
            self.completed[rank] += 1
            self.cond.notify_all()

    def barrier(self, group=None, **kwargs):
        self.barrier_calls.append(group)
        t = torch.tensor([0], dtype=torch.uint8)
        gathered = [torch.empty_like(t), torch.empty_like(t)]
        self.all_gather(gathered, t, group=group)


def _run_two_rank(rank_fn, sim: _TwoRankCollectiveSim):
    results = [None, None]
    errors = [None, None]

    def target(rank: int) -> None:
        sim.set_rank(rank)
        try:
            results[rank] = rank_fn(rank)
        except BaseException as exc:  # noqa: BLE001 - reported by assertion
            errors[rank] = exc

    threads = [
        threading.Thread(target=target, args=(rank,), daemon=True)
        for rank in (0, 1)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert all(not thread.is_alive() for thread in threads), (
        "a rank thread remained blocked after fallback"
    )
    return results, errors


def _sim_tp_groups(sim: _TwoRankCollectiveSim):
    cpu_group = object()
    groups = []
    for rank in (0, 1):
        group = FakeTPGroup(
            [12, 13], 12 + rank, rank_in_group=rank, unique_name="tp-sim"
        )
        group.cpu_group = cpu_group
        groups.append(group)
    return cpu_group, groups


def _coordinated_init_patches(
    w4a8,
    sim,
    router,
    *,
    device_counts: dict[int, int] | None = None,
    current_devices: dict[int, int] | None = None,
):
    return (
        patch.object(w4a8, "_lib", router),
        patch.object(
            torch.distributed, "all_gather", side_effect=sim.all_gather
        ),
        patch.object(
            torch.distributed,
            "barrier",
            side_effect=lambda *args, **kwargs: sim.barrier(
                group=kwargs.get("group", args[0] if args else None)
            ),
        ),
        patch.object(
            torch.cuda,
            "device_count",
            return_value=16
            if device_counts is None
            else None,
            side_effect=(
                None
                if device_counts is None
                else lambda: device_counts[int(sim.local.rank)]
            ),
        ),
        patch.object(
            torch.cuda,
            "current_device",
            return_value=12
            if current_devices is None
            else None,
            side_effect=(
                None
                if current_devices is None
                else lambda: current_devices[int(sim.local.rank)]
            ),
        ),
        patch.object(
            torch.cuda,
            "device",
            side_effect=lambda device: contextlib.nullcontext(),
        ),
        patch.object(torch.cuda, "synchronize", return_value=None),
        patch.object(
            torch.cuda,
            "Stream",
            return_value=types.SimpleNamespace(cuda_stream=0),
        ),
    )


def check_unilateral_alloc_failure_falls_back(w4a8) -> None:
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    libs = [_FakePeerLib(0, alloc_rc=2), _FakePeerLib(1)]
    router = _RankRouterLib(sim, libs)

    def rank_fn(rank: int):
        return w4a8.get_peer_comm(
            12 + rank, 12 + rank, 13 - rank, tp_group=groups[rank]
        )

    with contextlib.ExitStack() as stack:
        for patcher in _coordinated_init_patches(w4a8, sim, router):
            stack.enter_context(patcher)
        results, errors = _run_two_rank(rank_fn, sim)

    assert not sim.deadlock, "allocation failure caused a one-sided collective"
    assert errors == [None, None], errors
    assert results == [None, None], results
    assert not sim.barrier_calls
    assert sim.completed == {0: 4, 1: 4}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)
    assert libs[0].calls == ["alloc"], libs[0].calls
    assert libs[1].calls == ["alloc", "free"], libs[1].calls
    print(
        "PASS unilateral allocation failure: both ranks clean up and fall back"
    )


def check_unilateral_enable_failure_falls_back(w4a8) -> None:
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    event_log = _EventLog()
    libs = [
        _FakePeerLib(0, enable_rc=2, event_log=event_log),
        _FakePeerLib(1, event_log=event_log),
    ]
    router = _RankRouterLib(sim, libs)

    def rank_fn(rank: int):
        return w4a8.get_peer_comm(
            12 + rank, 12 + rank, 13 - rank, tp_group=groups[rank]
        )

    with contextlib.ExitStack() as stack:
        for patcher in _coordinated_init_patches(w4a8, sim, router):
            stack.enter_context(patcher)
        results, errors = _run_two_rank(rank_fn, sim)

    assert not sim.deadlock, "enable failure caused a one-sided collective"
    assert errors == [None, None], errors
    assert results == [None, None], results
    assert not sim.barrier_calls
    assert sim.completed == {0: 9, 1: 9}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)
    assert libs[0].calls == ["alloc", "enable", "free"], libs[0].calls
    assert libs[1].calls == [
        "alloc",
        "enable",
        "open",
        "zero",
        "close",
        "free",
    ], libs[1].calls
    events = event_log.events
    rank1_close = next(
        i
        for i, (name, rank) in enumerate(events)
        if name == "close" and rank == 1
    )
    for free_rank in (0, 1):
        free_idx = next(
            i
            for i, (name, rank) in enumerate(events)
            if name == "free" and rank == free_rank
        )
        assert rank1_close < free_idx, (
            f"rank {free_rank} freed export before peer close: {events}"
        )
    print(
        "PASS unilateral peer-enable failure: close precedes peer export free"
    )


def check_coordinated_init_success_two_ranks(w4a8) -> None:
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    libs = [_FakePeerLib(0), _FakePeerLib(1)]
    router = _RankRouterLib(sim, libs)

    def rank_fn(rank: int):
        return w4a8.get_peer_comm(
            12 + rank, 12 + rank, 13 - rank, tp_group=groups[rank]
        )

    with contextlib.ExitStack() as stack:
        for patcher in _coordinated_init_patches(w4a8, sim, router):
            stack.enter_context(patcher)
        results, errors = _run_two_rank(rank_fn, sim)

    assert not sim.deadlock, "normal coordinated init deadlocked"
    assert errors == [None, None], errors
    assert all(isinstance(comm, w4a8.PeerAllReduce) for comm in results)
    assert results[0].local_dev == 12 and results[0].peer_dev == 13
    assert results[1].local_dev == 13 and results[1].peer_dev == 12
    assert sim.completed == {0: 10, 1: 10}, sim.completed
    # Both ranks call the TP barrier once; barrier_calls records per-rank calls.
    assert len(sim.barrier_calls) == 2
    assert all(group is cpu_group for group in sim.groups_seen)
    assert libs[0].calls == ["alloc", "enable", "open", "zero"]
    assert libs[1].calls == ["alloc", "enable", "open", "zero"]
    print("PASS normal coordinated TP2 init succeeds with paired collectives")


def check_peer_all_reduce_validation(w4a8) -> None:
    tp = FakeTPGroup([12, 13], 12)
    with patch.object(torch.cuda, "device_count", return_value=16):
        for args in (
            (12, 12, -1),
            (12, 12, 16),
            (-1, 12, 13),
            (12, 12, 12),
        ):
            try:
                w4a8.PeerAllReduce(*args, tp_group=tp)
            except ValueError:
                pass
            else:
                raise AssertionError(
                    f"PeerAllReduce accepted invalid device args {args}"
                )
        try:
            w4a8.PeerAllReduce(
                0, 0, 1, tp_group=FakeTPGroup([0, 1], 0, world_size=4)
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("PeerAllReduce accepted non-TP2 group")
    print("PASS PeerAllReduce rejects invalid ordinals and non-TP2 groups")


class FakePeerComm:
    def __init__(self) -> None:
        self.calls = []

    def fits(self, rows: int, n: int) -> bool:
        return True

    def run(self, *args) -> None:
        self.calls.append(("run", args))

    def run_fused(self, *args):
        self.calls.append(("run_fused", args))
        return {}


def _make_method(fq):
    method = fq.MuseW4A8LinearMethod.__new__(fq.MuseW4A8LinearMethod)
    method._peer_comm = None
    method._peer_tried = False
    return method


def check_try_peer_pipeline_dp8(w4a8, fq) -> None:
    import vllm.distributed.parallel_state as parallel_state

    tp = FakeTPGroup([12, 13], 12)
    method = _make_method(fq)
    layer = types.SimpleNamespace(
        _w4a8_npad=256, _muse_fuse_reduce=False, _w4a8_pending=None
    )
    out = types.SimpleNamespace(device=torch.device("cuda", 12))
    comm = FakePeerComm()
    exchange_calls = []
    get_calls = []

    def fake_exchange(
        local_dev, device=None, tp_group=None, *, local_error=None
    ):
        assert local_error is None
        exchange_calls.append((local_dev, device, tp_group))
        return 13

    def fake_get_peer_comm(device, local_dev, peer_dev, **kwargs):
        get_calls.append((device, local_dev, peer_dev, kwargs))
        return comm

    global_rank_patch, global_ws_patch = _no_global_dist()
    with (
        patch.object(parallel_state, "get_tp_group", return_value=tp),
        patch.object(
            w4a8, "exchange_tp_peer_device", side_effect=fake_exchange
        ),
        patch.object(w4a8, "get_peer_comm", side_effect=fake_get_peer_comm),
        patch.object(torch.cuda, "device_count", return_value=16),
        patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        patch.object(torch.cuda, "current_device", return_value=12),
        global_rank_patch,
        global_ws_patch,
    ):
        pipelined = method._try_peer_pipeline(
            layer, None, None, None, out, 512, 1024, 256, 0
        )
    assert pipelined is True
    assert exchange_calls == [(12, 12, tp)]
    assert get_calls == [(12, 12, 13, {"tp_group": tp})]
    assert method._peer_comm is comm
    assert len(comm.calls) == 1 and comm.calls[0][0] == "run"
    print("PASS fractional_q4._try_peer_pipeline DP8 global rank 12")


def check_try_peer_pipeline_real_exchange(w4a8, fq) -> None:
    import vllm.distributed.parallel_state as parallel_state

    tp = FakeTPGroup([12, 13], 12)
    method = _make_method(fq)
    layer = types.SimpleNamespace(_w4a8_npad=256, _muse_fuse_reduce=False)
    out = types.SimpleNamespace(device=torch.device("cuda", 12))
    comm = FakePeerComm()
    get_calls = []
    gathered_calls = []

    def fake_get_peer_comm(device, local_dev, peer_dev, **kwargs):
        get_calls.append((device, local_dev, peer_dev, kwargs))
        return comm

    global_rank_patch, global_ws_patch = _no_global_dist()
    with (
        patch.object(parallel_state, "get_tp_group", return_value=tp),
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                0, struct.pack("<q", 13), gathered_calls
            ),
        ),
        patch.object(torch.cuda, "device_count", return_value=16),
        patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        patch.object(torch.cuda, "current_device", return_value=12),
        patch.object(w4a8, "get_peer_comm", side_effect=fake_get_peer_comm),
        global_rank_patch,
        global_ws_patch,
    ):
        pipelined = method._try_peer_pipeline(
            layer, None, None, None, out, 512, 1024, 256, 0
        )
    assert pipelined is True
    assert get_calls[0][:3] == (12, 12, 13)
    assert get_calls[0][3]["tp_group"] is tp
    assert gathered_calls[0]["group"] is tp.cpu_group
    assert gathered_calls[1]["group"] is tp.cpu_group
    print("PASS fractional_q4 pipeline exchanges devices on TP subgroup")


def check_try_peer_pipeline_fallbacks(w4a8, fq) -> None:
    import vllm.distributed.parallel_state as parallel_state

    def run_case(group):
        method = _make_method(fq)
        layer = types.SimpleNamespace(
            _w4a8_npad=256, _muse_fuse_reduce=False, _w4a8_pending=None
        )
        out = types.SimpleNamespace(device=torch.device("cuda", 12))
        get_calls = []

        def fail_get(*args, **kwargs):
            get_calls.append(args)
            raise AssertionError("get_peer_comm must not be called")

        with (
            patch.object(parallel_state, "get_tp_group", return_value=group),
            patch.object(torch.cuda, "device_count", return_value=16),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            patch.object(torch.cuda, "current_device", return_value=12),
            patch.object(
                w4a8,
                "exchange_tp_peer_device",
                side_effect=AssertionError("exchange must not be called"),
            ),
            patch.object(w4a8, "get_peer_comm", side_effect=fail_get),
        ):
            result = method._try_peer_pipeline(
                layer, None, None, None, out, 512, 1024, 256, 0
            )
        assert result is False
        assert method._peer_comm is None
        assert not get_calls

    run_case(None)
    run_case(FakeTPGroup([0], 0))
    run_case(FakeTPGroup([0, 1, 2, 3], 0))

    # Uninitialized TP group: get_tp_group raises and the method falls back.
    method = _make_method(fq)
    layer = types.SimpleNamespace(
        _w4a8_npad=256, _muse_fuse_reduce=False, _w4a8_pending=None
    )
    out = types.SimpleNamespace(device=torch.device("cuda", 12))
    with (
        patch.object(
            parallel_state,
            "get_tp_group",
            side_effect=AssertionError("tensor model parallel group is not initialized"),
        ),
        patch.object(torch.cuda, "device_count", return_value=16),
        patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        patch.object(torch.cuda, "current_device", return_value=12),
    ):
        assert (
            method._try_peer_pipeline(
                layer, None, None, None, out, 512, 1024, 256, 0
            )
            is False
        )
    assert method._peer_comm is None

    # Invalid peer device reported over the TP group also falls back safely.
    method = _make_method(fq)
    tp = FakeTPGroup([12, 13], 12)
    gathered_calls = []
    global_rank_patch, global_ws_patch = _no_global_dist()
    with (
        patch.object(parallel_state, "get_tp_group", return_value=tp),
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_protocol_all_gather(
                0, struct.pack("<q", -1), gathered_calls
            ),
        ),
        patch.object(torch.cuda, "device_count", return_value=16),
        patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        patch.object(torch.cuda, "current_device", return_value=12),
        patch.object(
            w4a8,
            "get_peer_comm",
            side_effect=AssertionError("invalid peer must not open peer comm"),
        ),
        global_rank_patch,
        global_ws_patch,
    ):
        assert (
            method._try_peer_pipeline(
                layer, None, None, None, out, 512, 1024, 256, 0
            )
            is False
        )
    assert method._peer_comm is None
    assert method._peer_tried is True
    print("PASS fractional_q4 pipeline safely falls back on non-TP2/invalid input")


def _run_pipeline_two_ranks(
    w4a8,
    fq,
    sim,
    groups,
    *,
    device_counts: dict[int, int],
    current_devices: dict[int, int],
):
    import vllm.distributed.parallel_state as parallel_state

    get_calls = []

    def fail_get(*args, **kwargs):
        get_calls.append((args, kwargs))
        raise AssertionError("get_peer_comm must not be called on fallback")

    def rank_fn(rank: int):
        method = _make_method(fq)
        layer = types.SimpleNamespace(
            _w4a8_npad=256, _muse_fuse_reduce=False, _w4a8_pending=None
        )
        out = types.SimpleNamespace(device=torch.device("cuda", 12 + rank))
        result = method._try_peer_pipeline(
            layer, None, None, None, out, 512, 1024, 256, 0
        )
        return result, method

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                torch.distributed,
                "all_gather",
                side_effect=sim.all_gather,
            )
        )
        stack.enter_context(
            patch.object(
                torch.distributed,
                "barrier",
                side_effect=lambda *args, **kwargs: sim.barrier(
                    group=kwargs.get("group", args[0] if args else None)
                ),
            )
        )
        stack.enter_context(
            patch.object(
                torch.cuda,
                "device_count",
                side_effect=lambda: device_counts[int(sim.local.rank)],
            )
        )
        stack.enter_context(
            patch.object(
                torch.cuda,
                "current_device",
                side_effect=lambda: current_devices[int(sim.local.rank)],
            )
        )
        stack.enter_context(
            patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                return_value=False,
            )
        )
        stack.enter_context(
            patch.object(
                parallel_state,
                "get_tp_group",
                side_effect=lambda: groups[int(sim.local.rank)],
            )
        )
        stack.enter_context(
            patch.object(w4a8, "get_peer_comm", side_effect=fail_get)
        )
        results, errors = _run_two_rank(rank_fn, sim)
    return results, errors, get_calls


def check_pipeline_unilateral_visibility_fallback(w4a8, fq) -> None:
    # Direct exchange: one rank sees only 1 CUDA device.
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    device_counts = {0: 16, 1: 1}

    def exchange_fn(rank: int):
        try:
            return (
                "ok",
                w4a8.exchange_tp_peer_device(
                    12 + rank,
                    device=12 + rank,
                    tp_group=groups[rank],
                ),
            )
        except Exception as exc:
            return ("error", type(exc).__name__)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                torch.distributed,
                "all_gather",
                side_effect=sim.all_gather,
            )
        )
        stack.enter_context(
            patch.object(
                torch.cuda,
                "device_count",
                side_effect=lambda: device_counts[int(sim.local.rank)],
            )
        )
        results, errors = _run_two_rank(exchange_fn, sim)
    assert not sim.deadlock, "unilateral visibility failure deadlocked"
    assert errors == [None, None], errors
    assert all(result[0] == "error" for result in results), results
    assert sim.completed == {0: 1, 1: 1}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)

    # Actual fractional_q4 pipeline entry point with the same asymmetry.
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    results, errors, get_calls = _run_pipeline_two_ranks(
        w4a8,
        fq,
        sim,
        groups,
        device_counts=device_counts,
        current_devices={0: 12, 1: 13},
    )
    assert not sim.deadlock, "pipeline visibility fallback deadlocked"
    assert errors == [None, None], errors
    assert not get_calls
    assert [result for result, _method in results] == [False, False]
    assert all(method._peer_comm is None for _r, method in results)
    assert all(method._peer_tried for _r, method in results)
    assert sim.completed == {0: 1, 1: 1}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)
    print(
        "PASS unilateral device visibility failure: both ranks fall back "
        "before exchange"
    )


def check_pipeline_asymmetric_validation_fallback(w4a8, fq) -> None:
    # Both ranks are eligible locally, but rank 0 sees only devices 0..12 so
    # the peer's ordinal 13 is rejected there while rank 1 accepts ordinal 12.
    device_counts = {0: 13, 1: 14}

    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)

    def exchange_fn(rank: int):
        try:
            return (
                "ok",
                w4a8.exchange_tp_peer_device(
                    12 + rank,
                    device=12 + rank,
                    tp_group=groups[rank],
                ),
            )
        except Exception as exc:
            return ("error", type(exc).__name__)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                torch.distributed,
                "all_gather",
                side_effect=sim.all_gather,
            )
        )
        stack.enter_context(
            patch.object(
                torch.cuda,
                "device_count",
                side_effect=lambda: device_counts[int(sim.local.rank)],
            )
        )
        results, errors = _run_two_rank(exchange_fn, sim)
    assert not sim.deadlock, "asymmetric ordinal validation deadlocked"
    assert errors == [None, None], errors
    assert all(result[0] == "error" for result in results), results
    assert sim.completed == {0: 3, 1: 3}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)

    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    results, errors, get_calls = _run_pipeline_two_ranks(
        w4a8,
        fq,
        sim,
        groups,
        device_counts=device_counts,
        current_devices={0: 12, 1: 13},
    )
    assert not sim.deadlock, "pipeline validation fallback deadlocked"
    assert errors == [None, None], errors
    assert not get_calls
    assert [result for result, _method in results] == [False, False]
    assert all(method._peer_comm is None for _r, method in results)
    assert sim.completed == {0: 3, 1: 3}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)
    print(
        "PASS asymmetric peer ordinal validation: both ranks fall back "
        "before get_peer_comm"
    )


def check_cache_state_coordination_two_ranks(w4a8) -> None:
    # Asymmetric local cache state: rank 0 cached, rank 1 fresh. Both must
    # agree to fall back instead of rank 1 entering validation alone.
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    key0 = w4a8._peer_cache_key(12, 12, 13, groups[0])
    key1 = w4a8._peer_cache_key(13, 13, 12, groups[1])
    w4a8._PEER_COMMS[key0] = object()
    peer_calls = []

    def fail_peer(*args, **kwargs):
        peer_calls.append((args, kwargs))
        raise AssertionError("asymmetric cache must not start peer init")

    def rank_fn(rank: int):
        return w4a8.get_peer_comm(
            12 + rank, 12 + rank, 13 - rank, tp_group=groups[rank]
        )

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                torch.distributed,
                "all_gather",
                side_effect=sim.all_gather,
            )
        )
        stack.enter_context(
            patch.object(torch.cuda, "device_count", return_value=16)
        )
        stack.enter_context(
            patch.object(w4a8, "PeerAllReduce", side_effect=fail_peer)
        )
        results, errors = _run_two_rank(rank_fn, sim)
    assert not sim.deadlock, "asymmetric cache state deadlocked"
    assert errors == [None, None], errors
    assert results == [None, None], results
    assert not peer_calls
    assert sim.completed == {0: 1, 1: 1}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)
    assert key0 not in w4a8._PEER_COMMS
    assert key0 in w4a8._PEER_DISABLED
    assert key1 in w4a8._PEER_DISABLED

    # Both cached: paired entry agreement returns each cached comm without
    # entering validation or initialization.
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    key0 = w4a8._peer_cache_key(12, 12, 13, groups[0])
    key1 = w4a8._peer_cache_key(13, 13, 12, groups[1])
    comm0, comm1 = object(), object()
    w4a8._PEER_COMMS[key0] = comm0
    w4a8._PEER_COMMS[key1] = comm1
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                torch.distributed,
                "all_gather",
                side_effect=sim.all_gather,
            )
        )
        stack.enter_context(
            patch.object(torch.cuda, "device_count", return_value=16)
        )
        stack.enter_context(
            patch.object(w4a8, "PeerAllReduce", side_effect=fail_peer)
        )
        results, errors = _run_two_rank(rank_fn, sim)
    assert not sim.deadlock, "paired cache hit deadlocked"
    assert errors == [None, None], errors
    assert results[0] is comm0 and results[1] is comm1, results
    assert sim.completed == {0: 1, 1: 1}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)

    # Asymmetric disabled state: rank 0 disabled, rank 1 fresh.
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    key0 = w4a8._peer_cache_key(12, 12, 13, groups[0])
    key1 = w4a8._peer_cache_key(13, 13, 12, groups[1])
    w4a8._PEER_DISABLED[key0] = "local disabled"
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                torch.distributed,
                "all_gather",
                side_effect=sim.all_gather,
            )
        )
        stack.enter_context(
            patch.object(torch.cuda, "device_count", return_value=16)
        )
        stack.enter_context(
            patch.object(w4a8, "PeerAllReduce", side_effect=fail_peer)
        )
        results, errors = _run_two_rank(rank_fn, sim)
    assert not sim.deadlock, "asymmetric disabled state deadlocked"
    assert errors == [None, None], errors
    assert results == [None, None], results
    assert sim.completed == {0: 1, 1: 1}, sim.completed
    assert key1 in w4a8._PEER_DISABLED
    print("PASS cache/disabled entry state is coordinated across TP2 ranks")


def check_enable_failure_no_free_without_close(w4a8) -> None:
    for mode in ("missing_symbol", "close_error"):
        w4a8._PEER_COMMS.clear()
        w4a8._PEER_DISABLED.clear()
        sim = _TwoRankCollectiveSim(timeout=2.0)
        cpu_group, groups = _sim_tp_groups(sim)
        libs = [
            _FakePeerLib(0, enable_rc=2),
            _FakePeerLib(
                1,
                supports_close=(mode != "missing_symbol"),
                close_rc=2 if mode == "close_error" else 0,
            ),
        ]
        router = _RankRouterLib(sim, libs)

        def rank_fn(rank: int):
            return w4a8.get_peer_comm(
                12 + rank, 12 + rank, 13 - rank, tp_group=groups[rank]
            )

        with contextlib.ExitStack() as stack:
            for patcher in _coordinated_init_patches(w4a8, sim, router):
                stack.enter_context(patcher)
            results, errors = _run_two_rank(rank_fn, sim)

        assert not sim.deadlock, f"{mode}: cleanup deadlocked"
        assert errors == [None, None], (mode, errors)
        assert results == [None, None], (mode, results)
        assert not sim.barrier_calls
        assert sim.completed == {0: 9, 1: 9}, (mode, sim.completed)
        assert all(group is cpu_group for group in sim.groups_seen)
        assert "free" not in libs[0].calls, (mode, libs[0].calls)
        assert "free" not in libs[1].calls, (mode, libs[1].calls)
        if mode == "missing_symbol":
            assert "close" not in libs[1].calls, libs[1].calls
            assert libs[1].calls == ["alloc", "enable", "open", "zero"]
        else:
            assert libs[1].calls == [
                "alloc",
                "enable",
                "open",
                "zero",
                "close",
            ]
        assert libs[0].calls == ["alloc", "enable"]
    print(
        "PASS unsafe close: no export free when peer close is missing/fails"
    )


def check_close_precedes_free_when_both_opened(w4a8) -> None:
    w4a8._PEER_COMMS.clear()
    w4a8._PEER_DISABLED.clear()
    sim = _TwoRankCollectiveSim(timeout=2.0)
    cpu_group, groups = _sim_tp_groups(sim)
    event_log = _EventLog()
    libs = [
        _FakePeerLib(0, zero_rc=2, event_log=event_log),
        _FakePeerLib(1, event_log=event_log),
    ]
    router = _RankRouterLib(sim, libs)

    def rank_fn(rank: int):
        return w4a8.get_peer_comm(
            12 + rank, 12 + rank, 13 - rank, tp_group=groups[rank]
        )

    with contextlib.ExitStack() as stack:
        for patcher in _coordinated_init_patches(w4a8, sim, router):
            stack.enter_context(patcher)
        results, errors = _run_two_rank(rank_fn, sim)

    assert not sim.deadlock, "both-opened cleanup deadlocked"
    assert errors == [None, None], errors
    assert results == [None, None], results
    assert not sim.barrier_calls
    assert sim.completed == {0: 9, 1: 9}, sim.completed
    assert all(group is cpu_group for group in sim.groups_seen)
    assert libs[0].calls == [
        "alloc",
        "enable",
        "open",
        "zero",
        "close",
        "free",
    ], libs[0].calls
    assert libs[1].calls == [
        "alloc",
        "enable",
        "open",
        "zero",
        "close",
        "free",
    ], libs[1].calls
    events = event_log.events
    close_idx = {
        rank: next(
            i
            for i, (name, event_rank) in enumerate(events)
            if name == "close" and event_rank == rank
        )
        for rank in (0, 1)
    }
    free_idx = {
        rank: next(
            i
            for i, (name, event_rank) in enumerate(events)
            if name == "free" and event_rank == rank
        )
        for rank in (0, 1)
    }
    assert max(close_idx.values()) < min(free_idx.values()), events
    assert close_idx[1] < free_idx[0], events
    assert close_idx[0] < free_idx[1], events
    print(
        "PASS both-opened cleanup: every export free follows peer close"
    )


def main() -> None:
    w4a8 = _load_w4a8()
    fq = _load_fractional_q4(w4a8)
    check_dp8_peer_devices(w4a8)
    check_exchange_handles_uses_tp_group(w4a8)
    check_barrier_uses_tp_subgroup(w4a8)
    check_invalid_devices_and_uninitialized(w4a8)
    check_get_peer_comm_cache_and_rejections(w4a8)
    check_peer_all_reduce_validation(w4a8)
    check_try_peer_pipeline_dp8(w4a8, fq)
    check_try_peer_pipeline_real_exchange(w4a8, fq)
    check_try_peer_pipeline_fallbacks(w4a8, fq)
    check_unilateral_alloc_failure_falls_back(w4a8)
    check_unilateral_enable_failure_falls_back(w4a8)
    check_coordinated_init_success_two_ranks(w4a8)
    check_pipeline_unilateral_visibility_fallback(w4a8, fq)
    check_pipeline_asymmetric_validation_fallback(w4a8, fq)
    check_cache_state_coordination_two_ranks(w4a8)
    check_enable_failure_no_free_without_close(w4a8)
    check_close_precedes_free_when_both_opened(w4a8)
    print("ALL MUSE DP PEER TESTS PASSED")


if __name__ == "__main__":
    main()

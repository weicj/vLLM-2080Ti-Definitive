# SPDX-License-Identifier: Apache-2.0
"""CPU/mock checks for Muse W4A8 TP2 peer mapping under DP>1.

Usage (inside the vLLM runtime image, no GPU required):

    python3 tests/standalone_tests/test_muse_dp_peer.py

The test loads the repository ``w4a8.py`` and ``fractional_q4.py`` directly,
so it exercises the working tree rather than the copy baked into the image.
"""

from __future__ import annotations

import ctypes
import importlib.util
import struct
import sys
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
            side_effect=_fake_all_gather_for(
                0, struct.pack("<q", 13), captured
            ),
        ),
    ):
        peer = w4a8.exchange_tp_peer_device(12, device=12, tp_group=rank12)
    assert peer == 13, peer
    assert captured[0]["group"] is rank12.cpu_group
    assert captured[0]["count"] == 2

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
            side_effect=_fake_all_gather_for(
                1, struct.pack("<q", 12), captured
            ),
        ),
    ):
        peer = w4a8.exchange_tp_peer_device(13, device=13, tp_group=rank13)
    assert peer == 12, peer
    assert captured[0]["group"] is rank13.cpu_group

    # Single-DP TP2 keeps its original 0/1 device pairing.
    rank0 = FakeTPGroup([0, 1], 0)
    captured = []
    with (
        patch.object(torch.cuda, "device_count", return_value=2),
        patch.object(
            torch.distributed,
            "all_gather",
            side_effect=_fake_all_gather_for(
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
            side_effect=_fake_all_gather_for(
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
    local_payload = bytes(captured[0]["tensor"].tolist())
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
            side_effect=_fake_all_gather_for(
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
                side_effect=_fake_all_gather_for(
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
            side_effect=_fake_all_gather_for(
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

    class FakeComm:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            created.append(self)

    with (
        patch.object(w4a8, "PeerAllReduce", FakeComm),
        patch.object(torch.cuda, "device_count", return_value=16),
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
    assert w4a8.peer_comm_disabled()
    print("PASS get_peer_comm cache key includes peer device/TP mapping")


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

    def fake_exchange(local_dev, device=None, tp_group=None):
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
            side_effect=_fake_all_gather_for(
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
            side_effect=_fake_all_gather_for(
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
    print("ALL MUSE DP PEER TESTS PASSED")


if __name__ == "__main__":
    main()

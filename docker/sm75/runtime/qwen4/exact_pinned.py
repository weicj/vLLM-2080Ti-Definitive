# SPDX-License-Identifier: Apache-2.0
"""Pinned host memory without the power-of-two rounding of PyTorch's host allocator."""
import contextlib
import ctypes
import math
import os
import pathlib

import torch


def _gpu_node_cpus(device: int) -> set[int] | None:
    """CPUs of the NUMA node that hosts the GPU, or None when unknown."""
    try:
        p = torch.cuda.get_device_properties(device)
        bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        node = int(pathlib.Path(f"/sys/bus/pci/devices/{bdf}/numa_node").read_text())
        if node < 0:
            return None
        cpus: set[int] = set()
        text = pathlib.Path(f"/sys/devices/system/node/node{node}/cpulist").read_text()
        for part in text.strip().split(","):
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
        return cpus & os.sched_getaffinity(0) or None
    except (AttributeError, OSError, ValueError):
        return None


@contextlib.contextmanager
def _run_near_gpu(device: int):
    """Allocate from a CPU of the GPU's node, so Linux prefers its local memory."""
    cpus, previous = _gpu_node_cpus(device), os.sched_getaffinity(0)
    try:
        if cpus:
            os.sched_setaffinity(0, cpus)
        yield
    finally:
        os.sched_setaffinity(0, previous)


def _cudart() -> ctypes.CDLL:
    """Return the CUDA runtime library that PyTorch already loaded."""
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
        name = line.rsplit(" ", 1)[-1]
        if "/libcudart" in name and ".so" in name:
            return ctypes.CDLL(name)
    raise RuntimeError("libcudart is not loaded in this process")


def empty_exact_pinned(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Return an uninitialized pinned CPU tensor that uses only the bytes it needs.

    cudaHostAlloc is the call behind PyTorch's own pinned allocations. PyTorch's
    cache rounds the size up to a power of two first, and this skips that step.
    """
    nbytes = math.prod(shape) * dtype.itemsize
    alloc = _cudart().cudaHostAlloc
    alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    alloc.restype = ctypes.c_int
    pointer = ctypes.c_void_p()
    with _run_near_gpu(torch.cuda.current_device()):
        code = alloc(ctypes.byref(pointer), nbytes, 0)
    if code != 0 or not pointer.value:
        raise RuntimeError(f"cudaHostAlloc failed with code {code} for {nbytes} bytes")
    # The table lives as long as the worker, and CUDA frees it at process exit.
    region = (ctypes.c_uint8 * nbytes).from_address(pointer.value)
    return torch.frombuffer(region, dtype=torch.uint8).view(dtype).view(*shape)

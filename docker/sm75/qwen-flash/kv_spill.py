# SPDX-License-Identifier: Apache-2.0
"""One CUDA address range backed by device memory followed by NUMA-local RAM."""

import torch
from cuda.bindings import driver


def _check(call, *args):
    status, *values = call(*args)
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"QSA KV spill: {call.__name__}: {status.name}")
    return values[0] if values else None


def _property(location, location_id):
    prop = driver.CUmemAllocationProp()
    prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = location
    prop.location.id = location_id
    return prop


class _Mapping:
    def __init__(self, size, alignment):
        self.size = size
        self.segments = []
        self.address = _check(driver.cuMemAddressReserve, size, alignment, 0, 0)

    def map(self, offset, size, prop):
        if size == 0:
            return
        address = int(self.address) + offset
        handle = _check(driver.cuMemCreate, size, prop, 0)
        try:
            _check(driver.cuMemMap, address, size, 0, handle, 0)
            self.segments.append((address, size))
        finally:
            _check(driver.cuMemRelease, handle)

    def close(self):
        if self.address is None:
            return
        # The worker owns the arena for the lifetime of its CUDA graphs.
        for address, size in reversed(self.segments):
            _check(driver.cuMemUnmap, address, size)
        _check(driver.cuMemAddressFree, self.address, self.size)
        self.address = None

    def __del__(self):
        # CUDA can already be shut down when the worker exits.
        try:
            if getattr(self, "address", None) is not None:
                _check(driver.cuCtxSynchronize)
                self.close()
        except Exception:
            pass


def allocate_spill_cache(
    size: int, gpu_limit: int, cpu_limit: int, device: torch.device
) -> tuple[torch.Tensor, int, int]:
    """Allocate a GPU prefix and a fixed RAM overflow range with stable addresses."""
    with torch.cuda.device(device):
        gpu = torch.cuda.current_device()
        attr = driver.CUdevice_attribute
        numa = _check(driver.cuDeviceGetAttribute, attr.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, gpu)
        locations = driver.CUmemLocationType
        gpu_prop = _property(locations.CU_MEM_LOCATION_TYPE_DEVICE, gpu)
        cpu_prop = _property(locations.CU_MEM_LOCATION_TYPE_HOST_NUMA, numa)
        least = driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
        alignment = max(
            _check(driver.cuMemGetAllocationGranularity, prop, least)
            for prop in (gpu_prop, cpu_prop)
        )
        aligned = (size + alignment - 1) // alignment * alignment
        gpu_size = min(aligned, gpu_limit // alignment * alignment)
        cpu_size = aligned - gpu_size
        if (gpu_limit > 0 and not gpu_size) or cpu_size > cpu_limit:
            raise ValueError("QSA KV spillover exceeds a placement budget after CUDA alignment")
        mapping = _Mapping(aligned, alignment)
        try:
            mapping.map(0, gpu_size, gpu_prop)
            mapping.map(gpu_size, cpu_size, cpu_prop)
            access = driver.CUmemAccessDesc()
            access.location = gpu_prop.location
            access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _check(driver.cuMemSetAccess, mapping.address, aligned, [access], 1)
            mapping.__cuda_array_interface__ = {
                "shape": (size,),
                "typestr": "|i1",
                "data": (int(mapping.address), False),
                "version": 3,
            }
            backing = torch.as_tensor(mapping, device=torch.device("cuda", gpu))
            backing.zero_()
        except BaseException:
            mapping.close()
            raise
        return backing, gpu_size, cpu_size

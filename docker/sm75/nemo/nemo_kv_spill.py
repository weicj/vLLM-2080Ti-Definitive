# SPDX-License-Identifier: Apache-2.0
import os

from vllm.logger import init_logger

logger = init_logger(__name__)


def nemo_kv_allocator(config, device, default_allocate):
    gpu_budget = os.getenv("VLLM_NEMO_KV_GPU_MIB")
    if gpu_budget is None:
        return default_allocate

    gpu_mib = int(gpu_budget)
    cpu_mib = int(os.environ["VLLM_NEMO_KV_CPU_MIB"])
    if config.model_config.architecture != "MistralLarge5ForConditionalGeneration":
        raise ValueError("NemoChonk host KV requires MistralLarge5ForConditionalGeneration")
    if default_allocate is not None or config.kv_transfer_config is not None:
        raise ValueError("NemoChonk host KV requires fixed allocation without a KV connector")
    if not config.cache_config.get_resolved_kv_cache_layout().is_block_outermost:
        raise ValueError("NemoChonk host KV requires a block-outermost KV cache")
    if gpu_mib < 0 or cpu_mib <= 0:
        raise ValueError("NemoChonk host KV needs a non-negative GPU budget and positive CPU budget")
    from vllm.v1.worker.gguf_kv_spill import allocate_spill_cache

    def allocate(size):
        arena, gpu, cpu = allocate_spill_cache(
            size, gpu_mib << 20, cpu_mib << 20, device,
        )
        logger.info(
            "NemoChonk active KV backing is %.2f MiB GPU and %.2f MiB pinned CPU",
            gpu / (1 << 20),
            cpu / (1 << 20),
        )
        return arena

    return allocate

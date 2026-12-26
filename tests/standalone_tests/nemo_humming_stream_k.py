# SPDX-License-Identifier: Apache-2.0
"""Check ordered Stream-K reduction on a Tesla T10 or RTX 2080 Ti."""

import torch
from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType, LayerConfig
from humming.kernel.humming import HummingKernel
from humming.testing.runner import KernelTestCase, KernelTestRunner


def check_stream_k():
    shape_k, shape_n = 3072, 768
    layer = LayerConfig(
        shape_k=shape_k,
        shape_n=shape_n,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.float8e4m3,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
    )
    compute = ComputeConfig(gemm_type=GemmType.DENSE)
    runner = KernelTestRunner(
        KernelTestCase(name="sm75-stream-k", layer_config=layer, compute_config=compute)
    )
    # 12 output tiles and 12 K blocks across 56 CTAs give four slices per tile.
    tuning = {
        "block_shape": (8, 64, 256),
        "warp_shape": (8, 64, 32),
        "num_sms": 56,
        "num_stages": 3,
        "output_chunk_rows": 32,
        "use_stream_k": True,
    }
    configs = HummingKernel.prepare_kernels(
        runner.layer_config.to_str(), compute.to_str(), tuning
    )
    torch.manual_seed(6613)
    inputs = torch.randn((1, shape_k), device="cuda", dtype=torch.float16)
    outputs = torch.empty((1, shape_n), device="cuda", dtype=torch.float16)
    locks = torch.zeros(ops.get_stream_k_locks_numel(), device="cuda", dtype=torch.int32)

    def run():
        ops.launch_kernel(
            configs=configs, inputs=inputs, outputs=outputs, locks=locks,
            **runner.kernel_tensors,
        )

    run()
    reference = outputs.clone()
    expected = inputs.float() @ runner.weight_ref.float().T
    relative_error = (reference.float() - expected).norm() / expected.norm()
    assert relative_error.item() < 0.003

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for mode, launch in (("eager", run), ("graph", graph.replay)):
        for _ in range(64):
            launch()
            torch.testing.assert_close(outputs, reference, rtol=0, atol=0, msg=mode)
        assert torch.count_nonzero(locks).item() == 0


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    assert torch.cuda.get_device_properties(0).multi_processor_count >= 56
    check_stream_k()

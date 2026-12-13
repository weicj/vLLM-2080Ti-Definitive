# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

import torch

from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.models.qwen4_exp.nvidia.moe_topk import Qwen4CalibratedTopKRouter


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5),
    "requires an SM75 CUDA device",
)
class Qwen4MoeTopKTest(unittest.TestCase):
    def test_calibrated_weights_and_expert_ids_under_cuda_graph(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        logits = torch.randn(17, 256, device="cuda", generator=generator).half()
        hidden = logits.new_zeros(17, 2048)
        for top_k in (4, 16):
            with self.subTest(top_k=top_k):
                router = Qwen4CalibratedTopKRouter(top_k, 256, training_topk=8)
                plain = FusedTopKRouter(top_k, 256)
                router.select_experts(hidden, logits)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    weights, ids = router.select_experts(hidden, logits)

                # Replay with new input to verify the ratio is computed per token.
                logits.normal_(generator=generator)
                graph.replay()
                _, plain_ids = plain.select_experts(hidden, logits)
                torch.testing.assert_close(ids, plain_ids)
                probs = logits.float().softmax(dim=-1)
                mass = probs.topk(8, dim=-1).values.sum(dim=-1, keepdim=True)
                expected = probs.gather(1, ids.long()) / mass
                torch.testing.assert_close(weights, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

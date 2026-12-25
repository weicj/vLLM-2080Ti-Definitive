# SPDX-License-Identifier: Apache-2.0
"""Check the order of SM75 NemoChonk's selected keys in a reused CUDA graph."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.config import CUDAGraphMode
from vllm.models.mistral.mistral_large5.nvidia import sm75_indexer as indexer


def check_graph_order(batch_rows: int) -> None:
    device = "cuda"
    heads, dim = 4, 128
    page_size, capacity, top_k = 64, 8192, 2048
    torch.manual_seed(7236)
    query = torch.randn((batch_rows, heads, dim), device=device, dtype=torch.float16)
    key = torch.empty((batch_rows, dim), device=device, dtype=torch.float16)
    weights = torch.ones((batch_rows, heads), device=device, dtype=torch.float32)
    cache = torch.randn(
        (capacity // page_size, page_size, dim), device=device, dtype=torch.float16
    )
    output = torch.empty((batch_rows, top_k), device=device, dtype=torch.int32)

    lengths = torch.empty(1, device=device, dtype=torch.int32)
    slots = torch.empty(batch_rows, device=device, dtype=torch.int64)
    offsets = torch.arange(batch_rows, device=device, dtype=torch.int64)
    metadata = SimpleNamespace(
        num_actual_tokens=batch_rows,
        slot_mapping=slots,
        query_start_loc=torch.tensor([0, batch_rows], device=device, dtype=torch.int32),
        seq_lens=lengths,
        max_seq_len=capacity,
        block_table_tensor=torch.arange(
            capacity // page_size, device=device, dtype=torch.int32
        )[None, :],
    )

    def set_seq_len(seq_len):
        first = seq_len - batch_rows
        key.copy_(cache.flatten(0, 1)[first:seq_len])
        lengths.fill_(seq_len)
        slots.copy_(first + offsets)

    def run():
        indexer.sm75_indexer(query, key, weights, cache, metadata, output)

    long_context = 7240
    short_context = 96
    set_seq_len(long_context)
    graph = torch.cuda.CUDAGraph()
    with (
        patch.object(indexer, "is_forward_context_available", return_value=True),
        patch.object(
            indexer,
            "get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL),
        ),
    ):
        run()
        with torch.cuda.graph(graph):
            run()

    graph.replay()
    reference = output.clone()
    for _ in range(8):
        for seq_len in (short_context, long_context):
            set_seq_len(seq_len)
            graph.replay()
            for row, selected in enumerate(output.cpu()):
                end = seq_len - batch_rows + row + 1
                count = min(end, top_k)
                assert (selected[:count] >= 0).all()
                assert (selected[:count] < end).all()
                assert (selected[:count - 1] < selected[1:count]).all()
                assert (selected[count:] == -1).all()
                if end < top_k:
                    torch.testing.assert_close(
                        selected[:count], torch.arange(count, dtype=selected.dtype)
                    )
            if seq_len == long_context:
                torch.testing.assert_close(output, reference, rtol=0, atol=0)


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    for batch_rows in (1, 4):
        check_graph_order(batch_rows)

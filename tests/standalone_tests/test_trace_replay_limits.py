#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace replay token lists must fit the worker's max_model_len buffer.

The worker stages trace_decode_token_ids into a row of width max_model_len
without a length check, so oversized lists must be refused during API
validation. Runs on CPU inside the image.
"""

from types import SimpleNamespace

from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError


def _model(max_model_len):
    return SimpleNamespace(
        max_model_len=max_model_len,
        get_vocab_size=lambda: 100,
    )


def main():
    params = SamplingParams(trace_decode_token_ids=[1, 2, 3, 4], n=1)
    params._validate_trace_replay(_model(4), None)

    params = SamplingParams(trace_decode_token_ids=[1, 2, 3, 4, 5], n=1)
    try:
        params._validate_trace_replay(_model(4), None)
    except VLLMValidationError as error:
        assert "max_model_len" in str(error)
        assert error.parameter == "trace_decode_token_ids"
    else:
        raise AssertionError("oversized trace_decode_token_ids was accepted")
    print("trace_replay_limits_ok")


if __name__ == "__main__":
    main()

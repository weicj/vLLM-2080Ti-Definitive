#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lists the worker's sampler has no room for are refused before the engine.

An error in the worker's ``add_request`` ends the engine for every client. Each
list is tried at its limit and one entry beyond it: the early check of
docker/sm75/patches/sampling/sampler-list-limits.patch has to agree with the
worker both times. Runs on the CPU.

Usage:  python tests/standalone_tests/test_sampler_list_limits.py
"""
import inspect
import sys
from unittest.mock import MagicMock

from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState

EOS = [7, 8]


class _Tokenizer:
    """One token per word, as long as the word."""

    max_token_id = 99999

    def encode(self, text, add_special_tokens=False):
        return [len(word) for word in text.split()]


def _ids(count):
    return list(range(1000, 1000 + count))


# The EOS tokens count as stop tokens, too, and every bad word is stored with
# and without a space before it, unless both give the same tokens.
CASES = {
    "allowed_token_ids": (1024, lambda n: {"allowed_token_ids": _ids(n)}),
    "logit_bias": (1024, lambda n: {"logit_bias": dict.fromkeys(_ids(n), 1.0)}),
    "stop_token_ids": (
        128 - len(EOS),
        lambda n: {"min_tokens": 1, "stop_token_ids": _ids(n)},
    ),
    "bad_words": (1024, lambda n: {"bad_words": ["a " * 512, "bb " * (n - 512)]}),
}


def _params(**given):
    params = SamplingParams(**given)
    params.update_from_generation_config({"eos_token_id": EOS}, EOS[0])
    params.update_from_tokenizer(_Tokenizer())
    return params


def _refused_early(params):
    try:
        params.verify_sampler_limits()
    except VLLMValidationError as error:
        return str(error)
    return None


def _refused_by_worker(params):
    # The checks are the worker's own; only its buffers, which need a GPU, are
    # stand-ins.
    try:
        LogitBiasState.add_request(MagicMock(), 0, params)
        BadWordsState.add_request(MagicMock(), 0, params)
    except ValueError as error:
        return str(error)
    return None


def main():
    for name, (limit, given) in CASES.items():
        for count in (limit, limit + 1):
            params = _params(**given(count))
            early, worker = _refused_early(params), _refused_by_worker(params)
            print(f"{name} {count}: early={early!r} worker={worker!r}")
            assert (early is not None) == (count > limit), name
            assert (worker is not None) == (count > limit), name
            assert early is None or name in early, name
    # Without min_tokens the sampler never sees the stop tokens.
    assert _refused_early(_params(stop_token_ids=_ids(500))) is None
    assert "verify_sampler_limits()" in inspect.getsource(InputProcessor)
    print("sampler_list_limits_ok")


if __name__ == "__main__":
    sys.exit(main())

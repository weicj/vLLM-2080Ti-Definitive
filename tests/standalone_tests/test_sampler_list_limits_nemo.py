#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lists the worker's sampler has no room for are refused before the engine.

An error in the worker's ``add_request`` ends the engine for every client. Each
list is tried at its limit and one entry beyond it: the early check of
docker/sm75/patches/sampling/sampler-list-limits-nemo.patch has to agree with the
worker both times. Runs on the CPU.

Usage:  python tests/standalone_tests/test_sampler_list_limits_nemo.py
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
            params_refused = False
            try:
                params = _params(**given(count))
            except VLLMValidationError as error:
                # vLLM 0.36 already checks bad_words totals in
                # update_from_tokenizer; it is still refused before the engine.
                params_refused = True
                early, worker = str(error), None
            else:
                early, worker = _refused_early(params), _refused_by_worker(params)
            print(f"{name} {count}: early={early!r} worker={worker!r}")
            assert (early is not None) == (count > limit), name
            assert count > limit or not params_refused, name
            if not params_refused:
                assert (worker is not None) == (count > limit), name
            assert early is None or name in early, name
    # Without min_tokens the sampler never sees the stop tokens.
    # vLLM 0.36's constructor caps raw stop_token_ids at 128, so use that cap
    # plus the model's EOS ids (which push all_stop_token_ids above 128).
    assert _refused_early(_params(stop_token_ids=_ids(128))) is None
    assert "verify_sampler_limits()" in inspect.getsource(InputProcessor)
    # Without a tokenizer the worker silently skips bad_words; refuse instead.
    try:
        SamplingParams(bad_words=["a"]).verify_sampler_limits()
    except VLLMValidationError as error:
        assert "tokenizer" in str(error)
    else:
        raise AssertionError("bad_words without tokenizer was accepted")
    print("sampler_list_limits_nemo_ok")


if __name__ == "__main__":
    sys.exit(main())

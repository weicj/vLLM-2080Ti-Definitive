#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check that in-engine offloading connectors are not KV consumers.

Run inside the built vLLM image after applying
docker/sm75/patches/shared/0022-offloading-connector-mm-budget.patch.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from vllm.config import VllmConfig


def _resolve(
    connector: str | None,
    *,
    is_kv_consumer: bool = True,
    language_model_only: bool = False,
    enable_mm_embeds: bool = False,
    ec_consumer: bool = False,
):
    mm = SimpleNamespace(
        language_model_only=language_model_only,
        enable_mm_embeds=enable_mm_embeds,
        allow_missing_mm_embeddings=False,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(multimodal_config=mm),
        ec_transfer_config=(
            SimpleNamespace(is_ec_consumer=True) if ec_consumer else None
        ),
        kv_transfer_config=(
            None
            if connector is None
            else SimpleNamespace(
                is_kv_consumer=is_kv_consumer,
                kv_connector=connector,
            )
        ),
    )
    VllmConfig._resolve_mm_embedding_inputs(cfg)
    return mm


class OffloadingMmBudgetTest(unittest.TestCase):
    def test_offloading_connector_is_not_a_disaggregated_kv_consumer(self):
        for connector in ("OffloadingConnector", "SimpleCPUOffloadConnector"):
            for language_model_only in (False, True):
                for enable_mm_embeds in (False, True):
                    with self.subTest(
                        connector=connector,
                        language_model_only=language_model_only,
                        enable_mm_embeds=enable_mm_embeds,
                    ):
                        mm = _resolve(
                            connector,
                            language_model_only=language_model_only,
                            enable_mm_embeds=enable_mm_embeds,
                        )
                        self.assertFalse(mm.allow_missing_mm_embeddings)
                        self.assertEqual(mm.enable_mm_embeds, enable_mm_embeds)

    def test_other_kv_connectors_keep_consumer_behavior(self):
        mm = _resolve("NixlConnector")
        self.assertTrue(mm.allow_missing_mm_embeddings)
        self.assertTrue(mm.enable_mm_embeds)

        text_only = _resolve("NixlConnector", language_model_only=True)
        self.assertFalse(text_only.allow_missing_mm_embeddings)
        self.assertFalse(text_only.enable_mm_embeds)

        explicit = _resolve(
            "NixlConnector", language_model_only=True, enable_mm_embeds=True
        )
        self.assertTrue(explicit.allow_missing_mm_embeddings)
        self.assertTrue(explicit.enable_mm_embeds)

    def test_non_consumer_and_ec_consumer_are_unchanged(self):
        producer = _resolve("NixlConnector", is_kv_consumer=False)
        self.assertFalse(producer.allow_missing_mm_embeddings)
        self.assertFalse(producer.enable_mm_embeds)

        ec = _resolve(None, ec_consumer=True)
        self.assertTrue(ec.allow_missing_mm_embeddings)
        self.assertTrue(ec.enable_mm_embeds)


if __name__ == "__main__":
    unittest.main()

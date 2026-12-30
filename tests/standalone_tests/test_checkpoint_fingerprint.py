# SPDX-License-Identifier: Apache-2.0
"""Standalone correctness checks for persistent KV checkpoint identity."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import checkpoint_fingerprint  # noqa: E402


class CheckpointFingerprintTests(unittest.TestCase):
    def test_rechecks_earlier_files_after_hashing_all_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.safetensors"
            first.write_bytes(b"old")
            (root / "b.safetensors").write_bytes(b"second")
            scan = checkpoint_fingerprint._checkpoint_files
            scans = 0

            def replace_after_hashing(path, role):
                nonlocal scans
                scans += 1
                if scans == 2:
                    first.write_bytes(b"updated shard")
                return scan(path, role)

            with patch.object(
                checkpoint_fingerprint,
                "_checkpoint_files",
                side_effect=replace_after_hashing,
            ):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    checkpoint_fingerprint.fingerprint_checkpoints(str(root))

    def test_rechecks_file_set_after_hashing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.safetensors").write_bytes(b"old")
            scan = checkpoint_fingerprint._checkpoint_files
            scans = 0

            def add_after_hashing(path, role):
                nonlocal scans
                scans += 1
                if scans == 2:
                    (root / "b.safetensors").write_bytes(b"new")
                return scan(path, role)

            with patch.object(
                checkpoint_fingerprint,
                "_checkpoint_files",
                side_effect=add_after_hashing,
            ):
                with self.assertRaisesRegex(ValueError, "file set changed"):
                    checkpoint_fingerprint.fingerprint_checkpoints(str(root))


class CheckpointFingerprintCacheTests(unittest.TestCase):
    def _make_checkpoint(self, root: Path) -> None:
        root.mkdir(parents=True)
        (root / "config.json").write_text("{}\n", encoding="utf-8")
        (root / "model-00001.safetensors").write_bytes(b"first shard")
        (root / "model-00002.safetensors").write_bytes(b"second shard")

    def test_cache_hit_skips_full_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            cache = base / "cache"
            self._make_checkpoint(model)

            expected = checkpoint_fingerprint.fingerprint_checkpoints(str(model))
            first = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), cache_dir=str(cache)
            )
            self.assertEqual(expected, first)
            entries = list(cache.glob("*.json"))
            self.assertEqual(1, len(entries))
            payload = json.loads(entries[0].read_text(encoding="utf-8"))
            self.assertEqual("sha256-v1", payload["algorithm"])
            self.assertEqual(first, payload["fingerprint"])
            self.assertEqual(
                ["config.json", "model-00001.safetensors", "model-00002.safetensors"],
                [item["relative"] for item in payload["roles"][0]["files"]],
            )

            with patch.object(
                checkpoint_fingerprint,
                "_hash_checkpoints",
                side_effect=AssertionError("cache hit re-hashed checkpoint bytes"),
            ):
                self.assertEqual(
                    expected,
                    checkpoint_fingerprint.fingerprint_checkpoints(
                        str(model), cache_dir=str(cache)
                    ),
                )

    def test_cache_invalidates_on_same_size_content_change(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            cache = base / "cache"
            self._make_checkpoint(model)
            first = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), cache_dir=str(cache)
            )
            (model / "model-00001.safetensors").write_bytes(b"other shard")
            second = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), cache_dir=str(cache)
            )
            self.assertNotEqual(first, second)
            self.assertEqual(
                second,
                checkpoint_fingerprint.fingerprint_checkpoints(str(model)),
            )

    def test_cache_invalidates_on_file_set_change(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            cache = base / "cache"
            self._make_checkpoint(model)
            first = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), cache_dir=str(cache)
            )
            (model / "model-00003.safetensors").write_bytes(b"new shard")
            second = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), cache_dir=str(cache)
            )
            self.assertNotEqual(first, second)
            (model / "model-00003.safetensors").unlink()
            self.assertEqual(
                first,
                checkpoint_fingerprint.fingerprint_checkpoints(
                    str(model), cache_dir=str(cache)
                ),
            )

    def test_draft_identity_participates_in_cache_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            draft = base / "draft"
            cache = base / "cache"
            self._make_checkpoint(model)
            self._make_checkpoint(draft)
            first = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), str(draft), cache_dir=str(cache)
            )
            self.assertEqual(
                first,
                checkpoint_fingerprint.fingerprint_checkpoints(
                    str(model), str(draft), cache_dir=str(cache)
                ),
            )
            (draft / "model-00002.safetensors").write_bytes(b"changed draft")
            second = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), str(draft), cache_dir=str(cache)
            )
            self.assertNotEqual(first, second)

    def test_corrupt_or_tampered_cache_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            cache = base / "cache"
            self._make_checkpoint(model)
            expected = checkpoint_fingerprint.fingerprint_checkpoints(
                str(model), cache_dir=str(cache)
            )
            entry = next(cache.glob("*.json"))
            payload = json.loads(entry.read_text(encoding="utf-8"))
            payload["fingerprint"] = "0" * 64
            entry.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                expected,
                checkpoint_fingerprint.fingerprint_checkpoints(
                    str(model), cache_dir=str(cache)
                ),
            )
            self.assertEqual(expected, json.loads(entry.read_text())["fingerprint"])
            entry.write_bytes(b"{not valid json")
            self.assertEqual(
                expected,
                checkpoint_fingerprint.fingerprint_checkpoints(
                    str(model), cache_dir=str(cache)
                ),
            )
            self.assertEqual(expected, json.loads(entry.read_text())["fingerprint"])

    def test_unwritable_cache_does_not_fail_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            self._make_checkpoint(model)
            cache_file = base / "not-a-directory"
            cache_file.write_text("x", encoding="utf-8")
            expected = checkpoint_fingerprint.fingerprint_checkpoints(str(model))
            self.assertEqual(
                expected,
                checkpoint_fingerprint.fingerprint_checkpoints(
                    str(model), cache_dir=str(cache_file)
                ),
            )


if __name__ == "__main__":
    unittest.main()

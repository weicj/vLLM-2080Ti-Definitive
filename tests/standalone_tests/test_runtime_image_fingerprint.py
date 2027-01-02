#!/usr/bin/env python3
"""CPU checks for runtime image fingerprints and compatible image reuse."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import runtime_image as ri  # noqa: E402


def _make_root(tmp: Path) -> Path:
    (tmp / "docker/sm75/patches").mkdir(parents=True)
    (tmp / "tools/flashqla_sm75_patches").mkdir(parents=True)
    (tmp / "PROJECT_RELEASE.env").write_text(
        'FORK_RELEASE="0.3.9"\n'
        'DOCKER_VLLM_VERSION="0.34.0"\n'
        'DOCKER_BASE_IMAGE="docker.io/vllm/vllm-openai@sha256:abc"\n'
        'NEMO_DOCKER_VLLM_VERSION="0.36.0rc1.dev217"\n'
        'NEMO_DOCKER_BASE_IMAGE="docker.io/vllm/vllm-openai@sha256:def"\n',
        encoding="utf-8",
    )
    (tmp / "docker/sm75/Dockerfile").write_text(
        "ARG BASE_IMAGE=x\n"
        "FROM ${BASE_IMAGE}\n"
        "ARG RUNTIME_FINGERPRINT=unknown\n"
        "LABEL io.github.weicj.vllm.upstream-version=\"0.34.0\" \\\n"
        "      io.github.weicj.vllm.runtime-fingerprint=\"${RUNTIME_FINGERPRINT}\"\n"
        "RUN echo runtime\n",
        encoding="utf-8",
    )
    (tmp / "docker/sm75/Dockerfile.nemo").write_text(
        "FROM nemo\nARG RUNTIME_FINGERPRINT=unknown\n"
        "LABEL io.github.weicj.vllm.runtime-fingerprint=\"${RUNTIME_FINGERPRINT}\"\n",
        encoding="utf-8",
    )
    (tmp / "docker/sm75/patches/a.patch").write_text("patch\n", encoding="utf-8")
    (tmp / "docker/sm75/README.md").write_text("docs\n", encoding="utf-8")
    (tmp / "tools/flashqla_sm75_patches/gdn.cu").write_text("kernel\n", encoding="utf-8")
    (tmp / "LICENSE").write_text("license\n", encoding="utf-8")
    (tmp / "launcher.sh").write_text("host launcher\n", encoding="utf-8")
    return tmp


def _write_fake_docker(path: Path, *, tags: list[str], labels: dict[str, dict[str, str]]) -> Path:
    payload = json.dumps({"tags": tags, "labels": labels})
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"DATA = json.loads({payload!r})\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['image', 'ls']:\n"
        "    for tag in DATA['tags']:\n"
        "        repo, _, name = tag.partition(':')\n"
        "        print(f'{repo}\\t{name}')\n"
        "    raise SystemExit(0)\n"
        "if args[:2] == ['image', 'inspect']:\n"
        "    if args[2] == '--format':\n"
        "        tag = args[4]\n"
        "        labels = DATA['labels'].get(tag)\n"
        "        if labels is None:\n"
        "            print('Error response from daemon: No such image: ' + tag, file=sys.stderr)\n"
        "            raise SystemExit(1)\n"
        "        print(json.dumps(labels))\n"
        "        raise SystemExit(0)\n"
        "    tag = args[2]\n"
        "    if tag not in DATA['labels']:\n"
        "        print('Error response from daemon: No such image: ' + tag, file=sys.stderr)\n"
        "        raise SystemExit(1)\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class RuntimeImageFingerprintTests(unittest.TestCase):
    def test_fingerprint_ignores_host_docs_and_fingerprint_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_root(Path(tmp))
            before = ri.runtime_fingerprint(root, family="default")
            (root / "docker/sm75/README.md").write_text("changed docs\n", encoding="utf-8")
            (root / "launcher.sh").write_text("changed launcher\n", encoding="utf-8")
            self.assertEqual(ri.runtime_fingerprint(root, family="default"), before)

            df = root / "docker/sm75/Dockerfile"
            original = df.read_text(encoding="utf-8")
            legacy = (
                "ARG BASE_IMAGE=x\n"
                "FROM ${BASE_IMAGE}\n"
                'LABEL io.github.weicj.vllm.upstream-version="0.34.0"\n'
                "RUN echo runtime\n"
            )
            df.write_text(legacy, encoding="utf-8")
            self.assertEqual(ri.runtime_fingerprint(root, family="default"), before)
            df.write_text(original, encoding="utf-8")
            df.write_text(original + "RUN echo changed\n", encoding="utf-8")
            self.assertNotEqual(ri.runtime_fingerprint(root, family="default"), before)

            df.write_text(original, encoding="utf-8")
            self.assertNotEqual(
                ri.runtime_fingerprint(root, family="default", docker_base="docker.io/vllm/vllm-openai@sha256:changed"),
                before,
            )
            self.assertNotEqual(
                ri.runtime_fingerprint(root, family="nemochonk"),
                before,
            )

    def test_find_compatible_image_matches_label_and_legacy_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_root(Path(tmp))
            fake = _write_fake_docker(
                root / "fake-docker.py",
                tags=[
                    "vllm-2080ti:0.3.9-vllm0.34.0",
                    "vllm-2080ti:0.3.8-vllm0.34.0",
                    "vllm-2080ti:0.3.9-nemo-vllm0.36.0rc1.dev217",
                ],
                labels={
                    "vllm-2080ti:0.3.9-vllm0.34.0": {},
                    "vllm-2080ti:0.3.8-vllm0.34.0": {
                        "org.opencontainers.image.version": "0.3.8",
                    },
                    "vllm-2080ti:0.3.9-nemo-vllm0.36.0rc1.dev217": {
                        "org.opencontainers.image.version": "0.3.9",
                    },
                },
            )
            current = ri.runtime_fingerprint(root, family="default")
            (root / "tools/runtime_image_legacy.json").write_text(
                json.dumps({"default:0.3.8": current}), encoding="utf-8"
            )
            found = ri.find_compatible_image(root, family="default", docker=str(fake))
            self.assertEqual(found, "vllm-2080ti:0.3.8-vllm0.34.0")

            with_label = _write_fake_docker(
                root / "fake-docker-label.py",
                tags=["vllm-2080ti:0.3.7-vllm0.34.0"],
                labels={
                    "vllm-2080ti:0.3.7-vllm0.34.0": {
                        ri.RUNTIME_FINGERPRINT_LABEL: current,
                    },
                },
            )
            self.assertEqual(
                ri.find_compatible_image(root, family="default", docker=str(with_label)),
                "vllm-2080ti:0.3.7-vllm0.34.0",
            )

            stale = _write_fake_docker(
                root / "fake-docker-stale.py",
                tags=["vllm-2080ti:0.3.7-vllm0.34.0"],
                labels={
                    "vllm-2080ti:0.3.7-vllm0.34.0": {
                        ri.RUNTIME_FINGERPRINT_LABEL: "0" * 64,
                    },
                },
            )
            self.assertIsNone(
                ri.find_compatible_image(root, family="default", docker=str(stale))
            )


if __name__ == "__main__":
    unittest.main()

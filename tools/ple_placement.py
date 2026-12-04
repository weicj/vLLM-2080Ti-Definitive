# SPDX-License-Identifier: Apache-2.0
"""Choose RAM placement for a local, sharded Qwen Engram table."""

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

HEADROOM_BYTES = 32 * (1 << 30)
MAX_HEADER_BYTES = 100_000_000


def engram_bytes(model_dir: Path) -> int:
    index = model_dir / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    shards = defaultdict(list)
    for name, shard in weight_map.items():
        if ".ple.ple_embedding.ngram_embedding." in name:
            shards[shard].append(name)

    total = 0
    for shard, tensor_names in shards.items():
        with (model_dir / shard).open("rb") as stream:
            (header_bytes,) = struct.unpack("<Q", stream.read(8))
            if header_bytes > MAX_HEADER_BYTES:
                raise ValueError("safetensors header exceeds maximum size")
            header = json.loads(stream.read(header_bytes))
        for name in tensor_names:
            start, end = header[name]["data_offsets"]
            if not 0 <= start < end:
                raise ValueError("invalid Engram tensor offsets")
            total += end - start
    return total


def available_ram_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("MemAvailable is missing")


def auto_placement(model_dir: Path) -> str:
    try:
        needed = engram_bytes(model_dir)
        if needed and available_ram_bytes() - needed >= HEADROOM_BYTES:
            return "ram"
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        # A missing or unreadable estimate leaves the table file-backed.
        pass
    return "ssd"


if __name__ == "__main__":
    print(auto_placement(Path(sys.argv[1])))

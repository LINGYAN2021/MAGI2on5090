import json
import os
import struct

MAGIC = b"MAGIEXP1"
EXPERT_NAMES = tuple(
    f"{name}{suffix}"
    for name in ("W_gate", "W_up", "W_down")
    for suffix in ("", "_bscale", "_scale")
)


def open_header(path):
    file = open(path, "rb", buffering=0)
    try:
        if file.read(8) != MAGIC:
            raise ValueError(f"Not a MAGI-2 expert pack: {path}")
        header_size = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_size))
        if header.get("version") != 1 or [t["name"] for t in header["tensors"]] != list(EXPERT_NAMES) or len(header.get("source_layers", [])) != header.get("layers"):
            raise ValueError("Unsupported MAGI-2 expert pack")
        expected = header["data_offset"] + header["layers"] * header["experts_per_layer"] * header["record_size"]
        if os.path.getsize(path) != expected:
            raise ValueError("Incomplete MAGI-2 expert pack")
        return header, file
    except BaseException:
        file.close()
        raise

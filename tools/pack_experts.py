import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from expert_pack_format import EXPERT_NAMES, MAGIC, open_header

DTYPES = {"U8": (1, "uint8"), "F32": (4, "float32")}


def main():
    parser = argparse.ArgumentParser(description="Pack MAGI-2 NVFP4 tensors into expert-major records without changing their bytes.")
    parser.add_argument("source", help="Converted ComfyUI NVFP4 safetensors file")
    parser.add_argument("output", help="Destination .magi2experts file; must not exist")
    parser.add_argument("--layers", type=int, default=36, help="Number of leading MoE layers to pack, for validation")
    args = parser.parse_args()
    with open(args.source, "rb") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        source_header = file.read(header_size)
    source_metadata = json.loads(source_header)
    tensors = []
    record_size = 0
    layers = 0
    experts = 0
    while layers < args.layers:
        prefix = f"block.layers.{layers + 2}.mlp.moe_mlp."
        if f"{prefix}W_gate" not in source_metadata:
            break
        layers += 1
    if layers == 0:
        raise ValueError("No MAGI-2 MoE layers found")
    for name in EXPERT_NAMES:
        key = f"block.layers.2.mlp.moe_mlp.{name}"
        metadata = source_metadata[key]
        shape = metadata["shape"]
        experts = shape[0]
        element_size, dtype = DTYPES[metadata["dtype"]]
        size = math.prod(shape[1:]) * element_size
        if metadata["data_offsets"][1] - metadata["data_offsets"][0] != experts * size:
            raise ValueError(f"Inconsistent source byte range: {key}")
        tensors.append({
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "offset": record_size,
            "size": size,
        })
        record_size += size
    if record_size % 4:
        raise ValueError("Expert record must be 4-byte aligned")
    source_layers = []
    for layer in range(layers):
        offsets = {}
        for tensor in tensors:
            key = f"block.layers.{layer + 2}.mlp.moe_mlp.{tensor['name']}"
            metadata = source_metadata[key]
            if metadata["shape"] != tensor["shape"] or DTYPES[metadata["dtype"]][1] != tensor["dtype"]:
                raise ValueError(f"Inconsistent tensor layout: {key}")
            if metadata["data_offsets"][1] - metadata["data_offsets"][0] != experts * tensor["size"]:
                raise ValueError(f"Inconsistent source byte range: {key}")
            offsets[tensor["name"]] = 8 + header_size + metadata["data_offsets"][0]
        source_layers.append({"layer": layer + 2, "offsets": offsets})
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "magi2", "configs", "magi2_preview.json")
    with open(config_path, encoding="utf-8") as file:
        moe_config = json.load(file)["arch_config"]["moe_config"]
    if moe_config["num_heads"] * moe_config["num_experts"] != experts:
        raise ValueError("MoE configuration does not match the expert tensor count")
    header = {
        "version": 1,
        "layers": layers,
        "experts_per_layer": experts,
        "num_heads": moe_config["num_heads"],
        "experts_per_head": moe_config["num_experts"],
        "record_size": record_size,
        "tensors": tensors,
        "source_layers": source_layers,
        "source_header_sha256": hashlib.sha256(source_header).hexdigest(),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data_offset = (16 + len(header_bytes) + 4095) // 4096 * 4096
    header["data_offset"] = data_offset
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data_offset = (16 + len(header_bytes) + 4095) // 4096 * 4096
    if data_offset != header["data_offset"]:
        raise RuntimeError("Pack header crossed its alignment boundary")
    output = args.output + ".building"
    if os.path.exists(args.output) or os.path.exists(output):
        raise FileExistsError(f"Refusing to overwrite {args.output} or {output}")
    started = time.monotonic()
    with open(output, "xb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<Q", len(header_bytes)))
        file.write(header_bytes)
        file.truncate(data_offset + layers * experts * record_size)
    with open(args.source, "rb", buffering=0) as source_file, open(output, "r+b", buffering=0) as destination_file:
        for layer in range(layers):
            destination = np.empty((experts, record_size), dtype=np.uint8)
            values = {}
            for tensor in tensors:
                value = np.empty(experts * tensor["size"], dtype=np.uint8)
                source_file.seek(source_layers[layer]["offsets"][tensor["name"]])
                if source_file.readinto(value) != value.size:
                    raise OSError(f"Short source read at layer {layer}: {tensor['name']}")
                values[tensor["name"]] = value.reshape(experts, -1)
            for expert in range(experts):
                for tensor in tensors:
                    start = tensor["offset"]
                    destination[expert, start:start + tensor["size"]] = values[tensor["name"]][expert]
            destination_file.seek(data_offset + layer * experts * record_size)
            if destination_file.write(memoryview(destination)) != destination.size:
                raise OSError("Short write while packing expert records")
            destination_file.flush()
            del destination, values
            print(f"layer {layer + 1}/{layers}, elapsed {time.monotonic() - started:.1f}s", flush=True)
    os.replace(output, args.output)
    metadata, file = open_header(args.output)
    try:
        if metadata != header:
            raise RuntimeError("Written header does not match")
    finally:
        file.close()
    print(f"Wrote {args.output}: {layers} layers, {experts} experts/layer, {record_size} bytes/expert, {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    main()

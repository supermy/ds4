"""
Extract non-expert FP8 weights from official DeepSeek-V4 safetensors
into a single safetensors file + binary index for GPU residency.

Manually parses safetensors binary format to avoid library compatibility issues.

Usage:
    python3 extract_fp8_weights.py \
        --model-dir /data/ai/models/dsv4/ \
        --output /data/ai/models/dsv4/non_expert_fp8.safetensors
"""

import os
import sys
import json
import argparse
import struct
import mmap
from pathlib import Path
from collections import OrderedDict

try:
    import numpy as np
    import torch
    from safetensors.torch import save_file
except ImportError:
    print("Error: pip install numpy torch safetensors")
    sys.exit(1)

DTYPE_FP8_E4M3 = 0
DTYPE_BF16 = 1
DTYPE_FP32 = 2
DTYPE_U8 = 3
DTYPE_I32 = 4
DTYPE_F16 = 5
DTYPE_UE8M0 = 6

SAFETENSORS_DTYPE_MAP = {
    "BOOL": (1, torch.bool),
    "U8": (1, torch.uint8),
    "I8": (1, torch.int8),
    "I16": (2, torch.int16),
    "I32": (4, torch.int32),
    "I64": (8, torch.int64),
    "F16": (2, torch.float16),
    "BF16": (2, torch.bfloat16),
    "F32": (4, torch.float32),
    "F64": (8, torch.float64),
    "F8_E4M3": (1, torch.float8_e4m3fn),
    "F8_E5M2": (1, torch.float8_e5m2),
    "F8_E8M0": (1, torch.uint8),
}


def parse_safetensors_header(path):
    with open(path, "rb") as f:
        header_size_bytes = f.read(8)
        header_size = struct.unpack("<Q", header_size_bytes)[0]
        header_json = f.read(header_size)
        header = json.loads(header_json)
    return header, 8 + header_size


def read_tensor_from_safetensors(path, header, data_start, key):
    entry = header[key]
    off0, off1 = entry["data_offsets"]
    dtype_str = entry["dtype"]
    shape = entry["shape"]

    info = SAFETENSORS_DTYPE_MAP.get(dtype_str)
    if info is None:
        raise ValueError(f"Unknown dtype {dtype_str} for {key}")

    elem_size, torch_dtype = info
    n_elements = 1
    for d in shape:
        n_elements *= d

    with open(path, "rb") as f:
        f.seek(data_start + off0)
        raw = f.read(off1 - off0)

    arr = np.frombuffer(raw, dtype=np.dtype(f"V{elem_size}"))
    tensor = torch.frombuffer(arr, dtype=torch_dtype).reshape(shape).clone()
    if dtype_str == "F8_E8M0":
        tensor._real_dtype = "UE8M0"
    return tensor


def is_expert_key(key):
    if ".experts." in key:
        return True
    return False


def torch_dtype_to_enum(dtype):
    if dtype == torch.float8_e4m3fn:
        return DTYPE_FP8_E4M3
    if dtype == torch.float8_e8m0fnu:
        return DTYPE_UE8M0
    if dtype == torch.bfloat16:
        return DTYPE_BF16
    if dtype == torch.float32:
        return DTYPE_FP32
    if dtype == torch.uint8:
        return DTYPE_U8
    if dtype == torch.int32:
        return DTYPE_I32
    if dtype == torch.float16:
        return DTYPE_F16
    return DTYPE_U8


def tensor_for_safetensors(tensor):
    if tensor.dtype == torch.float8_e8m0fnu:
        return tensor.view(torch.uint8)
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/ai/models/dsv4/")
    parser.add_argument("--output", default="/data/ai/models/dsv4/non_expert_fp8.safetensors")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    output_path = Path(args.output)

    index_path = model_dir / "model.safetensors.index.json"
    with open(index_path) as f:
        index = json.load(f)

    weight_map = index["weight_map"]
    non_expert_keys = sorted([k for k in weight_map if not is_expert_key(k)])
    expert_keys = [k for k in weight_map if is_expert_key(k)]

    print(f"Non-expert keys: {len(non_expert_keys)}")
    print(f"Expert keys:     {len(expert_keys)}")

    shard_to_keys = {}
    for key in non_expert_keys:
        shard = weight_map[key]
        shard_to_keys.setdefault(shard, []).append(key)

    shard_files = sorted(shard_to_keys.keys())
    print(f"Shard files:     {len(shard_files)}")

    all_tensors = OrderedDict()
    idx_entries = []
    total_bytes = 0

    for shard_name in shard_files:
        shard_path = model_dir / shard_name
        print(f"Loading {shard_name}...")

        header, data_start = parse_safetensors_header(str(shard_path))
        keys_in_shard = shard_to_keys[shard_name]

        for key in keys_in_shard:
            if key not in header:
                print(f"  WARNING: {key} not found in {shard_name}, skipping")
                continue

            tensor = read_tensor_from_safetensors(str(shard_path), header, data_start, key)
            original_dtype = tensor.dtype
            real_dtype_str = getattr(tensor, '_real_dtype', None)
            if real_dtype_str == "UE8M0":
                dtype_enum = DTYPE_UE8M0
            else:
                dtype_enum = torch_dtype_to_enum(original_dtype)
            save_tensor = tensor_for_safetensors(tensor)
            all_tensors[key] = save_tensor
            shape = list(tensor.shape)
            nbytes = tensor.numel() * tensor.element_size()
            total_bytes += nbytes

            idx_entries.append({
                "key": key,
                "dtype": dtype_enum,
                "shape": shape,
                "bytes": nbytes,
            })

            if len(idx_entries) % 100 == 0:
                print(f"  ... {len(idx_entries)} tensors extracted ({total_bytes / 1e9:.2f} GB)")

        del header

    print(f"\nTotal non-expert weights: {total_bytes / 1e9:.2f} GB ({len(idx_entries)} tensors)")
    print(f"Saving safetensors to: {output_path}")

    save_file(all_tensors, str(output_path))
    del all_tensors
    print("Safetensors file saved.")
    print("Done!")


if __name__ == "__main__":
    main()

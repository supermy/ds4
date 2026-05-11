"""GPU inference bridge: C process sends matmul requests, Python executes on GPU.

Protocol (over Unix socket /tmp/ds4_tl_bridge.sock):
  Request:  {cmd: "fp8_gemm", name: str, a: shape, b: shape, ...}
  Response: {status: "ok", data: ...}

Simpler approach: shared memory + semaphore
  C writes input to shared memory, signals Python
  Python reads, runs GPU kernel, writes output, signals C
"""

import importlib.util
import os
import signal
import socket
import struct
import sys
import time

import torch
import tilelang

tilelang.set_log_level("WARNING")

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOCKET_PATH = "/tmp/ds4_tl_bridge.sock"

kernel_mod = None
kernels = {}


def _load_kernel_module():
    global kernel_mod
    if kernel_mod is not None:
        return kernel_mod
    spec = importlib.util.spec_from_file_location(
        "kernel", os.path.join(WORKSPACE, "reference", "kernel.py")
    )
    kernel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel_mod)
    return kernel_mod


def _get_fp8_gemm(name):
    if name in kernels:
        return kernels[name]
    mod = _load_kernel_module()
    configs = {
        "q_b": (32768, 4096),
        "output_a": (8192, 4096),
        "se_gate": (4096, 2048),
        "se_up": (4096, 2048),
        "se_down": (2048, 4096),
        "output_head": (129280, 4096),
    }
    N, K = configs[name]
    kernel = mod.fp8_gemm_kernel(
        N, K, out_dtype="bfloat16", accum_dtype="float32", scale_dtype="float32"
    )
    kernels[name] = kernel
    return kernel


def _get_act_quant():
    if "act_quant" in kernels:
        return kernels["act_quant"]
    mod = _load_kernel_module()
    kernel = mod.act_quant_kernel(
        4096, 128, in_dtype="bfloat16", out_dtype="float8_e4m3fn",
        scale_dtype="float32", inplace=False,
    )
    kernels["act_quant"] = kernel
    return kernel


def fp8_gemm(name, a_cpu, b_cpu):
    """Run fp8_gemm on GPU. a_cpu: BF16 [M,K], b_cpu: BF16 [N,K]. Returns BF16 [M,N]."""
    kernel = _get_fp8_gemm(name)
    a = a_cpu.cuda()
    b = b_cpu.cuda()

    M = a.size(0)
    K = a.size(1)
    N = b.size(0)
    group_size = 128

    a_fp8 = a.to(torch.float8_e4m3fn)
    b_fp8 = b.to(torch.float8_e4m3fn)
    a_s = torch.ones(M, (K + group_size - 1) // group_size, dtype=torch.float32, device="cuda")
    b_s = torch.ones((N + group_size - 1) // group_size, (K + group_size - 1) // group_size, dtype=torch.float32, device="cuda")
    c = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")

    kernel(a_fp8, b_fp8, c, a_s, b_s)
    return c.cpu()


def handle_request(data):
    """Handle a request from the C process."""
    cmd = data["cmd"]
    if cmd == "fp8_gemm":
        name = data["name"]
        a = torch.frombuffer(data["a"], dtype=torch.bfloat16).reshape(data["a_shape"])
        b = torch.frombuffer(data["b"], dtype=torch.bfloat16).reshape(data["b_shape"])
        c = fp8_gemm(name, a, b)
        return {"status": "ok", "c": c.numpy().tobytes(), "c_shape": list(c.shape)}
    elif cmd == "ping":
        return {"status": "ok"}
    else:
        return {"status": "error", "msg": f"unknown cmd: {cmd}"}


def main():
    print(f"ds4 tl bridge: loading kernels...", file=sys.stderr)
    _load_kernel_module()
    _get_fp8_gemm("q_b")
    print(f"ds4 tl bridge: kernels ready", file=sys.stderr)

    if os.path.exists(SOCKET_PATH):
        os.unlink(SOCKET_PATH)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(SOCKET_PATH)
    server.listen(1)
    print(f"ds4 tl bridge: listening on {SOCKET_PATH}", file=sys.stderr)

    while True:
        conn, _ = server.accept()
        try:
            buf = b""
            while len(buf) < 4:
                buf += conn.recv(4 - len(buf))
            length = struct.unpack("<I", buf)[0]
            buf = b""
            while len(buf) < length:
                buf += conn.recv(length - len(buf))
            import json
            data = json.loads(buf)
            result = handle_request(data)
            resp = json.dumps(result).encode()
            conn.sendall(struct.pack("<I", len(resp)) + resp)
        except Exception as e:
            print(f"ds4 tl bridge: error: {e}", file=sys.stderr)
        finally:
            conn.close()


if __name__ == "__main__":
    main()

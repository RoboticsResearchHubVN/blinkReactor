"""Message codec of the live-editing link (blinkreactor.live <-> the Blender add-on): stdlib + numpy only, so the
same file runs inside Blender (tools/pack_blender_addon.py copies it into the add-on).

A message is a 4-byte big-endian header length, a JSON header, then the raw bytes of its arrays in header order:
{"type": ..., ..., "arrays": [[name, dtype, shape], ...]}.
"""

import json
import socket
import struct

import numpy as np


def send(sock: socket.socket, header: dict, arrays: dict | None = None) -> None:
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    h = dict(header, arrays=[[k, v.dtype.str, list(v.shape)] for k, v in arrays.items()])
    hb = json.dumps(h).encode()
    sock.sendall(struct.pack(">I", len(hb)) + hb)
    for v in arrays.values():
        sock.sendall(memoryview(v).cast("B"))


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("connection closed")
        got += k
    return buf


def recv(sock: socket.socket) -> tuple[dict, dict]:
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    header = json.loads(_recv_exact(sock, n).decode())
    arrays = {}
    for name, dtype, shape in header.pop("arrays", []):
        dt = np.dtype(dtype)
        size = int(np.prod(shape)) * dt.itemsize
        arrays[name] = np.frombuffer(_recv_exact(sock, size), dtype=dt).reshape(shape)
    return header, arrays

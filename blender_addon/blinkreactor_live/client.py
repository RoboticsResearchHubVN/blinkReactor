"""Connection to ``python -m blinkreactor.live``: blocking hello, then requests sent at once and replies polled from a
timer (Blender's UI never waits on a rollout)."""

import select
import socket

from . import wire

CONN = {"sock": None, "busy": False, "req": 0}


def connect(host, port, timeout=10.0):
    close()
    s = socket.create_connection((host, port), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    wire.send(s, {"type": "hello"})
    header, arrays = wire.recv(s)
    if header.get("type") != "robot":
        s.close()
        raise ConnectionError(header.get("message", f"unexpected reply {header.get('type')}"))
    s.settimeout(None)
    CONN.update(sock=s, busy=False)
    return header, arrays


def close():
    if CONN["sock"] is not None:
        try:
            CONN["sock"].close()
        except OSError:
            pass
    CONN.update(sock=None, busy=False)


def connected():
    return CONN["sock"] is not None


def request(header, arrays):
    """Send a rollout request (a newer one supersedes a running one on the server). Returns its id."""
    CONN["req"] += 1
    wire.send(CONN["sock"], dict(header, type="rollout", req_id=CONN["req"]), arrays)
    CONN["busy"] = True
    return CONN["req"]


def poll():
    """(header, arrays) of a reply if one is ready, else None."""
    s = CONN["sock"]
    if s is None or not select.select([s], [], [], 0)[0]:
        return None
    header, arrays = wire.recv(s)
    if header.get("type") == "result" and header.get("req_id") == CONN["req"] or header.get("type") == "error":
        CONN["busy"] = False
    return header, arrays

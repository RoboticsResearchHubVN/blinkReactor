"""Live retargeting server for the Blender add-on, or one clip offline.

    python -m blinkreactor.live --ckpt logs/rt_all/ckpt_096000.pt [--port 8765]
    python -m blinkreactor.live --ckpt ... --offline clip.bvh|clip_stageii.npz|clip.pkl --out traj.npz \\
        [--smplx_models DIR] [--name CMU/88/88_01_stageii_retargeted]

Offline inputs: SOMA BVH (BONES-SEED soma_uniform), AMASS SMPL-X stage-II npz, BONES-SEED SMPL pkl (the last two
need --smplx_models). --name picks the training clip whose learned height offset p_z to use (default: the median).
"""

import argparse
import select
import socket
import time
import traceback

import numpy as np


def load_offline(path: str, smplx_models: str | None):
    from blinkreactor.skeleton import BodyModels
    from blinkreactor.skeleton.sources import (
        load_amass,
        load_bones_seed,
        load_soma_bvh,
        smplx_to_skeleton,
    )

    if path.endswith(".bvh"):
        return load_soma_bvh(path)
    if not smplx_models:
        raise SystemExit("--smplx_models is needed for SMPL-X / SMPL inputs")
    clip = load_bones_seed(path) if path.endswith(".pkl") else load_amass(path)
    return smplx_to_skeleton(clip, BodyModels(smplx_models)(clip.gender))


def serve(lr, host: str, port: int) -> None:
    from blinkreactor.live import wire

    meta, meshes = lr.robot_meshes()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[live] listening on {host}:{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[live] client {addr}", flush=True)
        pending = None
        try:
            while True:
                header, arrays = pending if pending else wire.recv(conn)
                pending = None
                kind = header.get("type")
                if kind == "hello":
                    wire.send(conn, dict(meta, type="robot"), meshes)
                elif kind == "rollout":
                    clip = lr.clip_from_world(header["rig"], arrays["G"], arrays["pelvis"], arrays["rest"], float(header["fps"]))
                    newer = lambda c=conn: bool(select.select([c], [], [], 0)[0])  # a newer edit arrived
                    out = lr.rollout(clip, header.get("name") or None, should_abort=newer)
                    if out is None:
                        pending = wire.recv(conn)
                        print("[live] rollout superseded by a newer edit", flush=True)
                        continue
                    info = out.pop("info")
                    print(f"[live] {header.get('name') or 'clip'}: {info}", flush=True)
                    wire.send(conn, dict(info, type="result", req_id=header.get("req_id", 0)), out)
                else:
                    wire.send(conn, {"type": "error", "message": f"unknown message type {kind!r}"})
        except ConnectionError:
            print("[live] client disconnected", flush=True)
        except Exception as e:  # noqa: BLE001  (report to the client, keep serving)
            traceback.print_exc()
            try:
                wire.send(conn, {"type": "error", "message": f"{type(e).__name__}: {e}"})
            except OSError:
                pass
        finally:
            conn.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_seconds", type=float, default=60.0, help="longest clip (frames are reserved up front)")
    ap.add_argument("--offline", default=None, help="convert and track this clip, save --out, exit")
    ap.add_argument("--out", default="live_traj.npz")
    ap.add_argument("--smplx_models", default=None)
    ap.add_argument("--name", default=None, help="training clip whose p_z to use")
    ap.add_argument("--repeat", type=int, default=1, help="offline: run n times (timing)")
    a = ap.parse_args()

    from blinkreactor.live.server import LiveRetargeter

    lr = LiveRetargeter(a.ckpt, a.device, a.max_seconds)
    if a.offline is not None:
        clip = load_offline(a.offline, a.smplx_models)
        for _ in range(a.repeat):
            t0 = time.time()
            out = lr.rollout(clip, a.name)
            print(out["info"], f"wall {time.time() - t0:.2f} s", flush=True)
        np.savez_compressed(a.out, **{k: v for k, v in out.items() if k != "info"}, bodies=np.array(lr.robot_meshes()[0]["bodies"]))
        print(f"saved {a.out}")
        return
    serve(lr, a.host, a.port)


if __name__ == "__main__":
    main()

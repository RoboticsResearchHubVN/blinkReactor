"""blinkReactor Live: edit a human clip in Blender, see the retargeting policy's robot follow it.

Start the server (``python -m blinkreactor.live --ckpt <checkpoint>`` in the blinkreactor environment), then in the 3D
viewport sidebar (N) > blinkReactor: Connect, import or pick the human armature (SMPL-X / AMASS or SOMA / BONES-SEED),
Retarget. With Live on, every keyframe edit of the armature's action re-runs the rollout.
"""

bl_info = {
    "name": "blinkReactor Live",
    "author": "RoboticsResearchHubVN",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > blinkReactor",
    "description": "Live humanoid retargeting of SMPL-X (AMASS) and SOMA (BONES-SEED) clips with a blinkReactor policy",
    "category": "Animation",
}

import time

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import client, rig, robot

_DIRTY = {"t": None}
_TIMER_DT = 0.2


def _props(context):
    return context.scene.blinkreactor


def _rigs():
    meta = robot.STATE["meta"]
    return meta["rigs"] if meta else {"smplx": list(rig.SMPLX_JOINTS)}


def _source(context):
    p = _props(context)
    obj = p.source
    if obj is None or obj.type != "ARMATURE":
        raise RuntimeError("pick the human armature (Source)")
    r = p.rig if p.rig != "AUTO" else rig.detect_rig(obj, _rigs())
    if r is None:
        raise RuntimeError(f"{obj.name}: bones match neither the SMPL-X nor the SOMA rig")
    return obj, r


def send_rollout(context):
    p = _props(context)
    obj, r = _source(context)
    sc = context.scene
    a, b = rig.frame_range(obj, sc)
    frames = np.arange(a, b + 1)
    t0 = time.time()
    G, P, rest = rig.sample(obj, _rigs()[r], frames)
    fps = sc.render.fps / sc.render.fps_base
    if np.abs(rest).max() > 20.0:  # centimeters (a BVH imported at scale 1)
        P, rest = P * 0.01, rest * 0.01
    name = p.clip_name or obj.get("blinkreactor_clip", "")
    client.request({"rig": r, "fps": fps, "name": name, "start": int(a)},
                   {"G": G.astype(np.float32), "pelvis": P[:, 0].astype(np.float32), "rest": rest.astype(np.float32)})
    p.status = f"rolling out {len(frames)} frames ({r}, sampled in {1000 * (time.time() - t0):.0f} ms)..."
    p["_start"] = int(a)
    p["_t_sent"] = time.time()


def _timer():
    ctx = bpy.context
    sc = ctx.scene
    if sc is None or not client.connected():
        return _TIMER_DT
    p = sc.blinkreactor
    try:
        got = client.poll()
        if got is not None:
            header, arrays = got
            if header.get("type") == "error":
                p.status = "server: " + header.get("message", "error")
            elif header.get("type") == "result" and header.get("req_id") == client.CONN["req"]:
                robot.set_result("live", header, arrays, p.get("_start", sc.frame_start))
                if robot.STATE["ghost"] is None:  # the first result is the "original"
                    robot.STATE["ghost"] = robot.STATE["live"]
                    robot.show_ghost(ctx, p.show_ghost)
                robot.update(sc)
                rt = time.time() - p.get("_t_sent", time.time())
                p.status = (f"{header['frames']} frames, {'FELL' if header['failed'] else 'tracked'}; sim {header['t_sim']:.2f} s, "
                            f"round trip {rt:.2f} s" + (f"; p_z of {header['p_clip']}" if header.get("p_clip") else ""))
        if p.live and _DIRTY["t"] is not None and time.time() - _DIRTY["t"] > p.debounce_ms / 1000 and p.source is not None:
            _DIRTY["t"] = None
            send_rollout(ctx)
    except Exception as e:  # noqa: BLE001  (keep the timer alive)
        p.status = f"{type(e).__name__}: {e}"
        if isinstance(e, (ConnectionError, OSError)):
            client.close()
    return _TIMER_DT


@persistent
def _on_depsgraph(scene, depsgraph):
    p = scene.blinkreactor
    if not p.live or p.source is None or p.source.animation_data is None:
        return
    act = p.source.animation_data.action
    for u in depsgraph.updates:
        if act is not None and u.id.original == act:
            _DIRTY["t"] = time.time()
            return


@persistent
def _on_frame(scene, depsgraph=None):
    robot.update(scene)


# ---------------------------------------------------------------- operators


class BM_OT_connect(bpy.types.Operator):
    bl_idname = "blinkreactor.connect"
    bl_label = "Connect"
    bl_description = "Connect to the blinkreactor.live server and build the robot"

    def execute(self, context):
        p = _props(context)
        try:
            meta, arrays = client.connect(p.host, p.port)
        except OSError as e:
            self.report({"ERROR"}, f"cannot connect to {p.host}:{p.port}: {e}")
            return {"CANCELLED"}
        robot.build(context, meta, arrays)
        robot.STATE["live"] = robot.STATE["ghost"] = None
        p.status = f"connected: {meta['robot']}, {len(meta['bodies'])} bodies"
        if p.source is None and context.active_object is not None and context.active_object.type == "ARMATURE":
            p.source = context.active_object
        return {"FINISHED"}


class BM_OT_disconnect(bpy.types.Operator):
    bl_idname = "blinkreactor.disconnect"
    bl_label = "Disconnect"

    def execute(self, context):
        client.close()
        _props(context).status = "disconnected"
        return {"FINISHED"}


class BM_OT_retarget(bpy.types.Operator):
    bl_idname = "blinkreactor.retarget"
    bl_label = "Retarget"
    bl_description = "Send the source clip to the server and show the robot's rollout"

    def execute(self, context):
        if not client.connected():
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        try:
            send_rollout(context)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class BM_OT_snapshot_ghost(bpy.types.Operator):
    bl_idname = "blinkreactor.snapshot_ghost"
    bl_label = "Set Ghost"
    bl_description = "Freeze the current robot motion as the translucent ghost"

    def execute(self, context):
        robot.STATE["ghost"] = robot.STATE["live"]
        robot.update(context.scene)
        return {"FINISHED"}


class BM_OT_import_amass(bpy.types.Operator):
    bl_idname = "blinkreactor.import_amass"
    bl_label = "Import AMASS (SMPL-X)"
    bl_description = "AMASS SMPL-X stage-II npz -> armature + skinned body (needs SMPLX_<gender>.npz)"
    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})
    fps: IntProperty(name="FPS", default=30, min=0, description="Keyframe rate (0: the clip's own)")
    mesh: BoolProperty(name="Body mesh", default=True)

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        p = _props(context)
        if not p.smplx_models:
            self.report({"ERROR"}, "set the SMPL-X models folder first")
            return {"CANCELLED"}
        obj = rig.import_amass(context, bpy.path.abspath(self.filepath), bpy.path.abspath(p.smplx_models), self.fps, self.mesh)
        p.source, p.clip_name = obj, obj["blinkreactor_clip"]
        return {"FINISHED"}


class BM_OT_import_soma(bpy.types.Operator):
    bl_idname = "blinkreactor.import_soma"
    bl_label = "Import SOMA BVH (BONES-SEED)"
    bl_description = "BONES-SEED soma_uniform BVH via Blender's BVH importer (meters, Z up, scene fps from the file)"
    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.bvh", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        import os

        path = bpy.path.abspath(self.filepath)
        bpy.ops.import_anim.bvh(filepath=path, global_scale=0.01, update_scene_fps=True, update_scene_duration=True,
                                rotate_mode="NATIVE", axis_forward="-Z", axis_up="Y")  # fmt: skip
        obj = context.active_object
        name = os.path.basename(path).removesuffix(".bvh")
        obj["blinkreactor_clip"] = name
        p = _props(context)
        p.source, p.clip_name = obj, name
        return {"FINISHED"}


# ---------------------------------------------------------------- UI


class BM_PT_panel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "blinkReactor"
    bl_label = "blinkReactor Live"

    def draw(self, context):
        p = _props(context)
        col = self.layout.column()
        row = col.row(align=True)
        row.prop(p, "host", text="")
        row.prop(p, "port", text="")
        col.operator("blinkreactor.disconnect" if client.connected() else "blinkreactor.connect")
        col.separator()
        col.label(text="Human")
        col.prop(p, "smplx_models")
        row = col.row(align=True)
        row.operator("blinkreactor.import_amass", text="AMASS")
        row.operator("blinkreactor.import_soma", text="SOMA BVH")
        col.prop(p, "source")
        col.prop(p, "rig")
        col.prop(p, "clip_name")
        col.separator()
        col.label(text="Robot")
        row = col.row(align=True)
        row.operator("blinkreactor.retarget")
        row.prop(p, "live", toggle=True)
        col.prop(p, "debounce_ms")
        row = col.row(align=True)
        row.operator("blinkreactor.snapshot_ghost")
        row.prop(p, "show_ghost", toggle=True)
        col.prop(p, "robot_offset")
        col.separator()
        col.label(text=p.status or "not connected")
        if robot.STATE["live"] is not None:
            col.label(text=f"frame: {p.status_frame}")


def _ghost_update(self, context):
    robot.show_ghost(context, self.show_ghost)


def _offset_update(self, context):
    robot.update(context.scene)


class BM_Props(bpy.types.PropertyGroup):
    host: StringProperty(name="Host", default="127.0.0.1")
    port: IntProperty(name="Port", default=8765, min=1, max=65535)
    smplx_models: StringProperty(name="SMPL-X models", subtype="DIR_PATH", description="Folder with SMPLX_{NEUTRAL,MALE,FEMALE}.npz")
    source: PointerProperty(name="Source", type=bpy.types.Object, poll=lambda self, o: o.type == "ARMATURE")
    rig: EnumProperty(name="Rig", items=[("AUTO", "Auto", "From the bone names"), ("smplx", "SMPL-X", "AMASS / smplx_blender_addon"),
                                         ("soma", "SOMA", "BONES-SEED soma_uniform BVH")], default="AUTO")  # fmt: skip
    clip_name: StringProperty(name="Clip", description="Training clip whose learned height offset to use (e.g. 88_03_stageii); empty: median")
    live: BoolProperty(name="Live", default=False, description="Re-run after every keyframe edit")
    debounce_ms: IntProperty(name="Debounce (ms)", default=300, min=0, max=5000)
    show_ghost: BoolProperty(name="Ghost", default=True, update=_ghost_update)
    robot_offset: FloatVectorProperty(name="Robot offset", size=3, default=(1.0, 0.0, 0.0), subtype="TRANSLATION", update=_offset_update)
    status: StringProperty()
    status_frame: StringProperty()


CLASSES = (BM_Props, BM_OT_connect, BM_OT_disconnect, BM_OT_retarget, BM_OT_snapshot_ghost, BM_OT_import_amass,
           BM_OT_import_soma, BM_PT_panel)  # fmt: skip


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.blinkreactor = PointerProperty(type=BM_Props)
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
    bpy.app.handlers.frame_change_post.append(_on_frame)
    bpy.app.timers.register(_timer, first_interval=_TIMER_DT, persistent=True)


def unregister():
    client.close()
    if bpy.app.timers.is_registered(_timer):
        bpy.app.timers.unregister(_timer)
    for h, f in ((bpy.app.handlers.depsgraph_update_post, _on_depsgraph), (bpy.app.handlers.frame_change_post, _on_frame)):
        if f in h:
            h.remove(f)
    del bpy.types.Scene.blinkreactor
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

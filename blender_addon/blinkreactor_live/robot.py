"""The robot in Blender: one empty per body, the visual meshes under it, posed every frame from the last result.

Two sets share the mesh data: "Robot" (the latest rollout) and "Ghost" (a frozen earlier rollout, translucent, the
reference video's "transparent: original"). Results are kept in memory (``STATE``), not in the .blend file.
"""

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

STATE = {"meta": None, "meshes": None, "live": None, "ghost": None}
COLL = "blinkReactor Robot"


def _material(name, rgba, alpha=1.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (rgba[0], rgba[1], rgba[2], alpha)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
        bsdf.inputs["Alpha"].default_value = alpha
        bsdf.inputs["Roughness"].default_value = 0.5
    if alpha < 1.0:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def _collection(name, parent):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        parent.children.link(c)
    return c


def build(context, meta, arrays, color=(0.55, 0.72, 0.88), ghost_alpha=0.25):
    """Create (or replace) the robot and ghost objects from the server's description."""
    STATE["meta"], STATE["meshes"] = meta, arrays
    root = _collection(COLL, context.scene.collection)
    for sub in list(root.children):
        for ob in list(sub.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(sub)
    meshes = []
    for i in range(len(meta["geoms"])):
        me = bpy.data.meshes.new(f"bm_geom{i}")
        me.from_pydata(arrays[f"v{i}"].tolist(), [], arrays[f"f{i}"].tolist())
        me.update()
        me.materials.append(None)  # one slot, filled per object
        meshes.append(me)
    for kind, alpha in (("Robot", 1.0), ("Ghost", ghost_alpha)):
        coll = _collection(f"blinkReactor {kind}", root)
        mat = _material(f"blinkReactor {kind}", color if kind == "Robot" else (0.35, 0.55, 1.0), alpha)
        empties = []
        for b in meta["bodies"]:
            e = bpy.data.objects.new(f"{kind}_{b}", None)
            e.empty_display_size = 0.02
            e.hide_select = kind == "Ghost"
            coll.objects.link(e)
            empties.append(e)
        for i, g in enumerate(meta["geoms"]):
            ob = bpy.data.objects.new(f"{kind}_{meta['bodies'][g['body']]}_g{i}", meshes[i])
            ob.parent = empties[g["body"]]
            ob.matrix_parent_inverse = Matrix.Identity(4)
            ob.matrix_basis = Matrix.LocRotScale(Vector(g["pos"]), Quaternion(g["quat"]), None)
            ob.material_slots[0].link = "OBJECT"  # the mesh is shared by both sets: the material is per object
            ob.material_slots[0].material = mat
            ob.hide_select = kind == "Ghost"
            coll.objects.link(ob)
        coll.hide_viewport = coll.hide_render = kind == "Ghost"
    update(context.scene)


def _set_poses(kind, res, k, offset):
    meta = STATE["meta"]
    pos, quat = res["body_pos"][k], res["body_quat"][k]
    for i, b in enumerate(meta["bodies"]):
        e = bpy.data.objects.get(f"{kind}_{b}")
        if e is not None:
            e.matrix_world = Matrix.LocRotScale(Vector(pos[i] + offset), Quaternion(quat[i]), None)


def step_of_frame(scene, frame, res, start):
    """Control step showing scene frame ``frame`` (clip frame 0 = ``start``): after the warm-up, at 50 Hz."""
    fps = scene.render.fps / scene.render.fps_base
    j = (frame - start) * res["fps"] / fps
    k = res["warmup"] + round(j)
    return int(np.clip(k, 0, len(res["body_pos"]) - 1))


def update(scene):
    if STATE["meta"] is None:
        return
    props = scene.blinkreactor
    offset = np.array(props.robot_offset, dtype=np.float32)
    for kind in ("live", "ghost"):
        res = STATE[kind]
        if res is None:
            continue
        name = "Robot" if kind == "live" else "Ghost"
        k = step_of_frame(scene, scene.frame_current, res, res["start"])
        _set_poses(name, res, k, offset)
        if kind == "live":
            props.status_frame = "fallen" if not res["alive"][k] else "tracking"


def set_result(kind, header, arrays, start):
    STATE[kind] = dict(arrays, fps=header.get("fps", 50), warmup=header["warmup"], start=start, info=header)


def show_ghost(context, show):
    coll = bpy.data.collections.get("blinkReactor Ghost")
    if coll is not None:
        coll.hide_viewport = coll.hide_render = not show

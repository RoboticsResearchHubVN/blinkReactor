"""Human rigs in Blender: sampling an armature's animation into what the server needs, and the AMASS importer.

Sampling reads the action's F-curves for every frame and runs the armature's forward kinematics in numpy (no
``frame_set``), so a 1000-frame clip takes a few tens of ms. Per mapped joint it returns G, the bone's world rotation
relative to its rest pose, the joint (bone head) position, and the rest positions; the server turns these into the
robot skeleton (blinkreactor.skeleton.SkeletonClip.from_world). Constraints and drivers are not evaluated.
"""

import bpy
import numpy as np

SMPLX_JOINTS = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
    "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)  # fmt: skip
SMPLX_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
R_X90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


# ---------------------------------------------------------------- F-curves (Blender 4.4+ slotted actions, or legacy)


def action_fcurves(obj):
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return []
    act = ad.action
    try:
        from bpy_extras.anim_utils import action_get_channelbag_for_slot

        cb = action_get_channelbag_for_slot(act, ad.action_slot)
        return list(cb.fcurves) if cb is not None else []
    except ImportError:
        return list(act.fcurves)


def new_action_fcurves(obj, name):
    """A fresh action on ``obj``; returns a function (data_path, index) -> new F-curve."""
    act = bpy.data.actions.new(name)
    ad = obj.animation_data_create()
    ad.action = act
    try:
        from bpy_extras.anim_utils import action_ensure_channelbag_for_slot

        if ad.action_slot is None:
            ad.action_slot = act.slots.new(id_type="OBJECT", name=obj.name)
        cb = action_ensure_channelbag_for_slot(act, ad.action_slot)
        return lambda path, i, group: cb.fcurves.new(path, index=i, group_name=group)
    except ImportError:
        return lambda path, i, group: act.fcurves.new(path, index=i, action_group=group)


def set_keys(fc, frames, values):
    fc.keyframe_points.add(len(frames))
    co = np.empty(2 * len(frames), dtype=np.float32)
    co[0::2], co[1::2] = frames, values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", np.full(len(frames), 1, dtype=np.int32))  # LINEAR
    fc.update()


# ---------------------------------------------------------------- math


def quat_to_mat(q):
    """(..., 4) wxyz -> (..., 3, 3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)  # fmt: skip


def mat_to_quat(m):
    """(..., 3, 3) -> (..., 4) wxyz."""
    m = np.asarray(m, dtype=np.float64)
    t = np.trace(m, axis1=-2, axis2=-1)
    q = np.zeros((*m.shape[:-2], 4))
    c = np.stack([t, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], -1).argmax(-1)
    for k in range(4):
        s = c == k
        if not s.any():
            continue
        mm = m[s]
        if k == 0:
            r = np.sqrt(1 + np.trace(mm, axis1=-2, axis2=-1)) * 2
            q[s] = np.stack([0.25 * r, (mm[:, 2, 1] - mm[:, 1, 2]) / r, (mm[:, 0, 2] - mm[:, 2, 0]) / r, (mm[:, 1, 0] - mm[:, 0, 1]) / r], -1)
        elif k == 1:
            r = np.sqrt(1 + mm[:, 0, 0] - mm[:, 1, 1] - mm[:, 2, 2]) * 2
            q[s] = np.stack([(mm[:, 2, 1] - mm[:, 1, 2]) / r, 0.25 * r, (mm[:, 0, 1] + mm[:, 1, 0]) / r, (mm[:, 0, 2] + mm[:, 2, 0]) / r], -1)
        elif k == 2:
            r = np.sqrt(1 + mm[:, 1, 1] - mm[:, 0, 0] - mm[:, 2, 2]) * 2
            q[s] = np.stack([(mm[:, 0, 2] - mm[:, 2, 0]) / r, (mm[:, 0, 1] + mm[:, 1, 0]) / r, 0.25 * r, (mm[:, 1, 2] + mm[:, 2, 1]) / r], -1)
        else:
            r = np.sqrt(1 + mm[:, 2, 2] - mm[:, 0, 0] - mm[:, 1, 1]) * 2
            q[s] = np.stack([(mm[:, 1, 0] - mm[:, 0, 1]) / r, (mm[:, 0, 2] + mm[:, 2, 0]) / r, (mm[:, 1, 2] + mm[:, 2, 1]) / r, 0.25 * r], -1)
    return q


def rotvec_to_mat(v):
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    k = v / np.where(th < 1e-12, 1.0, th)
    K = np.zeros((*v.shape[:-1], 3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def _axis_mat(axis, a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        rows = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "Y":
        rows = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        rows = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.stack([np.stack(r, -1) for r in rows], -2)


def euler_to_mat(e, order):
    """Blender Euler (T, 3) with rotation_mode ``order`` ('XYZ' applies X first): R = R3 R2 R1."""
    idx = {"X": 0, "Y": 1, "Z": 2}
    m = _axis_mat(order[0], e[:, idx[order[0]]])
    m = _axis_mat(order[1], e[:, idx[order[1]]]) @ m
    return _axis_mat(order[2], e[:, idx[order[2]]]) @ m


def _rot_only(m):
    """Rotation part of (..., 3, 3) matrices with scale (normalized columns)."""
    return m / np.linalg.norm(m, axis=-2, keepdims=True).clip(min=1e-12)


# ---------------------------------------------------------------- sampling


def detect_rig(obj, joint_maps):
    """Name of the first rig in ``joint_maps`` (rig -> 22 bone names) whose bones the armature all has, else None."""
    names = set(obj.data.bones.keys())
    for rig, bones in joint_maps.items():
        if all(b in names for b in bones):
            return rig
    return None


def frame_range(obj, scene):
    """The clip's frames: the action's frame range, else the scene's."""
    act = obj.animation_data.action if obj.animation_data else None
    if act is not None:
        a, b = act.frame_range
        return round(a), round(b)
    return scene.frame_start, scene.frame_end


def sample(obj, bone_names, frames):
    """World rotations relative to rest G (T, J, 3, 3), joint positions (T, J, 3) and rest positions (J, 3) of the
    bones ``bone_names`` over ``frames`` (scene frame numbers)."""
    frames = np.asarray(frames, dtype=np.float64)
    T = len(frames)
    bones = obj.data.bones
    need, order = set(), []
    for n in bone_names:
        b = bones[n]
        while b is not None:
            need.add(b.name)
            b = b.parent

    def visit(b):
        if b.name in need:
            order.append(b)
        for c in b.children:
            visit(c)

    for b in bones:
        if b.parent is None:
            visit(b)
    curves = {}
    for fc in action_fcurves(obj):
        curves[(fc.data_path, fc.array_index)] = fc

    def channel(pb, prop, n, current):
        path = f'pose.bones["{pb.name}"].{prop}'
        out = np.empty((T, n))
        for i in range(n):
            fc = curves.get((path, i))
            out[:, i] = [fc.evaluate(f) for f in frames] if fc is not None and not fc.mute else current[i]
        return out

    world = np.array(obj.matrix_world, dtype=np.float64)
    pose = {}
    for b in order:
        pb = obj.pose.bones[b.name]
        rest = np.array(b.matrix_local, dtype=np.float64)
        local_rest = np.linalg.inv(np.array(b.parent.matrix_local, dtype=np.float64)) @ rest if b.parent else rest
        loc = channel(pb, "location", 3, pb.location)
        if pb.rotation_mode == "QUATERNION":
            rot = quat_to_mat(channel(pb, "rotation_quaternion", 4, pb.rotation_quaternion))
        elif pb.rotation_mode == "AXIS_ANGLE":
            aa = channel(pb, "rotation_axis_angle", 4, pb.rotation_axis_angle)
            rot = rotvec_to_mat(aa[:, 1:] / np.linalg.norm(aa[:, 1:], axis=-1, keepdims=True).clip(min=1e-12) * aa[:, :1])
        else:
            rot = euler_to_mat(channel(pb, "rotation_euler", 3, pb.rotation_euler), pb.rotation_mode)
        scl = channel(pb, "scale", 3, pb.scale)
        basis = np.zeros((T, 4, 4))
        basis[:, :3, :3] = rot * scl[:, None, :]
        basis[:, :3, 3] = loc
        basis[:, 3, 3] = 1.0
        parent = pose[b.parent.name] if b.parent else np.broadcast_to(np.eye(4), (T, 4, 4))
        pose[b.name] = parent @ local_rest @ basis
    G, P, rest_p = np.zeros((T, len(bone_names), 3, 3)), np.zeros((T, len(bone_names), 3)), np.zeros((len(bone_names), 3))
    for j, n in enumerate(bone_names):
        W = world @ pose[n]
        Wr = world @ np.array(bones[n].matrix_local, dtype=np.float64)
        G[:, j] = _rot_only(W[:, :3, :3]) @ _rot_only(Wr[:3, :3]).T
        P[:, j] = W[:, :3, 3]
        rest_p[j] = Wr[:3, 3]
    return G, P, rest_p


# ---------------------------------------------------------------- AMASS (SMPL-X) importer


def _smplx_model(model_dir, gender):
    import os

    g = gender.lower() if gender.lower() in ("male", "female") else "neutral"
    for p in (os.path.join(model_dir, f"SMPLX_{g.upper()}.npz"), os.path.join(model_dir, "smplx", f"SMPLX_{g.upper()}.npz")):
        if os.path.exists(p):
            return np.load(p, allow_pickle=True)
    raise FileNotFoundError(f"SMPLX_{g.upper()}.npz not found in {model_dir}")


def import_amass(context, path, model_dir, fps_out=0, with_mesh=True):
    """AMASS SMPL-X stage-II npz -> an armature of the 22 body joints (bone names = SMPL-X joint names, rest = the
    subject's T-pose, Z up as AMASS) with the clip keyed on every frame, plus the skinned body mesh (linear blend
    skinning of SMPLX_<gender>.npz; no pose correctives). ``fps_out`` 0: the clip's own rate."""
    import os

    d = np.load(path, allow_pickle=True)
    gender = str(d["gender"]) if "gender" in d else "neutral"
    fps = float(np.asarray(d["mocap_frame_rate"] if "mocap_frame_rate" in d else d["mocap_framerate"]).item())
    if "pose_body" in d:
        pose = np.concatenate([d["root_orient"][:, None], d["pose_body"].reshape(len(d["trans"]), -1, 3)[:, :21]], 1)
    else:
        pose = d["poses"].reshape(len(d["trans"]), -1, 3)[:, :22]
    trans = np.asarray(d["trans"], dtype=np.float64)
    step = max(1, round(fps / fps_out)) if fps_out else 1
    pose, trans, fps = pose[::step].astype(np.float64), trans[::step], fps / step
    m = _smplx_model(model_dir, gender)
    betas = np.asarray(d["betas"], dtype=np.float64).reshape(-1)
    sd = np.asarray(m["shapedirs"], dtype=np.float64)
    nb = min(len(betas), sd.shape[-1])
    v = np.asarray(m["v_template"], dtype=np.float64) + sd[..., :nb] @ betas[:nb]
    Jr = np.asarray(m["J_regressor"], dtype=np.float64)
    J = Jr[:22] @ v  # body frame, Y up
    name = os.path.basename(path).removesuffix(".npz")
    # armature: rest = T-pose standing in the Z-up world (R_x(90) of the body frame); every bone's rest frame is the
    # world frame (head at the joint, pointing +Y... tails toward the child joint would roll the frames)
    arm = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, arm)
    context.collection.objects.link(obj)
    context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    Jw = J @ R_X90.T
    ebs = []
    for i, n in enumerate(SMPLX_JOINTS):
        eb = arm.edit_bones.new(n)
        eb.head = Jw[i]
        eb.tail = Jw[i] + np.array([0.0, 0.0, 0.06])
        eb.roll = 0.0
        if SMPLX_PARENTS[i] >= 0:
            eb.parent = ebs[SMPLX_PARENTS[i]]
        ebs.append(eb)
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    B = {b.name: np.array(b.matrix_local)[:3, :3] for b in arm.bones}  # rest rotation of each bone (world, armature at identity)
    # SMPL-X globals in the Z-up world -> G (relative to the T-pose) -> pose basis B^T (G_parent^T G) B
    T = len(pose)
    Rl = rotvec_to_mat(pose)
    Rg = np.zeros_like(Rl)
    for i in range(22):
        Rg[:, i] = Rl[:, i] if SMPLX_PARENTS[i] < 0 else Rg[:, SMPLX_PARENTS[i]] @ Rl[:, i]
    G = Rg @ R_X90.T
    frames = np.arange(1, T + 1, dtype=np.float64)
    new_fc = new_action_fcurves(obj, name)
    for i, n in enumerate(SMPLX_JOINTS):
        p = SMPLX_PARENTS[i]
        rel = G[:, i] if p < 0 else np.swapaxes(G[:, p], -1, -2) @ G[:, i]
        basis = B[n].T @ rel @ B[n]
        q = mat_to_quat(basis)
        q *= np.where(q[:, :1] < 0, -1.0, 1.0)
        for k in range(1, len(q)):  # continuous sign for interpolation
            if (q[k] * q[k - 1]).sum() < 0:
                q[k] = -q[k]
        for c in range(4):
            set_keys(new_fc(f'pose.bones["{n}"].rotation_quaternion', c, n), frames, q[:, c])
        if p < 0:
            loc = (J[0] + trans) - Jw[0]  # pelvis world position (AMASS: J_0 + trans) relative to its rest head
            loc = loc @ B[n]  # in the bone's rest frame
            for c in range(3):
                set_keys(new_fc(f'pose.bones["{n}"].location', c, n), frames, loc[:, c])
    sc = context.scene
    sc.render.fps, sc.render.fps_base = round(fps), round(fps) / fps
    sc.frame_start, sc.frame_end = 1, T
    obj["blinkreactor_clip"] = name
    if with_mesh:
        _smplx_mesh(context, obj, m, v, name)
    return obj


def _smplx_mesh(context, arm_obj, m, v, name):
    """The body mesh skinned to the 22 joints (finger / jaw / eye weights folded into the wrist / head)."""
    W = np.asarray(m["weights"], dtype=np.float64)  # (V, 55)
    fold = list(range(22)) + [15, 15, 15] + [20] * 15 + [21] * 15
    W22 = np.zeros((len(W), 22))
    for j, t in enumerate(fold[: W.shape[1]]):
        W22[:, t] += W[:, j]
    me = bpy.data.meshes.new(name + "_body")
    me.from_pydata((v @ R_X90.T).tolist(), [], np.asarray(m["f"], dtype=np.int64).tolist())
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name + "_body", me)
    context.collection.objects.link(ob)
    ob.parent = arm_obj
    for j, n in enumerate(SMPLX_JOINTS):
        vg = ob.vertex_groups.new(name=n)
        idx = np.nonzero(W22[:, j] > 1e-4)[0]
        for w in np.unique(np.round(W22[idx, j], 3)):
            sel = idx[np.round(W22[idx, j], 3) == w]
            vg.add(sel.tolist(), float(w), "REPLACE")
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    mat = bpy.data.materials.new(name + "_skin")
    mat.diffuse_color = (0.8, 0.8, 0.8, 1.0)
    me.materials.append(mat)
    return ob

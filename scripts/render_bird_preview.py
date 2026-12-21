"""
Fast CPU-Only Studio Renderer for Skinned 3D Creature Animation & Rig Overlay (`scripts/render_bird_preview.py`).

Evaluates Linear Blend Skinning (LBS) straight from the exported `.gltf` / `.glb` scene
hierarchy (exact same node transforms, inverseBindMatrices, UVs, and embedded PNG texture
that Blender/Unity/UE5 import!), renders crisp studio-shaded textured triangles using a
sorted painter's-algorithm Z-buffer + subtle ground grid + glowing cyan X-ray bone overlay,
and stitches **side-by-side source MP4 | 3D animated bird + armature MP4** videos at ~30 FPS
even on legacy CPUs with zero OpenGL/GPU.
"""

from __future__ import annotations

import base64
import io
import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def _trs_mat(t: np.ndarray, q_xyzw: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = _quat_xyzw_to_mat(q_xyzw)
    m[:3, 3] = t
    return m


def _load_gltf_or_glb(path: Path) -> Tuple[Dict[str, Any], bytes, Optional[np.ndarray]]:
    raw = path.read_bytes()
    if path.suffix.lower() == ".glb" and raw[:4] == b"glTF":
        j_len, j_type = struct.unpack_from("<II", raw, 12)
        doc = json.loads(raw[20:20 + j_len].decode("utf-8").strip())
        b_off = 20 + j_len
        b_len, b_type = struct.unpack_from("<II", raw, b_off)
        blob = raw[b_off + 8:b_off + 8 + b_len]
    else:
        doc = json.loads(raw.decode("utf-8"))
        uri = doc["buffers"][0]["uri"]
        blob = base64.b64decode(uri.split(",", 1)[1])

    tex_rgb = None
    if doc.get("images"):
        img_def = doc["images"][0]
        if "bufferView" in img_def:
            bv = doc["bufferViews"][img_def["bufferView"]]
            ib = blob[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]]
            tex_rgb = np.array(Image.open(io.BytesIO(ib)).convert("RGB"), dtype=np.uint8)
        elif "uri" in img_def:
            tp = path.parent / img_def["uri"]
            if tp.exists():
                tex_rgb = np.array(Image.open(tp).convert("RGB"), dtype=np.uint8)
    return doc, blob, tex_rgb


def _read_accessor(doc: Dict[str, Any], blob: bytes, idx: int) -> np.ndarray:
    acc = doc["accessors"][idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    dims = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    arr = np.frombuffer(blob, dtype=ctype, count=count * dims, offset=off).copy()
    if dims > 1:
        arr = arr.reshape(count, dims)
    return arr


def _project_pts(pts: np.ndarray, eye: np.ndarray, target: np.ndarray, w: int, h: int, fov_deg: float = 36.0) -> Tuple[np.ndarray, np.ndarray]:
    fwd = target - eye
    fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    up0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up0)
    right = right / max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    rel = pts - eye
    x_c = rel @ right
    y_c = rel @ up
    z_c = rel @ fwd
    f_len = 0.5 * h / math.tan(math.radians(fov_deg * 0.5))
    z_safe = np.maximum(z_c, 0.05)
    px = (0.5 * w + (x_c / z_safe) * f_len).astype(np.float32)
    py = (0.5 * h - (y_c / z_safe) * f_len).astype(np.float32)
    return np.column_stack([px, py]), z_c


def _draw_scene_frame(
    v_posed: np.ndarray,
    faces: np.ndarray,
    face_rgb: np.ndarray,
    joint_pos: np.ndarray,
    bone_pairs: List[Tuple[int, int]],
    eye: np.ndarray,
    target: np.ndarray,
    w: int,
    h: int,
    fov_deg: float = 36.0,
    draw_rig: bool = True,
    bg_rgb: Tuple[int, int, int] = (28, 32, 40),
) -> np.ndarray:
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = (bg_rgb[2], bg_rgb[1], bg_rgb[0])  # BGR for cv2

    # Ground grid at y=0
    grid_ext = max(0.6, float(np.ptp(v_posed[:, 0]) + np.ptp(v_posed[:, 2])) * 1.4)
    step = grid_ext / 6.0
    g_pts = []
    for k in range(-3, 4):
        c = k * step
        g_pts.append(([c, 0.0, -3 * step], [c, 0.0, 3 * step]))
        g_pts.append(([-3 * step, 0.0, c], [3 * step, 0.0, c]))
    flat_g = np.array([p for pair in g_pts for p in pair], dtype=np.float32)
    flat_g[:, 0] += target[0]
    flat_g[:, 2] += target[2]
    gp2, gz = _project_pts(flat_g, eye, target, w, h, fov_deg)
    for i in range(0, len(gp2), 2):
        if gz[i] > 0.05 and gz[i + 1] > 0.05:
            cv2.line(canvas, (int(gp2[i, 0]), int(gp2[i, 1])), (int(gp2[i + 1, 0]), int(gp2[i + 1, 1])), (62, 68, 78), 1, cv2.LINE_AA)

    # Project vertices & compute Lambertian + hemisphere studio shading
    p2, pz = _project_pts(v_posed, eye, target, w, h, fov_deg)
    v0 = v_posed[faces[:, 0]]
    v1 = v_posed[faces[:, 1]]
    v2 = v_posed[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fl[fl < 1e-8] = 1.0
    fn = fn / fl

    key_dir = np.array([0.55, 0.72, 0.42], dtype=np.float32)
    key_dir /= float(np.linalg.norm(key_dir))
    rim_dir = np.array([-0.65, 0.35, -0.65], dtype=np.float32)
    rim_dir /= float(np.linalg.norm(rim_dir))
    diff_k = np.maximum(0.0, fn @ key_dir)
    diff_r = np.maximum(0.0, fn @ rim_dir) * 0.35
    hemi = 0.28 + 0.14 * fn[:, 1]
    light = np.clip(hemi + 0.72 * diff_k + diff_r, 0.20, 1.18)[:, None]
    shaded_rgb = np.clip(face_rgb * light, 0, 255).astype(np.uint8)

    # Back-to-front painter's depth sort
    f_depth = (pz[faces[:, 0]] + pz[faces[:, 1]] + pz[faces[:, 2]]) / 3.0
    order = np.argsort(-f_depth)
    view_dir = target - eye
    view_dir /= max(1e-6, float(np.linalg.norm(view_dir)))

    for fi in order:
        if f_depth[fi] <= 0.05:
            continue
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        tri = np.array([[p2[i0, 0], p2[i0, 1]], [p2[i1, 0], p2[i1, 1]], [p2[i2, 0], p2[i2, 1]]], dtype=np.int32)
        c_rgb = shaded_rgb[fi]
        bgr = (int(c_rgb[2]), int(c_rgb[1]), int(c_rgb[0]))
        cv2.fillConvexPoly(canvas, tri, bgr, lineType=cv2.LINE_AA)
        # Subtle edge outline for crisp low-poly readability
        ec = (max(0, bgr[0] - 24), max(0, bgr[1] - 24), max(0, bgr[2] - 24))
        cv2.polylines(canvas, [tri], True, ec, 1, cv2.LINE_AA)

    if draw_rig:
        jp2, jz = _project_pts(joint_pos, eye, target, w, h, fov_deg)
        overlay = canvas.copy()
        for pi, ci in bone_pairs:
            if jz[pi] > 0.05 and jz[ci] > 0.05:
                a = (int(jp2[pi, 0]), int(jp2[pi, 1]))
                b = (int(jp2[ci, 0]), int(jp2[ci, 1]))
                cv2.line(overlay, a, b, (255, 225, 60), 3, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
        for ji in range(len(jp2)):
            if jz[ji] > 0.05:
                cv2.circle(canvas, (int(jp2[ji, 0]), int(jp2[ji, 1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(jp2[ji, 0]), int(jp2[ji, 1])), 4, (220, 140, 20), 1, cv2.LINE_AA)

    return canvas


def render_gltf_animation_preview(
    asset_path: Path,
    src_video: Optional[Path],
    out_mp4: Optional[Path],
    sheet_png: Path,
    label: str = "bird",
    tw: int = 480,
    th: int = 360,
    max_frames: int = 60,
) -> Dict[str, Any]:
    """Renders textured animated 3D frames + side-by-side MP4 & hero multi-view sheet from `.glb`/`.gltf`."""
    doc, blob, tex_rgb = _load_gltf_or_glb(asset_path)
    nodes = doc["nodes"]
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    pos_rest = _read_accessor(doc, blob, attrs["POSITION"])
    j_idx = _read_accessor(doc, blob, attrs["JOINTS_0"]).astype(np.int32)
    j_wts = _read_accessor(doc, blob, attrs["WEIGHTS_0"]).astype(np.float32)
    faces = _read_accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int32)

    # Sample diffuse color per face from PNG atlas UV centroid
    if tex_rgb is not None and "TEXCOORD_0" in attrs:
        uvs = _read_accessor(doc, blob, attrs["TEXCOORD_0"])
        f_uv = (uvs[faces[:, 0]] + uvs[faces[:, 1]] + uvs[faces[:, 2]]) / 3.0
        th_i, tw_i = tex_rgb.shape[:2]
        uu = np.clip(np.mod(f_uv[:, 0], 1.0) * (tw_i - 1), 0, tw_i - 1).astype(np.int32)
        vv = np.clip(np.mod(f_uv[:, 1], 1.0) * (th_i - 1), 0, th_i - 1).astype(np.int32)
        face_rgb = tex_rgb[vv, uu].astype(np.float32)
    else:
        face_rgb = np.full((len(faces), 3), [215, 200, 175], dtype=np.float32)

    skin = doc["skins"][0]
    joint_nodes: List[int] = skin["joints"]
    n_j = len(joint_nodes)
    ibms = _read_accessor(doc, blob, skin["inverseBindMatrices"]).reshape(n_j, 4, 4)
    # glTF stores MAT4 column-major => transpose to row-major numpy 4x4
    ibms = np.transpose(ibms, (0, 2, 1)).astype(np.float32)

    # Build parent lookup & bone edges
    parent_of: Dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni
    node_to_j = {ni: ji for ji, ni in enumerate(joint_nodes)}
    bone_pairs: List[Tuple[int, int]] = []
    for ji, ni in enumerate(joint_nodes):
        p = parent_of.get(ni)
        if p is not None and p in node_to_j:
            bone_pairs.append((node_to_j[p], ji))

    # Extract animation keyframes
    anim = doc["animations"][0]
    samplers = anim["samplers"]
    n_frames = _read_accessor(doc, blob, samplers[0]["input"]).shape[0]
    n_eval = min(n_frames, max_frames)
    trans_tracks: Dict[int, np.ndarray] = {}
    rot_tracks: Dict[int, np.ndarray] = {}
    for ch in anim["channels"]:
        s = samplers[ch["sampler"]]
        data = _read_accessor(doc, blob, s["output"])
        t_node = ch["target"]["node"]
        if ch["target"]["path"] == "translation":
            trans_tracks[t_node] = data
        elif ch["target"]["path"] == "rotation":
            rot_tracks[t_node] = data

    def _eval_frame(t_i: int) -> Tuple[np.ndarray, np.ndarray]:
        world_mats: Dict[int, np.ndarray] = {}

        def _get_world(ni: int) -> np.ndarray:
            if ni in world_mats:
                return world_mats[ni]
            nd = nodes[ni]
            t_v = trans_tracks[ni][t_i] if ni in trans_tracks else np.array(nd.get("translation", [0, 0, 0]), dtype=np.float32)
            q_v = rot_tracks[ni][t_i] if ni in rot_tracks else np.array(nd.get("rotation", [0, 0, 0, 1]), dtype=np.float32)
            loc = _trs_mat(t_v, q_v)
            p = parent_of.get(ni)
            wm = (_get_world(p) @ loc) if p is not None else loc
            world_mats[ni] = wm
            return wm

        j_mats = np.zeros((n_j, 4, 4), dtype=np.float32)
        j_pos = np.zeros((n_j, 3), dtype=np.float32)
        for ji, ni in enumerate(joint_nodes):
            wm = _get_world(ni)
            j_mats[ji] = wm @ ibms[ji]
            j_pos[ji] = wm[:3, 3]

        # Vectorized Linear Blend Skinning (LBS)
        V = len(pos_rest)
        homo = np.hstack([pos_rest, np.ones((V, 1), dtype=np.float32)])
        v_out = np.zeros((V, 3), dtype=np.float32)
        for k in range(4):
            w_k = j_wts[:, k:k + 1]
            m_k = j_mats[j_idx[:, k]]  # (V, 4, 4)
            p_k = np.einsum("vij,vj->vi", m_k[:, :3, :], homo)
            v_out += w_k * p_k
        return v_out, j_pos

    # Auto-frame camera from frame 0 bounds
    v0, jp0 = _eval_frame(0)
    mn, mx = v0.min(axis=0), v0.max(axis=0)
    center = 0.5 * (mn + mx)
    diag = max(0.35, float(np.linalg.norm(mx - mn)))
    dist = diag * 1.95
    # Facing +Z -> 3/4 front-right camera
    eye_3q = center + np.array([dist * 0.72, dist * 0.30, dist * 0.68], dtype=np.float32)
    eye_side = center + np.array([dist * 1.05, dist * 0.08, 0.0], dtype=np.float32)
    eye_front = center + np.array([0.0, dist * 0.14, dist * 1.05], dtype=np.float32)

    src_frames: List[np.ndarray] = []
    if src_video and src_video.exists():
        cap = cv2.VideoCapture(str(src_video))
        while len(src_frames) < n_eval:
            ok, fr = cap.read()
            if not ok:
                break
            src_frames.append(fr)
        cap.release()

    vw = None
    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (tw * 2, th))

    rendered_pairs: List[np.ndarray] = []
    for t_i in range(n_eval):
        vp, jp = _eval_frame(t_i)
        right = _draw_scene_frame(vp, faces, face_rgb, jp, bone_pairs, eye_3q, center, tw, th, draw_rig=True)
        if src_frames:
            si = min(len(src_frames) - 1, t_i)
            left = cv2.resize(src_frames[si], (tw, th))
            cv2.putText(left, f"SOURCE: {label} f{si + 1}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
        else:
            left = _draw_scene_frame(vp, faces, face_rgb, jp, bone_pairs, eye_side, center, tw, th, draw_rig=False)
            cv2.putText(left, f"SIDE CLEAN MESH ({label})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 120), 2)
        cv2.putText(right, f"IRIS AVIAN RIG+MESH f{t_i + 1}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 180), 2)
        pair = np.hstack([left, right])
        if vw is not None:
            vw.write(pair)
        rendered_pairs.append(pair)
    if vw is not None:
        vw.release()

    # Build EARLY / MIDDLE / LATE + HERO SIDE/3Q/FRONT contact sheet
    sheet_rows = [rendered_pairs[0], rendered_pairs[len(rendered_pairs) // 2], rendered_pairs[-1]] if rendered_pairs else []
    vm, jpm = _eval_frame(n_eval // 2)
    h_side = _draw_scene_frame(vm, faces, face_rgb, jpm, bone_pairs, eye_side, center, tw, th, draw_rig=True)
    h_3q = _draw_scene_frame(vm, faces, face_rgb, jpm, bone_pairs, eye_3q, center, tw, th, draw_rig=False)
    cv2.putText(h_side, "HERO SIDE PROFILE + ARMATURE", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    cv2.putText(h_3q, "HERO 3/4 CLEAN MESH + TEXTURE", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 180), 2)
    sheet_rows.append(np.hstack([h_side, h_3q]))
    sheet = np.vstack(sheet_rows)
    sheet_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sheet_png), sheet)

    return {
        "ok": sheet_png.exists() and (out_mp4 is None or (out_mp4.exists() and out_mp4.stat().st_size > 1000)),
        "frames_rendered": n_eval,
        "side_by_side_mp4": str(out_mp4) if out_mp4 else None,
        "contact_sheet_png": str(sheet_png),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("asset", help="Path to .glb or .gltf")
    ap.add_argument("--video", default=None)
    ap.add_argument("--out-mp4", default=None)
    ap.add_argument("--out-sheet", required=True)
    ap.add_argument("--label", default="bird")
    args = ap.parse_args()
    info = render_gltf_animation_preview(
        Path(args.asset),
        Path(args.video) if args.video else None,
        Path(args.out_mp4) if args.out_mp4 else None,
        Path(args.out_sheet),
        label=args.label,
    )
    print(json.dumps(info, indent=2))

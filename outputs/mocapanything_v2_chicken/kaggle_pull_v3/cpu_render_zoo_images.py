
import os, sys, glob, math, shutil
from pathlib import Path
import numpy as np
import cv2
import trimesh

repo_dir = Path("/kaggle/working/MocapAnything")
sys.path.insert(0, str(repo_dir))
from utils.mesh import BVH, extract_mesh_from_bvh
from utils.common import get_diameter

zoo_root = repo_dir / "zoo"
char_dir = zoo_root / "characters_face_zplus" / "IrisChicken"
bvh_files = sorted(glob.glob(str(zoo_root / "bvh" / "*" / "*.bvh")))
print(f"CPU rendering {len(bvh_files)} BVH views into zoo/image/ ...", flush=True)

skin_path = char_dir / "skinning_weights.npy"
if not skin_path.exists():
    skin_path = char_dir / "skin_weights.npy"
base_obj = char_dir / "base_mesh.obj"
base_tm = trimesh.load(str(base_obj), force="mesh", process=False)
faces = np.asarray(base_tm.faces, dtype=np.int32)

# Check if diffuse PNG texture exists next to base_mesh.obj
tex_rgb = None
uvs = getattr(base_tm.visual, "uv", None)
for cand in sorted(char_dir.glob("*.png")):
    img = cv2.imread(str(cand))
    if img is not None:
        tex_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"Using texture {cand.name} {tex_rgb.shape}", flush=True)
        break
if tex_rgb is not None and uvs is not None and len(uvs) == len(base_tm.vertices):
    f_uv = (uvs[faces[:, 0]] + uvs[faces[:, 1]] + uvs[faces[:, 2]]) / 3.0
    th_i, tw_i = tex_rgb.shape[:2]
    uu = np.clip(np.mod(f_uv[:, 0], 1.0) * (tw_i - 1), 0, tw_i - 1).astype(np.int32)
    vv = np.clip((1.0 - np.mod(f_uv[:, 1], 1.0)) * (th_i - 1), 0, th_i - 1).astype(np.int32)
    face_rgb = tex_rgb[vv, uu].astype(np.float32)
else:
    face_rgb = np.full((len(faces), 3), [196, 154, 110], dtype=np.float32)

def render_frame(verts, faces, face_rgb, size=512):
    # Camera placed at negative Z looking toward +Z (matches render_bvh_videos_fast.py!)
    mn, mx = verts.min(axis=0), verts.max(axis=0)
    center = 0.5 * (mn + mx)
    span = max(0.3, float(np.linalg.norm(mx - mn)))
    eye = center + np.array([0.0, span * 0.12, -span * 2.1], dtype=np.float32)
    fwd = center - eye
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    up0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up0)
    right /= max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    rel = verts - eye
    xc, yc, zc = rel @ right, rel @ up, rel @ fwd
    f_len = 0.5 * size / math.tan(math.radians(36.0 * 0.5))
    zs = np.maximum(zc, 0.05)
    px = (0.5 * size + (xc / zs) * f_len).astype(np.float32)
    py = (0.5 * size - (yc / zs) * f_len).astype(np.float32)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fl[fl < 1e-8] = 1.0
    fn /= fl
    key = np.array([0.45, 0.65, -0.60], dtype=np.float32); key /= np.linalg.norm(key)
    diff = np.clip(0.38 + 0.72 * np.maximum(0.0, fn @ key), 0.25, 1.15)[:, None]
    srgb = np.clip(face_rgb * diff, 0, 255).astype(np.uint8)
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    depths = (zc[faces[:, 0]] + zc[faces[:, 1]] + zc[faces[:, 2]]) / 3.0
    for fi in np.argsort(-depths):
        if depths[fi] <= 0.05:
            continue
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        tri = np.array([[px[i0], py[i0]], [px[i1], py[i1]], [px[i2], py[i2]]], dtype=np.int32)
        c = srgb[fi]
        cv2.fillConvexPoly(canvas, tri, (int(c[2]), int(c[1]), int(c[0])), lineType=cv2.LINE_AA)
    return canvas

for bp in bvh_files:
    bp_p = Path(bp)
    motion_name = bp_p.parent.name
    view = bp_p.stem
    anim, _, _ = BVH.load(bp)
    bl = np.linalg.norm(anim.offsets, axis=1)
    diam, _ = get_diameter(anim.parents, bl)
    scale = 1.0 / max(diam, 1e-4)
    tmp_mesh = Path("/tmp/ma_mesh_seq") / motion_name / view
    if tmp_mesh.exists():
        shutil.rmtree(tmp_mesh)
    tmp_mesh.mkdir(parents=True, exist_ok=True)
    extract_mesh_from_bvh(
        bp, str(base_obj), str(tmp_mesh), str(skin_path),
        unicube=False, vis_skeleton=False, return_root_pos=True,
        mesh_format="obj", scale=scale, mesh_scale=1.0, azim=0.0,
    )
    img_dir = zoo_root / "image" / motion_name / view
    img_dir.mkdir(parents=True, exist_ok=True)
    objs = sorted(tmp_mesh.glob("*.obj"))
    # Keep first 16 frames per yaw view (plenty for DINOv2 reference embeddings, super fast!)
    for idx, op in enumerate(objs[:16]):
        tm = trimesh.load(str(op), force="mesh", process=False)
        fr = render_frame(np.asarray(tm.vertices, dtype=np.float32), faces if len(tm.faces) == len(faces) else np.asarray(tm.faces, dtype=np.int32), face_rgb)
        cv2.imwrite(str(img_dir / f"{idx:06d}.png"), fr)
    shutil.rmtree(tmp_mesh, ignore_errors=True)
    print(f"  rendered {motion_name}/{view}: {min(len(objs), 16)} PNGs", flush=True)

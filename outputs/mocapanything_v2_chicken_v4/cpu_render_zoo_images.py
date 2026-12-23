
import sys, glob, math, shutil
from pathlib import Path
import numpy as np, cv2, trimesh
repo_dir = Path("/kaggle/working/MocapAnything")
sys.path.insert(0, str(repo_dir))
from utils.mesh import BVH, extract_mesh_from_bvh
from utils.common import get_diameter
zoo_root = repo_dir / "zoo"
char_dir = zoo_root / "characters_face_zplus" / "IrisChicken"
skin_path = char_dir / "skinning_weights.npy"
base_obj = char_dir / "base_mesh.obj"
base_tm = trimesh.load(str(base_obj), force="mesh", process=False)
faces = np.asarray(base_tm.faces, dtype=np.int32)
face_rgb = np.full((len(faces), 3), [196, 154, 110], dtype=np.float32)
for bp in sorted(glob.glob(str(zoo_root / "bvh" / "*" / "*.bvh"))):
    bp_p = Path(bp); motion_name, view = bp_p.parent.name, bp_p.stem
    anim, _, _ = BVH.load(bp)
    diam, _ = get_diameter(anim.parents, np.linalg.norm(anim.offsets, axis=1))
    tmp_m = Path("/tmp/ma_m4") / motion_name / view
    if tmp_m.exists(): shutil.rmtree(tmp_m)
    tmp_m.mkdir(parents=True, exist_ok=True)
    extract_mesh_from_bvh(bp, str(base_obj), str(tmp_m), str(skin_path), unicube=False, vis_skeleton=False, return_root_pos=True, mesh_format="obj", scale=1.0/max(diam,1e-4), mesh_scale=1.0, azim=0.0)
    img_dir = zoo_root / "image" / motion_name / view
    img_dir.mkdir(parents=True, exist_ok=True)
    for idx, op in enumerate(sorted(tmp_m.glob("*.obj"))[:12]):
        tm = trimesh.load(str(op), force="mesh", process=False)
        v = np.asarray(tm.vertices, dtype=np.float32)
        f = faces if len(tm.faces) == len(faces) else np.asarray(tm.faces, dtype=np.int32)
        mn, mx = v.min(0), v.max(0); ctr = 0.5*(mn+mx); span = max(0.3, float(np.linalg.norm(mx-mn)))
        eye = ctr + np.array([0.0, span*0.12, -span*2.1], dtype=np.float32)
        fwd = (ctr-eye); fwd /= max(1e-6, float(np.linalg.norm(fwd)))
        right = np.cross(fwd, np.array([0,1,0],dtype=np.float32)); right /= max(1e-6, float(np.linalg.norm(right)))
        up = np.cross(right, fwd); rel = v - eye
        xc, yc, zc = rel@right, rel@up, rel@fwd
        fl = 0.5*512/math.tan(math.radians(18.0)); zs = np.maximum(zc, 0.05)
        px, py = (256+(xc/zs)*fl).astype(np.float32), (256-(yc/zs)*fl).astype(np.float32)
        canvas = np.full((512,512,3), 255, dtype=np.uint8)
        depths = (zc[f[:,0]]+zc[f[:,1]]+zc[f[:,2]])/3.0
        v0,v1,v2 = v[f[:,0]], v[f[:,1]], v[f[:,2]]
        fn = np.cross(v1-v0, v2-v0); fn /= np.maximum(np.linalg.norm(fn,axis=1,keepdims=True), 1e-8)
        key = np.array([0.45,0.65,-0.60],dtype=np.float32); key /= np.linalg.norm(key)
        diff = np.clip(0.38+0.72*np.maximum(0.0, fn@key), 0.25, 1.15)[:,None]
        srgb = np.clip(face_rgb*diff, 0, 255).astype(np.uint8)
        for fi in np.argsort(-depths):
            if depths[fi] <= 0.05: continue
            i0,i1,i2 = int(f[fi,0]),int(f[fi,1]),int(f[fi,2])
            tri = np.array([[px[i0],py[i0]],[px[i1],py[i1]],[px[i2],py[i2]]],dtype=np.int32)
            c = srgb[fi]; cv2.fillConvexPoly(canvas, tri, (int(c[2]),int(c[1]),int(c[0])), lineType=cv2.LINE_AA)
        cv2.imwrite(str(img_dir / f"{idx:06d}.png"), canvas)
    shutil.rmtree(tmp_m, ignore_errors=True)
print("CPU_RENDER_DONE", flush=True)

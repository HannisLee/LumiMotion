"""Blender 后台 CPU 计算训练可观测性。逐测试像素追踪同一三角形的重心坐标。"""

import json
import sys
from pathlib import Path
import bpy
from mathutils.bvhtree import BVHTree
import numpy as np


out, raw, train = map(Path, sys.argv[sys.argv.index("--") + 1 :])
cams = json.loads((raw / "camera.json").read_text())["frames"]
lights = json.loads((raw / "lights.json").read_text())
ids = [int(f["source_frame"]) for f in json.loads(train.read_text())["frames"]]
assert len(ids) == 117 and all(i % 10 for i in ids)
scene = bpy.context.scene
objects = sorted(
    (o for o in scene.objects if o.type == "MESH" and not o.hide_render), key=lambda o: o.name
)
triangles = None
sizes = None


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def mesh(i):
    global triangles, sizes
    scene.frame_set(i)
    deps = bpy.context.evaluated_depsgraph_get()
    pts, norms, faces = [], [], []
    offset = 0
    for obj in objects:
        ob = obj.evaluated_get(deps)
        geo = ob.to_mesh()
        mat = np.asarray(ob.matrix_world)
        v = np.empty((len(geo.vertices), 3), np.float32)
        n = np.empty_like(v)
        geo.vertices.foreach_get("co", v.ravel())
        geo.vertices.foreach_get("normal", n.ravel())
        pts.append(v @ mat[:3, :3].T + mat[:3, 3])
        norms.append(unit(n @ np.linalg.inv(mat[:3, :3])))
        if triangles is None:
            geo.calc_loop_triangles()
            f = np.empty((len(geo.loop_triangles), 3), np.int32)
            geo.loop_triangles.foreach_get("vertices", f.ravel())
            faces.append(f + offset)
        offset += len(v)
        ob.to_mesh_clear()
    if triangles is None:
        triangles = np.concatenate(faces)
        sizes = list(map(len, pts))
    assert sizes == list(map(len, pts))
    v, n = np.concatenate(pts), np.concatenate(norms)
    return v, n, BVHTree.FromPolygons(v.tolist(), triangles.tolist(), all_triangles=True)


def camera(i):
    meta = cams[f"{i:04d}"]
    return np.asarray(meta["extrinsics"]["camera_to_world"]), meta["intrinsics"]


mapped, weights, indices = [], [], []
for i in range(10, 151, 10):
    v, n, tree = mesh(i)
    with np.load(out / f"arrays/{i:04d}.npz") as data:
        y, x = np.where(data["foreground"])
    c, k = camera(i)
    rays = (
        np.stack(
            [
                ((x + 0.5) * 2 - k["cx"]) / k["fx"],
                -((y + 0.5) * 2 - k["cy"]) / k["fy"],
                -np.ones_like(x),
            ],
            1,
        )
        @ c[:3, :3].T
    )
    origin = c[:3, 3].tolist()
    hits = [
        (j, h[2], tuple(h[0]))
        for j, r in enumerate(rays.tolist())
        if (h := tree.ray_cast(origin, r))[2] is not None
    ]
    ix, t, p = zip(*hits)
    face = triangles[list(t)]
    a, b, d = v[face].transpose(1, 0, 2)
    normal = np.cross(b - a, d - a)

    def area(q, r, normal=normal):
        return (np.cross(q, r) * normal).sum(1) / np.maximum((normal * normal).sum(1), 1e-25)

    u, w = area(p - a, d - a), area(b - a, p - a)
    mapped.append(face)
    weights.append(np.stack([1 - u - w, u, w], 1))
    indices.append((i // 10 - 1) * 160000 + (400 * y + x)[list(ix)])
    print("映射", i, len(ix), len(x), flush=True)

face, weight, index = map(np.concatenate, (mapped, weights, indices))
seen = np.zeros(len(index), bool)
for step, i in enumerate(ids):
    v, n, tree = mesh(i)
    c, k = camera(i)
    sun = unit(np.array(lights[f"{i:04d}"]["light_dir_world"]))
    for start in range(0, len(face), 60000):
        j = np.arange(start, min(start + 60000, len(face)))
        j = j[~seen[j]]

        def interpolate(values, j=j):
            return np.einsum("ij,ijk->ik", weight[j], values[face[j]])

        point, normal = interpolate(v), unit(interpolate(n))
        delta = c[:3, 3] - point
        view = unit(delta)
        local = -delta @ c[:3, :3]
        z = -local[:, 2]
        x, y = local[:, 0] * k["fx"] + k["cx"] * z, -local[:, 1] * k["fy"] + k["cy"] * z
        good = ((normal * unit(view + sun)).sum(1) > np.cos(np.deg2rad(10))) & (
            (normal * view).sum(1) > 0
        )
        good &= (normal @ sun > 0) & (x >= 0) & (y >= 0) & (x < 800 * z) & (y < 800 * z)
        for h in np.flatnonzero(good):
            q = point[h] + normal[h] * 1e-4
            if (
                tree.ray_cast(q, sun)[2] is None
                and tree.ray_cast(q, view[h], np.linalg.norm(delta[h]))[2] is None
            ):
                seen[j[h]] = True
    if step % 10 == 0:
        print("训练视角", step + 1, int(seen.sum()), flush=True)
mask = np.zeros(15 * 160000, bool)
mask[index[seen]] = True
np.save(out / "solar.npy", mask.reshape(15, 400, 400))

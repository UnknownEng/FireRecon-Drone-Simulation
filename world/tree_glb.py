"""Procedural low-poly trees, GPU-instanced (EXT_mesh_gpu_instancing) into one GLB.

glTF is Y-up; Cesium rotates it to Z-up, so an ENU point (e, n, u) is glTF (e, u, -n).
"""
from __future__ import annotations

import json
import math
import struct

import numpy as np


def _icosphere(sub=1):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(sub):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f)


def _cylinder(r0, r1, h, seg=7, y0=0.0):
    P, F = [], []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        P.append((r0 * math.cos(a), y0, r0 * math.sin(a)))
        P.append((r1 * math.cos(a), y0 + h, r1 * math.sin(a)))
    for i in range(seg):
        a, b, c, d = 2 * i, 2 * i + 1, (2 * i + 2) % (2 * seg), (2 * i + 3) % (2 * seg)
        F += [(a, c, b), (b, c, d)]
    if r1 == 0:
        pass
    return np.array(P, float), np.array(F)


class MeshBuilder:
    def __init__(self, rng):
        self.P, self.N, self.C, self.I = [], [], [], []
        self.rng = rng

    def add(self, P, F, color, smooth_center=None, jitter=0.12):
        base = len(self.P)
        P = np.asarray(P, float)
        if smooth_center is not None:
            nrm = P - smooth_center
        else:
            nrm = P * np.array([1, 0, 1]) + np.array([0, 0.25, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        for p, n in zip(P, nrm):
            k = 1 + self.rng.uniform(-jitter, jitter)
            shade = 0.75 + 0.25 * max(0.0, n[1])  # fake ambient occlusion: darker underside
            self.P.append(p)
            self.N.append(n)
            self.C.append([min(1, color[0] * k * shade), min(1, color[1] * k * shade), min(1, color[2] * k * shade), 1])
        self.I += [base + i for tri in F for i in tri]


def broadleaf(rng, leaf):
    mb = MeshBuilder(rng)
    P, F = _cylinder(0.22, 0.14, 3.2, 6)
    mb.add(P, F, (0.30, 0.22, 0.15), jitter=0.05)
    sv, sf = _icosphere(1)
    for cx, cy, cz, r in ((0, 5.2, 0, 2.7), (1.3, 4.6, 0.6, 1.9), (-1.2, 4.8, -0.5, 2.0), (0.3, 6.4, -0.4, 1.8),
                          (-0.4, 4.4, 1.3, 1.7)):
        pts = sv * r * np.array([1, 0.82, 1]) + np.array([cx, cy, cz])
        pts += rng.normal(0, 0.12 * r, pts.shape)
        mb.add(pts, sf, leaf, smooth_center=np.array([cx, cy - 0.3, cz]))
    return mb


def pine(rng, leaf):
    mb = MeshBuilder(rng)
    P, F = _cylinder(0.2, 0.08, 9.0, 6)
    mb.add(P, F, (0.32, 0.22, 0.14), jitter=0.05)
    for y0, r, h in ((3.0, 2.6, 3.6), (5.0, 2.1, 3.2), (6.9, 1.5, 2.9), (8.6, 0.9, 2.2)):
        P, F = _cylinder(r, 0.0, h, 9, y0)
        P[:, [0, 2]] += rng.normal(0, 0.15, (len(P), 2))
        mb.add(P, F, leaf, smooth_center=np.array([0, y0 - 1.2, 0]))
    return mb


def build_trees_glb(enu_pts: np.ndarray, seed=5) -> bytes:
    """enu_pts: (N,3) tree base positions in the local ENU frame (metres)."""
    rng = np.random.default_rng(seed)
    variants = [("broadleaf", broadleaf(rng, (0.20, 0.33, 0.13))),
                ("broadleaf", broadleaf(rng, (0.27, 0.36, 0.15))),
                ("pine", pine(rng, (0.13, 0.25, 0.12)))]
    kind = rng.choice(3, size=len(enu_pts), p=[0.42, 0.33, 0.25])

    blobs, views, accessors, meshes, nodes = [], [], [], [], []
    off = [0]

    def push(arr, comp, typ, target=None, minmax=False):
        data = np.ascontiguousarray(arr).tobytes()
        pad = (-len(data)) % 4
        bv = {"buffer": 0, "byteOffset": off[0], "byteLength": len(data)}
        if target:
            bv["target"] = target
        views.append(bv)
        blobs.append(data + b"\0" * pad)
        off[0] += len(data) + pad
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    for vi, (name, mb) in enumerate(variants):
        sel = np.nonzero(kind == vi)[0]
        if len(sel) == 0:
            continue
        P = np.array(mb.P, np.float32)
        prim = {"attributes": {"POSITION": push(P, 5126, "VEC3", 34962, True),
                               "NORMAL": push(np.array(mb.N, np.float32), 5126, "VEC3", 34962),
                               "COLOR_0": push(np.array(mb.C, np.float32), 5126, "VEC4", 34962)},
                "indices": push(np.array(mb.I, np.uint32), 5125, "SCALAR", 34963), "material": 0}
        meshes.append({"primitives": [prim]})
        e, n, u = enu_pts[sel, 0], enu_pts[sel, 1], enu_pts[sel, 2]
        tr = np.column_stack([e, u - 0.3, -n]).astype(np.float32)
        ang = rng.uniform(0, 2 * np.pi, len(sel))
        rot = np.column_stack([np.zeros_like(ang), np.sin(ang / 2), np.zeros_like(ang), np.cos(ang / 2)]).astype(np.float32)
        s = rng.uniform(0.75, 1.35, len(sel))
        sc = np.column_stack([s * rng.uniform(0.9, 1.1, len(sel)), s * rng.uniform(0.85, 1.2, len(sel)), s]).astype(np.float32)
        nodes.append({"mesh": len(meshes) - 1, "name": name, "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {
            "TRANSLATION": push(tr, 5126, "VEC3"), "ROTATION": push(rot, 5126, "VEC4"), "SCALE": push(sc, 5126, "VEC3")}}}})

    binary = b"".join(blobs)
    gltf = {"asset": {"version": "2.0", "generator": "fire-drone-sim trees"},
            "extensionsUsed": ["EXT_mesh_gpu_instancing"], "extensionsRequired": ["EXT_mesh_gpu_instancing"],
            "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                                    "roughnessFactor": 0.95}, "doubleSided": True}],
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    js = json.dumps(gltf).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binary), 0x004E4942) + binary)

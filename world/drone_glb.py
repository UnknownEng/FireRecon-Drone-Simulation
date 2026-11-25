"""Generates a small quad-X drone glTF binary (GLB) model at startup (no external assets).
glTF axes: +X forward (nose), +Y up, +Z right-to-left. Units: metres.
"""
import json
import math
import struct

import numpy as np

FACES = [  # normal, 4 corners (unit cube -0.5..0.5)
    ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
    ((-1, 0, 0), [(-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)]),
    ((0, 1, 0), [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)]),
    ((0, -1, 0), [(-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1)]),
    ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
    ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
]


def _box(center, size, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    pos, nrm, idx = [], [], []
    for n, quad in FACES:
        base = len(pos)
        for q in quad:
            p = np.array(q, float) * 0.5 * np.array(size)
            pos.append(rot @ p + np.array(center))
            nrm.append(rot @ np.array(n, float))
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return pos, nrm, idx


def build_glb() -> bytes:
    r = 0.62 / 2 * math.cos(math.radians(45))
    parts = {  # material (r, g, b, a[, emissive]) -> list of boxes
        (0.10, 0.10, 0.11, 1): [((0, 0, 0), (0.62, 0.014, 0.03), math.radians(45)),
                                 ((0, 0, 0), (0.62, 0.014, 0.03), math.radians(-45)),
                                 ((0, 0.0, 0), (0.24, 0.02, 0.13))],                 # carbon frame
        (0.92, 0.92, 0.94, 1): [((0, 0.045, 0), (0.22, 0.05, 0.12))],               # white canopy (RPi5 + VTX)
        (0.95, 0.42, 0.06, 1): [((0, 0.085, 0), (0.15, 0.03, 0.09))]                # orange battery
                                + [((sx * r, 0.025, sz * r), (0.045, 0.04, 0.045)) for sx in (-1, 1) for sz in (-1, 1)],
        (0.08, 0.08, 0.08, 1): [((0.135, 0.02, 0), (0.05, 0.06, 0.07))],            # gimbal: thermal + Pi cam
        (0.3, 0.3, 0.32, 0.45): [((sx * r, 0.05, sz * r), (0.2, 0.004, 0.2)) for sx in (-1, 1) for sz in (-1, 1)],  # props
        (1.0, 0.1, 0.1, 1, "e"): [((r * 0.8, 0.0, -r * 0.8), (0.03, 0.03, 0.03)), ((-r * 0.8, 0.0, -r * 0.8), (0.03, 0.03, 0.03))],  # red LEDs (left)
        (0.1, 1.0, 0.2, 1, "e"): [((r * 0.8, 0.0, r * 0.8), (0.03, 0.03, 0.03)), ((-r * 0.8, 0.0, r * 0.8), (0.03, 0.03, 0.03))],   # green LEDs (right)
    }

    bin_chunks, accessors, views, meshes_prims, materials = [], [], [], [], []
    offset = 0
    for mi, (color, boxes) in enumerate(parts.items()):
        P, N, I = [], [], []
        for b in boxes:
            p, n, i = _box(*b)
            I += [x + len(P) for x in i]
            P += p
            N += n
        P = np.array(P, np.float32)
        N = np.array(N, np.float32)
        I = np.array(I, np.uint16)
        prim = {"attributes": {}, "material": mi}
        for name, arr, target, comp, typ in (("POSITION", P, 34962, 5126, "VEC3"),
                                             ("NORMAL", N, 34962, 5126, "VEC3"),
                                             ("IDX", I, 34963, 5123, "SCALAR")):
            data = arr.tobytes()
            pad = (-len(data)) % 4
            views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
            acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
            if name == "POSITION":
                acc["min"] = P.min(0).tolist()
                acc["max"] = P.max(0).tolist()
            accessors.append(acc)
            bin_chunks.append(data + b"\0" * pad)
            offset += len(data) + pad
            if name == "IDX":
                prim["indices"] = len(accessors) - 1
            else:
                prim["attributes"][name] = len(accessors) - 1
        meshes_prims.append(prim)
        mat = {"pbrMetallicRoughness": {"baseColorFactor": list(color[:4]), "metallicFactor": 0.3,
                                        "roughnessFactor": 0.55}, "doubleSided": True}
        if len(color) > 4:
            mat["emissiveFactor"] = list(color[:3])
        if color[3] < 1:
            mat["alphaMode"] = "BLEND"
        materials.append(mat)

    binary = b"".join(bin_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "fire-drone-sim"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": meshes_prims}],
        "materials": materials, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    js = json.dumps(gltf).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binary), 0x004E4942) + binary)

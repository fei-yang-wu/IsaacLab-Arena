# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Realistic OmniSurface PBR materials and smooth normals for the 3-finger Unitree G1 USD."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# Links rendered in anodized dark charcoal metal, matching the original Unitree G1 hardware & IsaacLab G1.
CHARCOAL_LINKS = frozenset(
    {
        "head_link",
        "logo_link",
        "pelvis_contour_link",
        "waist_yaw_link",
        "left_hip_pitch_link",
        "right_hip_pitch_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    }
)

# Three-finger Dex3 hand palm vs. articulated fingers.
HAND_PALM_LINKS = frozenset({"left_hand_palm_link", "right_hand_palm_link"})
HAND_FINGER_PREFIXES = (
    "left_hand_index_",
    "left_hand_middle_",
    "left_hand_thumb_",
    "right_hand_index_",
    "right_hand_middle_",
    "right_hand_thumb_",
)


def _smooth_normals(points: np.ndarray, indices: np.ndarray, crease_deg: float = 40.0, weld_m: float = 1e-6) -> np.ndarray:
    """Compute area-weighted crease-smoothed faceVarying normals for an unwelded triangle mesh."""
    tri = points[indices].reshape(-1, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    unit = cross / np.maximum(area, 1e-20)[:, None]
    corners = len(indices)
    face = np.arange(corners) // 3
    _, vid = np.unique(np.round(points[indices] / weld_m).astype(np.int64), axis=0, return_inverse=True)
    vid = vid.ravel()
    order = np.argsort(vid, kind="stable")
    sizes = np.bincount(vid)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    k = sizes[vid[order]]
    rep = np.repeat(np.arange(corners), k)
    within = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
    j = order[np.repeat(starts[vid[order]], k) + within]
    i = order[rep]
    fi, fj = face[i], face[j]
    keep = (unit[fi] * unit[fj]).sum(1) > np.cos(np.radians(crease_deg))
    w = area[fj] * keep
    out = np.zeros((corners, 3), dtype=np.float64)
    for axis in range(3):
        out[:, axis] = np.bincount(i, weights=w * unit[fj, axis], minlength=corners)
    norm = np.linalg.norm(out, axis=1)
    return np.where(norm[:, None] > 0.0, out / np.maximum(norm, 1e-20)[:, None], unit[face])


def _define_omnisurface(stage, path: str, **kw):
    """Author a UV-free OmniSurface.mdl material prim."""
    from pxr import Gf, Sdf, UsdShade

    c3, flt = Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Float
    attr_map = {
        "color": ("diffuse_reflection_color", c3),
        "diffuse_roughness": ("diffuse_reflection_roughness", flt),
        "metalness": ("metalness", flt),
        "roughness": ("specular_reflection_roughness", flt),
        "specular": ("specular_reflection_weight", flt),
        "ior": ("specular_reflection_ior", flt),
        "coat": ("coat_weight", flt),
        "coat_roughness": ("coat_roughness", flt),
    }
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
    for key, value in kw.items():
        name, kind = attr_map[key]
        shader.CreateInput(name, kind).Set(Gf.Vec3f(*map(float, value)) if kind == c3 else float(value))
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for terminal in ("Surface", "Displacement", "Volume"):
        getattr(material, f"Create{terminal}Output")("mdl").ConnectToSource(out)
    return material


def _link_role(link_name: str) -> str:
    if link_name in CHARCOAL_LINKS:
        return "charcoal"
    if link_name in HAND_PALM_LINKS:
        return "hand_palm"
    if link_name.startswith(HAND_FINGER_PREFIXES):
        return "hand_finger"
    return "armor"


def _build_overlay(source_usd: str, target_usd: Path) -> None:
    """Create a USD overlay sublayering ``source_usd`` with realistic G1 PBR materials and smooth normals."""
    from pxr import Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(target_usd))
    root_layer = stage.GetRootLayer()
    root_layer.subLayerPaths.append(source_usd)

    src_stage = Usd.Stage.Open(source_usd)
    default_prim = src_stage.GetDefaultPrim()
    if default_prim:
        stage.SetDefaultPrim(stage.OverridePrim(default_prim.GetPath()))
    root_path = str(default_prim.GetPath()) if default_prim else "/g1_29dof_with_hand_rev_1_0"

    looks_path = f"{root_path}/RealisticLooks"
    UsdGeom.Scope.Define(stage, looks_path)
    materials = {
        # Matte sculpted off-white polymer/metallic armor shell (matches g1_newton OmniSurface look).
        "armor": _define_omnisurface(
            stage,
            f"{looks_path}/ArmorMatteOffWhite",
            color=(0.70, 0.69, 0.66),
            diffuse_roughness=0.35,
            roughness=0.52,
            ior=1.50,
            coat=0.08,
            coat_roughness=0.40,
        ),
        # Dark anodized charcoal metallic actuators, head/visor, waist, feet, and UNITREE chest logo.
        "charcoal": _define_omnisurface(
            stage,
            f"{looks_path}/AnodizedCharcoal",
            color=(0.04, 0.041, 0.045),
            metalness=0.40,
            roughness=0.42,
            specular=0.75,
        ),
        # Satin off-white Dex3 3-finger hand palm housing.
        "hand_palm": _define_omnisurface(
            stage,
            f"{looks_path}/HandShellWhite",
            color=(0.76, 0.77, 0.78),
            metalness=0.0,
            diffuse_roughness=0.32,
            roughness=0.39,
            specular=0.62,
            ior=1.49,
        ),
        # Matte dark anodized charcoal/polymer Dex3 articulated fingers.
        "hand_finger": _define_omnisurface(
            stage,
            f"{looks_path}/HandFingerBlack",
            color=(0.025, 0.027, 0.030),
            metalness=0.15,
            diffuse_roughness=0.42,
            roughness=0.42,
            specular=0.58,
            ior=1.48,
        ),
    }

    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or "/collisions" in str(prim.GetPath()):
            continue
        link_name = prim.GetParent().GetName()
        role = _link_role(link_name)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            materials[role], bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )
        mesh = UsdGeom.Mesh(prim)
        fv = mesh.GetFaceVertexCountsAttr().Get()
        pts = mesh.GetPointsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        if fv is None or pts is None or idx is None:
            continue
        fv_arr = np.asarray(fv)
        if (fv_arr == 3).all() and mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            points = np.asarray(pts, dtype=np.float64)
            indices = np.asarray(idx, dtype=np.int64)
            normals = _smooth_normals(points, indices)
            authored = mesh.GetNormalsAttr().Get()
            if authored is not None and len(authored) == len(normals):
                if (normals * np.asarray(authored, dtype=np.float64)).sum(1).mean() < 0.0:
                    normals = -normals
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))

    root_layer.Save()


def realistic_g1_usd(source_usd_url: str) -> str:
    """Return a cached realistic visual overlay USD over the 3-finger G1 asset (physics unchanged)."""
    from isaaclab.utils.assets import retrieve_file_path

    source_local = retrieve_file_path(source_usd_url)
    digest = hashlib.sha256(
        Path(__file__).read_bytes() + source_local.encode("utf-8")
    ).hexdigest()[:20]
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "isaaclab-arena/g1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"g1_realistic_3finger-{digest}.usd"
    if not target.exists():
        with TemporaryDirectory(dir=cache_dir) as directory:
            temp = Path(directory) / target.name
            _build_overlay(source_local, temp)
            temp.replace(target)
    return str(target)

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Realistic OmniSurface PBR materials, Inspire 5-finger USD overlay, and onboard RGB-D camera config for G1."""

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

# Three-finger Dex3 hand palm vs. articulated fingers (kept for legacy 3-finger helper).
HAND_PALM_LINKS = frozenset({"left_hand_palm_link", "right_hand_palm_link"})
HAND_FINGER_PREFIXES = (
    "left_hand_index_",
    "left_hand_middle_",
    "left_hand_thumb_",
    "right_hand_index_",
    "right_hand_middle_",
    "right_hand_thumb_",
)

# Default high-detail G1 + Inspire CAD USD (same sculpted 40 MB asset as g1_newton).
DEFAULT_LOCAL_INSPIRE_USD = Path(
    "/home/fwu91/Documents/AgenticRobotics/agentic/upstream/RoboEnv/.cache/simple/data/"
    "robots/g1/g1_29dof_with_inspire_rev_1_0.usd"
)
HIDDEN_INSPIRE_LINKS = frozenset({"left_hand_camera_base_link", "right_hand_camera_base_link"})

# Head-mounted D435-like RGB-D camera pose in torso_link frame (22 deg pitch down, 3 cm clear of head_link).
HEAD_CAM_POS = (0.104, 0.001, 0.478)
HEAD_CAM_ROT_XYZW = (-0.586218089412, 0.586218089412, -0.395409094036, 0.395409094036)
HEAD_CAM_FOCAL_LENGTH = 11.5  # ~84.7 deg H x 68.7 deg V FOV at 640x480 (horizontal_aperture=20.955 mm)
HEAD_CAM_CLIPPING_RANGE = (0.05, 20.0)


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


def _define_omnisurface(stage, path: str, shader_name: str = "Shader", **kw):
    """Author a UV-free OmniSurface.mdl material prim (or override an existing material prim)."""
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
    shader = UsdShade.Shader.Define(stage, f"{path}/{shader_name}")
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


def _override_existing_material(stage, path: str, **kw):
    """Replace an existing OmniPBR material's MDL shader with OmniSurface.mdl cleanly."""
    old_shader = stage.GetPrimAtPath(f"{path}/Shader")
    if old_shader and old_shader.IsValid():
        old_shader.SetActive(False)
    return _define_omnisurface(stage, path, shader_name="OmniSurfaceShader", **kw)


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
        "charcoal": _define_omnisurface(
            stage,
            f"{looks_path}/AnodizedCharcoal",
            color=(0.04, 0.041, 0.045),
            metalness=0.40,
            roughness=0.42,
            specular=0.75,
        ),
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


def _inspire_hand_role(link_name: str) -> str | None:
    """Exact RH56E2 / g1_newton hand shell material split: white palm+proximal, black distal fingertips."""
    if link_name in ("right_hand_base_link", "left_hand_base_link", "R_hand_base_link", "L_hand_base_link"):
        return "housing"
    if not link_name.startswith(("L_", "R_")):
        return None
    digit = link_name[2:]
    if digit.startswith("thumb_"):
        return "finger" if digit in ("thumb_proximal_base", "thumb_distal") else "housing"
    return "finger" if digit.endswith("_intermediate") else "housing"


def _inspire_pad_mounts(link_name: str, axis: np.ndarray | None, points: np.ndarray):
    """Locate the 17 bundled RH56DFTP palmar tactile pad visuals in each USD hand link's local frame."""
    if link_name in ("left_hand_base_link", "right_hand_base_link"):
        side = "left" if link_name.startswith("left_") else "right"
        z_off = -0.002 if side == "left" else 0.002
        # Palmar surface faces -X in USD hand_base_link frame; fingers extend along -Y.
        yield (
            f"{side}_palm_force_sensor",
            np.array([0.0, -0.075, z_off], dtype=np.float64),
            np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        )
        return
    if not link_name.startswith(("L_", "R_")) or axis is None:
        return
    side = "right" if link_name.startswith("R_") else "left"
    digit, part = link_name[2:].split("_", 1)
    if part == "proximal_base":
        return
    far = points[np.argmax(np.linalg.norm(points, axis=1))]
    along = far - axis * float(far @ axis)
    along_norm = float(np.linalg.norm(along))
    if along_norm < 1e-8:
        return
    along = along / along_norm
    normal = np.cross(axis, along)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    width = points @ axis
    mid = axis * float((width.min() + width.max()) / 2.0)
    length = float((points @ along).max())
    layout = {"proximal": [(1, 0.49)], "intermediate": [(2, 0.67), (3, None)]}
    if digit == "thumb":
        layout = {"proximal": [(1, 0.55)], "intermediate": [(2, 0.55)], "distal": [(3, 0.52), (4, None)]}
    if digit == "pinky":
        digit = "little"
    for number, fraction in layout.get(part, ()):
        name = f"{side}_{digit}_force_sensor_{number}"
        if fraction is None:
            tip = points[points @ along > length - 0.001]
            if len(tip) == 0:
                continue
            yield name, mid + normal * float(np.mean(tip @ normal)), np.array([axis, -normal, along], dtype=np.float64)
        else:
            yield name, mid + along * (length * fraction), np.array([axis, along, normal], dtype=np.float64)


def _add_tactile_pad_mesh(
    stage,
    mesh_dir: Path,
    link_path: str,
    name: str,
    tri: np.ndarray,
    centre: np.ndarray,
    axes: np.ndarray,
    material,
) -> bool:
    """Fit an RH56DFTP palmar tactile pad STL flush onto the curved USD hand shell (visual-only)."""
    from pxr import Gf, UsdGeom, UsdShade, Vt

    stl = mesh_dir / f"{name}.STL"
    if not stl.is_file():
        return False
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    faces = np.fromfile(stl, dtype=dtype, offset=84)["vertices"]
    v = faces.reshape(-1, 3).astype(np.float64)
    v[:, :2] -= (v[:, :2].max(0) + v[:, :2].min(0)) / 2.0
    half = np.maximum(v[:, :2].max(0), 1e-6)
    shell = (tri - centre) @ axes.T
    a, b, c = shell.transpose(1, 0, 2)
    b, c = b - a, c - a
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    valid = np.abs(det) > 1e-13
    a, b, c, det = (arr[valid] for arr in (a, b, c, det))

    def basis(x, y):
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)

    samples, depth = [], []
    for x in np.linspace(-0.65, 0.65, 5):
        for y in np.linspace(-0.78, 0.78, 7):
            dx, dy = x * half[0] - a[:, 0], y * half[1] - a[:, 1]
            s = (dx * c[:, 1] - dy * c[:, 0]) / det
            t = (dy * b[:, 0] - dx * b[:, 1]) / det
            hit = (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0)
            if hit.any():
                samples.append(basis(x, y))
                depth.append(float((a[:, 2] + s * b[:, 2] + t * c[:, 2])[hit].max()))
    if len(samples) < 6:
        return False
    fit, _, rank, _ = np.linalg.lstsq(np.asarray(samples), np.asarray(depth), rcond=None)
    if rank < 6:
        return False
    v[:, 2] += basis(*(v[:, :2] / half).T) @ fit + 0.00025
    v_link = v @ axes + centre
    indices = np.arange(len(v_link), dtype=np.int64)
    normals = _smooth_normals(v_link, indices)
    mesh = UsdGeom.Mesh.Define(stage, f"{link_path}/visuals/{name}")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v_link, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices.tolist()))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo, hi = v_link.min(0), v_link.max(0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )
    return True


def _build_inspire_overlay(source_usd: str, target_usd: Path) -> None:
    """Create a floating-base, g1_newton-grade OmniSurface PBR + RH56E2/DFTP USD overlay."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(target_usd))
    root_layer = stage.GetRootLayer()
    root_layer.subLayerPaths.append(source_usd)

    src_stage = Usd.Stage.Open(source_usd)
    default_prim = src_stage.GetDefaultPrim()
    if default_prim:
        stage.SetDefaultPrim(stage.OverridePrim(default_prim.GetPath()))
    root_path = str(default_prim.GetPath()) if default_prim else "/g1_29dof_with_hand_rev_1_0"

    # Convert fixed-base root_joint articulation into a true floating-base humanoid rooted at pelvis.
    root_joint = stage.GetPrimAtPath(f"{root_path}/root_joint")
    if root_joint and root_joint.IsValid():
        root_joint.SetActive(False)
    pelvis = stage.OverridePrim(f"{root_path}/pelvis")
    UsdPhysics.ArticulationRootAPI.Apply(pelvis)

    # Hide unused wrist camera mounts and strip their colliders so they neither render nor snag.
    for hidden_name in sorted(HIDDEN_INSPIRE_LINKS):
        hidden_prim = stage.GetPrimAtPath(f"{root_path}/{hidden_name}")
        if hidden_prim and hidden_prim.IsValid():
            UsdGeom.Imageable(hidden_prim).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            for desc in Usd.PrimRange(hidden_prim):
                if desc.HasAPI(UsdPhysics.CollisionAPI):
                    desc.RemoveAPI(UsdPhysics.CollisionAPI)

    # Exact g1_newton OmniSurface.mdl material palette (G1 armor/charcoal + RH56E2/DFTP hands).
    looks_path = f"{root_path}/RealisticLooks"
    UsdGeom.Scope.Define(stage, looks_path)
    materials = {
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
        "charcoal": _define_omnisurface(
            stage,
            f"{looks_path}/AnodizedCharcoal",
            color=(0.04, 0.041, 0.045),
            metalness=0.40,
            roughness=0.42,
            specular=0.75,
        ),
        "housing": _define_omnisurface(
            stage,
            f"{looks_path}/InspireShellWhite",
            color=(0.78, 0.79, 0.80),
            metalness=0.0,
            diffuse_roughness=0.32,
            roughness=0.39,
            specular=0.62,
            ior=1.49,
        ),
        "finger": _define_omnisurface(
            stage,
            f"{looks_path}/InspireShellBlack",
            color=(0.014, 0.016, 0.019),
            metalness=0.0,
            diffuse_roughness=0.45,
            roughness=0.42,
            specular=0.55,
            ior=1.48,
        ),
        "elastomer": _define_omnisurface(
            stage,
            f"{looks_path}/ElastomerPadBlack",
            color=(0.008, 0.009, 0.010),
            diffuse_roughness=0.60,
            roughness=0.68,
            specular=0.50,
            ior=1.45,
        ),
    }

    # Check if this is the sculpted RoboEnv USD (non-instanced meshes) vs Nucleus instanced USD.
    is_nucleus_instanced = stage.GetPrimAtPath(f"{root_path}/Looks/material_white").IsValid()
    if is_nucleus_instanced:
        looks_orig = f"{root_path}/Looks"
        _override_existing_material(
            stage,
            f"{looks_orig}/material_white",
            color=(0.70, 0.69, 0.66),
            diffuse_roughness=0.35,
            roughness=0.52,
            ior=1.50,
            coat=0.08,
            coat_roughness=0.40,
        )
        _override_existing_material(
            stage,
            f"{looks_orig}/material_dark",
            color=(0.04, 0.041, 0.045),
            metalness=0.40,
            roughness=0.42,
            specular=0.75,
        )
        _override_existing_material(
            stage,
            f"{looks_orig}/material_100100100",
            color=(0.78, 0.79, 0.80),
            metalness=0.0,
            diffuse_roughness=0.32,
            roughness=0.39,
            specular=0.62,
            ior=1.49,
        )
        root_layer.Save()
        return

    # Collect per-link revolute joint axes in body1 local frame for fitting RH56DFTP palmar pads.
    axis_vecs = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
    link_axes: dict[str, np.ndarray] = {}
    joints_scope = stage.GetPrimAtPath(f"{root_path}/joints")
    if joints_scope and joints_scope.IsValid():
        for jprim in joints_scope.GetChildren():
            if not jprim.IsA(UsdPhysics.RevoluteJoint):
                continue
            rj = UsdPhysics.RevoluteJoint(jprim)
            targets = rj.GetBody1Rel().GetTargets()
            if not targets:
                continue
            ax = axis_vecs.get(rj.GetAxisAttr().Get())
            q1 = rj.GetLocalRot1Attr().Get()
            if ax is not None and q1 is not None:
                rot1 = Gf.Rotation(Gf.Quatd(q1.GetReal(), Gf.Vec3d(*q1.GetImaginary())))
                link_axes[targets[0].name] = np.asarray(rot1.TransformDir(ax), dtype=np.float64)

    cache = UsdGeom.XformCache()
    mesh_dir = Path(source_usd).parent / "meshes"
    pad_jobs: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    charcoal_originals = {"material_CAD1EE", "material_191919", "DefaultMaterial_0"}

    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or "/collisions" in str(prim.GetPath()):
            continue
        parts = str(prim.GetPath()).split("/")
        if len(parts) < 3:
            continue
        link_name = parts[2]
        if link_name in HIDDEN_INSPIRE_LINKS:
            continue
        original_mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        original_name = original_mat.GetPath().name if original_mat else ""
        hand_role = _inspire_hand_role(link_name)
        role = hand_role or ("charcoal" if original_name in charcoal_originals else "armor")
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
        points = np.asarray(pts, dtype=np.float64)
        indices = np.asarray(idx, dtype=np.int64)
        if (fv_arr == 3).all() and mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            normals = _smooth_normals(points, indices)
            authored = mesh.GetNormalsAttr().Get()
            if authored is not None and len(authored) == len(normals):
                if (normals * np.asarray(authored, dtype=np.float64)).sum(1).mean() < 0.0:
                    normals = -normals
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        if hand_role and mesh_dir.is_dir() and (fv_arr == 3).all():
            link_prim = stage.GetPrimAtPath(f"{root_path}/{link_name}")
            m_rel = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(link_prim).GetInverse(), dtype=np.float64)
            pts_link = points @ m_rel[:3, :3] + m_rel[3, :3]
            tri = pts_link[indices].reshape(-1, 3, 3)
            for pad_name, centre, axes in _inspire_pad_mounts(link_name, link_axes.get(link_name), pts_link):
                pad_jobs.append((f"{root_path}/{link_name}", pad_name, tri, centre, axes))

    # Add visual-only RH56DFTP palmar elastomer tactile pads after traversal.
    for link_path, pad_name, tri, centre, axes in pad_jobs:
        _add_tactile_pad_mesh(stage, mesh_dir, link_path, pad_name, tri, centre, axes, materials["elastomer"])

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


def realistic_g1_inspire_usd(source_usd_url: str | None = None) -> str:
    """Return a cached floating-base g1_newton-grade RH56E2/DFTP Inspire 5-finger G1 USD overlay."""
    if source_usd_url is not None:
        if Path(source_usd_url).is_file():
            source_local = str(Path(source_usd_url).resolve())
        else:
            from isaaclab.utils.assets import retrieve_file_path

            source_local = retrieve_file_path(source_usd_url)
    else:
        env_path = os.environ.get("G1_INSPIRE_ROBOT_USD") or os.environ.get("G1_NEWTON_ROBOT_USD")
        candidate = Path(env_path) if env_path else DEFAULT_LOCAL_INSPIRE_USD
        if candidate.is_file():
            source_local = str(candidate.resolve())
        else:
            from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

            source_local = retrieve_file_path(f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/G1/g1_29dof_inspire_hand.usd")
    digest = hashlib.sha256(
        Path(__file__).read_bytes() + source_local.encode("utf-8")
    ).hexdigest()[:20]
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "isaaclab-arena/g1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"g1_realistic_inspire-{digest}.usd"
    if not target.exists():
        with TemporaryDirectory(dir=cache_dir) as directory:
            temp = Path(directory) / target.name
            _build_inspire_overlay(source_local, temp)
            temp.replace(target)
    return str(target)


def configure_g1_inspire_robot_and_camera(env_cfg) -> None:
    """Apply Inspire 5-finger floating-base G1 USD, hand actuators, and torso-mounted RGB-D head camera."""
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sensors import CameraCfg

    robot_cfg = getattr(env_cfg.scene, "robot", None)
    if robot_cfg is not None and hasattr(robot_cfg, "spawn"):
        robot_cfg.spawn.usd_path = realistic_g1_inspire_usd()
        articulation_props = getattr(robot_cfg.spawn, "articulation_props", None)
        if articulation_props is not None and hasattr(articulation_props, "fix_root_link"):
            articulation_props.fix_root_link = False
        else:
            robot_cfg.spawn.fix_root_link = False

        if hasattr(robot_cfg, "actuators") and isinstance(robot_cfg.actuators, dict):
            robot_cfg.actuators["hands"] = ImplicitActuatorCfg(
                joint_names_expr=[r"[LR]_(index|middle|ring|pinky|thumb)_.*_joint"],
                stiffness=10.0,
                damping=0.2,
                joint_effort_limit=30.0,
                joint_velocity_limit=10.0,
                armature=0.001,
            )

        if hasattr(robot_cfg, "init_state") and isinstance(robot_cfg.init_state.joint_pos, dict):
            joint_pos = dict(robot_cfg.init_state.joint_pos)
            joint_pos[r"[LR]_.*_joint"] = 0.0
            robot_cfg.init_state.joint_pos = joint_pos

    cam = getattr(env_cfg.scene, "robot_head_cam", None)
    if cam is not None:
        cam.prim_path = "{ENV_REGEX_NS}/Robot/torso_link/RobotHeadCam"
        cam.width = 640
        cam.height = 480
        cam.data_types = ["rgb", "distance_to_image_plane"]
        cam.spawn.focal_length = HEAD_CAM_FOCAL_LENGTH
        cam.spawn.clipping_range = HEAD_CAM_CLIPPING_RANGE
        cam.offset = CameraCfg.OffsetCfg(
            pos=HEAD_CAM_POS,
            rot=HEAD_CAM_ROT_XYZW,
            convention="ros",
        )

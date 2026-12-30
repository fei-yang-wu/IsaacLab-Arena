# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena objects and content-addressed, standalone USD articulations."""

import hashlib
import math
import os
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from isaaclab.actuators import ImplicitActuatorCfg
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab_arena.affordances.pressable import Pressable
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.simready_constants import SIMREADY_CENTRAL_PHYSICS_VARIANTS
from isaaclab_arena.assets.sources.simready_central import SimReadyCentralUsdSource
from isaaclab_arena.utils.pose import Pose
from isaaclab_arena.utils.usd.object_type import validate_usd_object_type
from isaaclab_arena.utils.usd.variants import apply_usd_variant_selections

from . import cart_physics, scene_assets
from .catalog import ASSETS, Item

_CYLINDER_LIKE_ASSETS = frozenset({"can", "cup", "soup_can", "canned_food", "mug", "ketchup_bottle"})
_VALIDATED_RIGID_ASSETS = frozenset(
    {
        "box",
        "box_sealed",
        "can",
        "canned_food",
        "cereal_box",
        "crate_small",
        "cup",
        "ketchup_bottle",
        "mug",
        "snack_box",
        "soup_can",
        "toy_block",
        "wood_block",
    }
)


class SpringButton(Object, Pressable):
    pressable_joint_name = "press"
    pressedness_threshold = 2 / 3


@cache
def package(key):
    """Check the actual package before using the offline layout measurements."""
    asset = ASSETS[key]
    path = SimReadyCentralUsdSource(asset["url"]).to_local_usd_path()
    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim()
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    for child, expected in {"": asset["bbox_m"], **asset.get("parts_m", {})}.items():
        proxy = "Colliders" in child
        purposes = ["default", "render", "proxy", "guide"] if proxy else ["default", "render"]
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, False, proxy)
        part = stage.GetPrimAtPath(root.GetPath().AppendPath(child)) if child else root
        box = bounds.ComputeWorldBound(part).ComputeAlignedRange()
        assert all(abs(x - y) < 1e-6 for x, y in zip([*box.GetMin(), *box.GetMax()], expected)), (
            key,
            child,
            box,
        )
    if key in _VALIDATED_RIGID_ASSETS:
        validate_usd_object_type(path, ObjectType.RIGID, SIMREADY_CENTRAL_PHYSICS_VARIANTS)
    return path


def _body(prim, mass):
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(mass is None)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass or 1.0)


def _collision(shape):
    shape.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    for key, value in (("contactOffset", 0.002), ("restOffset", 0.0)):
        shape.GetPrim().CreateAttribute("physxCollision:" + key, Sdf.ValueTypeNames.Float).Set(value)


def _solid(stage, parent, name, size, center):
    shape = UsdGeom.Cube.Define(stage, parent.GetPath().AppendChild(name))
    shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    _collision(shape)


def _visual(stage, root, item, source):
    # Keep native materials and all dependencies relative to the pinned package.
    mount = UsdGeom.Xform.Define(stage, "/Asset/Mount")
    visual = stage.DefinePrim("/Asset/Mount/Visual")
    visual.GetReferences().AddReference(source)
    variants = visual.GetVariantSets()
    for key, value in (("PhysX", "Disabled"), ("physics", "none")):
        if key in variants.GetNames():
            variants.SetSelection(key, value)
    # A single sensor-addressable body in the benchmark's centered frame.
    for p in Usd.PrimRange(visual):
        if p.IsInstance():
            p.SetInstanceable(False)
        for api in (
            UsdPhysics.RigidBodyAPI,
            UsdPhysics.ArticulationRootAPI,
            UsdPhysics.CollisionAPI,
            UsdPhysics.MassAPI,
        ):
            if p.HasAPI(api):
                p.RemoveAPI(api)
        if p.IsA(UsdPhysics.Joint):
            p.SetActive(False)
    b = ASSETS[item.asset]["bbox_m"]
    scale = [item.size[i] / (b[i + 3] - b[i]) for i in range(3)]
    center = [(b[i + 3] + b[i]) / 2 for i in range(3)]
    if item.asset == "door":
        # The package includes a floor stop behind the frame. Center on the jambs.
        center[1], scale[1] = 0.0, 1.0
        leaf = stage.GetPrimAtPath(visual.GetPath().AppendPath("Geometry/Frame/Door_leaf"))
        UsdGeom.Xformable(leaf).AddRotateZOp().Set(95.0)
    mount.AddTranslateOp().Set(Gf.Vec3d(*[-c * s for c, s in zip(center, scale)]))
    mount.AddScaleOp().Set(Gf.Vec3f(*scale))
    if item.role == "background":
        return
    _body(root, item.mass)
    x, y, z = item.size

    def block(name, size, pos):
        _solid(stage, root, name, size, pos)

    if item.asset == "table":
        t = 0.012 * scale[2]
        block("top", (x, y, t), (0, 0, (z - t) / 2))
        for i, (u, v) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            block(
                f"leg{i}",
                (0.024 * scale[0], 0.024 * scale[1], z - t),
                (u * 1.185 * scale[0], v * 0.435 * scale[1], -t / 2),
            )
    elif item.asset == "chair":
        block("seat", (x, 0.435, 0.038), (0, -0.01885, 0.431 - z / 2))
        block("back", (0.42, 0.055, 0.4), (0, 0.19, 0.65 - z / 2))
        for i, (u, v) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            block(f"leg{i}", (0.034, 0.034, 0.412), (u * 0.171, v * 0.16, 0.206 - z / 2))
    elif item.asset == "door":
        gap = 0.8072
        for i, sign in enumerate((-1, 1)):
            block(f"jamb{i}", ((x - gap) / 2, y, z), (sign * (x + gap) / 4, 0.0, 0.0))
        block("lintel", (gap, y, z - 2.039), (0.0, 0.0, 2.039 / 2))
        leaf = UsdGeom.Cube.Define(stage, "/Asset/Leaf")
        leaf.CreateSizeAttr(1.0)
        leaf.AddTranslateOp().Set(Gf.Vec3d(-0.4141, 0.0568, -0.172))
        leaf.AddRotateZOp().Set(95.0)
        leaf.AddTranslateOp(opSuffix="hinge").Set(Gf.Vec3d(0.414, -0.0268, 0))
        leaf.AddScaleOp().Set(Gf.Vec3f(0.828, 0.04, 2.04))
        _collision(leaf)
    elif item.asset == "cart":
        # Low-resistance casters with explicit PhysX min friction combine mode + rear push-handle bar.
        cart_physics.author_cart_colliders(stage, root, size=item.size)
    elif item.asset == "shelf":
        scene_assets.add_shelf_colliders(stage, root, item.size)
    elif item.asset == "cone":
        scene_assets.add_tapered_cone_colliders(stage, root, item.size)
    elif item.asset in _CYLINDER_LIKE_ASSETS:
        shape = UsdGeom.Cylinder.Define(stage, "/Asset/Body")
        shape.CreateRadiusAttr(min(x, y) / 2)
        # Separate flat bearing surfaces avoid the cylinder/plate contact
        # limit cycle, while the curved wall remains available for grasping.
        rim = 0.009
        shape.CreateHeightAttr(max(0.01, z - 2 * rim))
        _collision(shape)
        width = 0.7 * min(x, y)
        for side, sign in (("foot", -1), ("lid", 1)):
            block(side, (width, width, rim), (0.0, 0.0, sign * (z - rim) / 2))
    else:
        block("Body", item.size, (0.0, 0.0, 0.0))


def _mechanism(stage, root, item, source):
    root.GetReferences().AddReference(source)
    apply_usd_variant_selections(stage, SIMREADY_CENTRAL_PHYSICS_VARIANTS)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    # The original child bodies reset their transform stack to *world*.
    # Move them beside the carcass so the entire articulation can be posed.
    base = stage.GetPrimAtPath("/Asset/Geometry/Carcass")
    base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    fixed = UsdPhysics.FixedJoint.Define(stage, "/Asset/fixed")
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    flat = stage.Flatten()
    for name, *_ in item.joints:
        joint = UsdPhysics.PrismaticJoint.Get(stage, "/Asset/Physics/Joints/" + name)
        old = joint.GetBody1Rel().GetTargets()[0]
        new = Sdf.Path("/Asset/Geometry").AppendChild(old.name)
        Sdf.CopySpec(flat, old, stage.GetRootLayer(), new)
        stage.GetPrimAtPath(old).SetActive(False)
        UsdGeom.Xformable(stage.GetPrimAtPath(new)).SetResetXformStack(False)
        joint.GetBody1Rel().SetTargets([new])
    if item.asset == "drawer":
        scene_assets.add_drawer_bar_handle_overlay(stage, "/Asset/Geometry/Drawer_1_1")


def _button(stage, root):
    UsdPhysics.ArticulationRootAPI.Apply(root)
    base = UsdGeom.Xform.Define(stage, "/Asset/base").GetPrim()
    cap = UsdGeom.Xform.Define(stage, "/Asset/slider").GetPrim()
    _body(base, 1.0)
    _body(cap, 0.04)
    UsdPhysics.FixedJoint.Define(stage, "/Asset/fixed").CreateBody1Rel().SetTargets([base.GetPath()])

    def turned(parent, name, radius, height, pos, color, metal, roughness):
        path = parent.GetPath().AppendChild(name)
        part = UsdGeom.Cylinder.Define(stage, path)
        part.CreateRadiusAttr(radius)
        part.CreateHeightAttr(height)
        part.AddTranslateOp().Set(Gf.Vec3d(*pos))
        mat = UsdShade.Material.Define(stage, path.AppendChild("Finish"))
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        for key, value in (("metallic", metal), ("roughness", roughness), ("clearcoat", 0.35)):
            shader.CreateInput(key, Sdf.ValueTypeNames.Float).Set(value)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)
        return part

    steel = (0.32, 0.38, 0.43)
    dark = (0.035, 0.04, 0.05)
    red = (0.84, 0.014, 0.14)
    flange = turned(base, "flange", 0.075, 0.018, (0, 0, -0.057), steel, 0.87, 0.32)
    turned(base, "housing", 0.053, 0.021, (0, 0, -0.038), dark, 0.4, 0.42)
    turned(base, "bezel", 0.054, 0.006, (0, 0, -0.027), steel, 0.9, 0.19)
    for i in range(4):
        t = math.pi * i / 2
        turned(
            base,
            f"screw{i}",
            0.004,
            0.003,
            (0.063 * math.cos(t), 0.063 * math.sin(t), -0.047),
            dark,
            0.9,
            0.22,
        )
    turned(cap, "stem", 0.027, 0.036, (0, 0, -0.017), dark, 0.4, 0.34)
    head = turned(cap, "cap", 0.044, 0.021, (0, 0, 0.007), red, 0.08, 0.24)
    turned(cap, "lip", 0.042, 0.003, (0, 0, 0.018), red, 0.08, 0.21)
    for part in (flange, head):
        UsdPhysics.CollisionAPI.Apply(part.GetPrim())
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/Asset/press")
    joint.CreateBody0Rel().SetTargets([base.GetPath()])
    joint.CreateBody1Rel().SetTargets([cap.GetPath()])
    joint.CreateAxisAttr("Z")
    for attr in (joint.CreateLocalRot0Attr(), joint.CreateLocalRot1Attr()):
        attr.Set(Gf.Quatf(0.0, 0.0, 1.0, 0.0))
    joint.CreateLowerLimitAttr(0.0)
    joint.CreateUpperLimitAttr(0.012)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(700.0)
    drive.CreateDampingAttr(4.0)
    drive.CreateTargetPositionAttr(0.0)


def asset_usd(item):
    if item.category == "room" and item.asset:
        return _room_usd(item.asset)
    if item.asset == "gantry":
        return scene_assets.build_clearance_gantry_usd(
            width=item.size[0], depth=item.size[1], clearance_z=1.02, beam_height=0.14
        )
    source = package(item.asset) if item.asset else None
    digest = hashlib.sha256(
        Path(__file__).read_bytes() + repr((item, source, ASSETS.get(item.asset))).encode()
    ).hexdigest()[:20]
    directory = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "isaaclab-arena/g1"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{item.name}-{digest}.usda"
    if not path.exists():
        with TemporaryDirectory(dir=directory) as temp:
            dest = Path(temp) / path.name
            stage = Usd.Stage.CreateNew(str(dest))
            UsdGeom.SetStageUpAxis(stage, "Z")
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
            stage.SetDefaultPrim(root)
            if not source:
                _button(stage, root)
            elif item.joints:
                _mechanism(stage, root, item, source)
            else:
                _visual(stage, root, item, source)
            assert not stage.GetCompositionErrors()
            stage.GetRootLayer().Save()
            dest.replace(path)
    return str(path)


def _room_usd(asset_key: str) -> str:
    builders = {
        "room_warehouse": scene_assets.clean_galileo_industrial_bay_usd,
        "room_home": scene_assets.build_home_room_usd,
        "room_kitchen": scene_assets.clean_kitchen_room_usd,
        "room_workshop": scene_assets.build_workshop_room_usd,
    }
    return builders[asset_key]()


def spawn(item: Item):
    pose = Pose(item.center, (0.0, 0.0, math.sin(item.yaw / 2), math.cos(item.yaw / 2)))
    if item.category == "room" and item.asset:
        return Object(name=item.name, initial_pose=pose, object_type=ObjectType.BASE, usd_path=_room_usd(item.asset))
    if item.asset == "gantry":
        usd_path = scene_assets.build_clearance_gantry_usd(
            width=item.size[0], depth=item.size[1], clearance_z=1.02, beam_height=0.14
        )
        return Object(name=item.name, initial_pose=pose, object_type=ObjectType.RIGID, usd_path=usd_path)
    if item.joints:
        cls = SpringButton if item.name == "button" else Object
        kp, kd = {"button": (700.0, 4.0), "drawer": (0.0, 49.7)}[item.name]
        actuator = ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=kp, damping=kd)
        return cls(
            name=item.name,
            object_type=ObjectType.ARTICULATION,
            initial_pose=pose,
            usd_path=asset_usd(item),
            asset_cfg_addon={"actuators": {"passive": actuator}},
        )
    if item.asset:
        kind = ObjectType.BASE if item.role == "background" else ObjectType.RIGID
        return Object(name=item.name, initial_pose=pose, object_type=kind, usd_path=asset_usd(item))
    assert item.category in ("zone", "mat")
    style = "mat" if item.name == "mat" else "goal"
    return Object(
        name=item.name,
        initial_pose=pose,
        object_type=ObjectType.RIGID if item.name == "mat" else ObjectType.BASE,
        usd_path=scene_assets.build_placement_mat_usd(item.size, style=style),
    )

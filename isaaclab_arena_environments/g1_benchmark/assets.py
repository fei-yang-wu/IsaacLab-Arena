# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena objects and content-addressed, standalone USD articulations."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_ov.sim.schemas import PhysxCollisionCfg
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from isaaclab_arena.affordances.pressable import Pressable
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.utils.pose import Pose

from .catalog import Item


class SpringButton(Object, Pressable):
    pressable_joint_name = "press"
    pressedness_threshold = 2 / 3


def _write_usd(path, item):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)

    def body(name, pos, mass):
        link = UsdGeom.Xform.Define(stage, "/Asset/" + name)
        link.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(mass)
        return link.GetPath()

    def shape(parent, name, size, offset, color):
        mesh = UsdGeom.Cube.Define(stage, parent.AppendChild(name))
        mesh.CreateSizeAttr(1.0)
        mesh.AddTranslateOp().Set(Gf.Vec3d(*offset))
        mesh.AddScaleOp().Set(Gf.Vec3f(*size))
        mesh.CreateDisplayColorAttr([color])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    zero = (0.0, 0.0, 0.0)
    steel = (0.19, 0.25, 0.32)
    if item.name == "cart":
        frame = body("frame", zero, 6.0)
        shape(frame, "deck", (0.58, 0.56, 0.08), zero, steel)
        shape(frame, "back", (0.04, 0.54, 0.72), (-0.26, 0.0, 0.40), steel)
        shape(frame, "handle", (0.12, 0.52, 0.045), (-0.30, 0.0, 0.76), item.color)
        for i, (name, *_) in enumerate(item.joints):
            offset = (0.20 if i < 2 else -0.20, 0.22 if i % 2 else -0.22, -0.07)
            wheel = body("roller" + str(i), offset, 0.35)
            tire = UsdGeom.Cylinder.Define(stage, wheel.AppendChild("tire"))
            tire.CreateAxisAttr("Y")
            tire.CreateHeightAttr(0.055)
            tire.CreateRadiusAttr(0.09)
            tire.CreateDisplayColorAttr([(0.04, 0.04, 0.04)])
            UsdPhysics.CollisionAPI.Apply(tire.GetPrim())
            joint = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/" + name)
            joint.CreateAxisAttr("Y")
            joint.CreateBody0Rel().SetTargets([frame])
            joint.CreateBody1Rel().SetTargets([wheel])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*offset))
            joint.CreateLocalPos1Attr(Gf.Vec3f(*zero))
    else:
        button = item.name == "button"
        base = body("base", zero, 1.0)
        fixed = UsdPhysics.FixedJoint.Define(stage, "/Asset/fixed")
        fixed.CreateBody1Rel().SetTargets([base])
        shape(
            base,
            "mount",
            (0.12, 0.12, 0.03) if button else (0.4, 0.4, 0.01),
            (0.0, 0.0, -0.05 if button else -0.025),
            steel,
        )
        link = body("slider", zero, 0.04 if button else 0.7)
        shape(link, "cap" if button else "tray", item.size, zero, item.color)
        if not button:
            shape(link, "handle", (0.05, 0.23, 0.04), (-0.255, 0.0, 0.045), item.color)
            for i, sign in enumerate((-1, 1)):
                shape(link, "rim" + str(i), (0.48, 0.015, 0.06), (0.0, sign * 0.24, 0.05), steel)
        name, _, axis, lo, hi = item.joints[0]
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/Asset/" + name)
        joint.CreateBody0Rel().SetTargets([base])
        joint.CreateBody1Rel().SetTargets([link])
        joint.CreateAxisAttr(axis[-1])
        # Rotate both local frames so opening/pressing increases q along -X/-Z.
        for attr in (joint.CreateLocalRot0Attr(), joint.CreateLocalRot1Attr()):
            attr.Set(Gf.Quatf(0.0, 0.0, 1.0, 0.0))
        joint.CreateLowerLimitAttr(lo)
        joint.CreateUpperLimitAttr(hi)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(700.0 if button else 0.0)
        drive.CreateDampingAttr(4.0 if button else 8.0)
        drive.CreateTargetPositionAttr(0.0)
    stage.GetRootLayer().Save()


def articulation_usd(item):
    digest = hashlib.sha256(Path(__file__).read_bytes() + repr(item).encode()).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "isaaclab-arena/g1"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{item.name}-{digest}.usda"
    if not path.exists():
        with TemporaryDirectory(dir=cache) as directory:
            temp = Path(directory) / path.name
            _write_usd(temp, item)
            temp.replace(path)
    return str(path)


def spawn(item: Item):
    import math

    pose = Pose(item.center, (0.0, 0.0, math.sin(item.yaw / 2), math.cos(item.yaw / 2)))
    if item.joints:
        cls = SpringButton if item.name == "button" else Object
        gains = {"button": (700.0, 4.0), "drawer": (0.0, 8.0), "cart": (0.0, 0.03)}
        kp, kd = gains[item.name]
        actuator = ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=kp, damping=kd)
        return cls(
            name=item.name,
            object_type=ObjectType.ARTICULATION,
            initial_pose=pose,
            usd_path=articulation_usd(item),
            asset_cfg_addon={"actuators": {"passive": actuator}},
        )
    if item.source == "Arena procedural_cube":
        from isaaclab_arena.assets.object_library import ProceduralCube

        return ProceduralCube(name=item.name, prim_path="{ENV_REGEX_NS}/" + item.name, initial_pose=pose)
    movable = item.mass is not None or item.role in ("wall", "clearance", "seat", "obstacle") or item.name == "mat"
    props = dict(
        visual_material=sim.PreviewSurfaceCfg(diffuse_color=item.color),
        collision_props=[sim.UsdPhysicsCollisionCfg(), PhysxCollisionCfg(contact_offset=0.002, rest_offset=0.0)],
    )
    if movable:
        props.update(
            rigid_props=[sim.UsdPhysicsRigidBodyCfg(kinematic_enabled=item.mass is None)],
            mass_props=[sim.MassCfg(mass=item.mass or 1.0)],
        )
    if item.category == "cylinder":
        cfg = sim.CylinderCfg(radius=item.size[0] / 2, height=item.size[2], **props)
    else:
        cfg = sim.CuboidCfg(size=item.size, **props)
    return Object(
        name=item.name, initial_pose=pose, spawner_cfg=cfg, object_type=ObjectType.RIGID if movable else ObjectType.BASE
    )

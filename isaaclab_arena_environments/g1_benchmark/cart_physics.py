# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pushable utility cart physics authoring, friction combine-mode audit, and Phase-2 push verification.

Why the previous 8.5 kg cart moved only ~1.59 mm under ``smoke.py --cart-push``:
1. ``smoke.py`` wrote a 12 N force via ``instantaneous_wrench_composer`` once per 50 Hz control tick
   (20 ms). Because PhysX steps at 200 Hz (decimation=4, ``physics_dt=5 ms``) and clears
   ``instantaneous_wrench_composer`` after a single physics substep, the 12 N force acted for only
   5 ms out of every 20 ms (average force 3.0 N). With ``staticFriction=0.045`` (3.75 N) and
   ``dynamicFriction=0.035`` (2.92 N, deceleration 0.343 m/s^2), each 5 ms pulse imparted only
   ``dv ~ 4.85 mm/s`` which dynamic friction braked back to 0 within the next 14 ms—so every tick
   restarted from rest and crept ~0.05–0.08 mm/tick (~1.59 mm over 20 ticks).
2. Whenever a caster material omits ``PhysxMaterialAPI`` / ``physxMaterial:frictionCombineMode = "min"``
   against a concrete floor (``mu_floor ~ 0.8``), PhysX defaults to ``"average"`` combine mode,
   yielding ``mu_eff = (0.8 + 0.045) / 2 = 0.4225`` and ``F_static = 8.5 * 9.81 * 0.4225 = 35.2 N``,
   which completely blocks a 12–20 N push.

This module defines:
- Explicit ``PhysxRigidBodyMaterialCfg`` and USD ``UsdPhysics.MaterialAPI`` + ``PhysxMaterialAPI``
  with ``frictionCombineMode = "min"`` (``static_friction=0.04``, ``dynamic_friction=0.025``,
  ``restitution=0.0``) on the 4 caster contact pads (~2.1–3.3 N rolling resistance on an 8.5 kg cart,
  independent of floor friction so G1 foot traction is never compromised).
- A dedicated rear ``push_handle`` collider bar at world height ``0.88 m`` so G1's Inspire 5-finger
  hands can cleanly engage and push the cart handle.
- ``verify_cart_push()`` using ``permanent_wrench_composer`` for Phase-2 GPU verification that a
  sustained 15–20 N push accelerates the cart > 0.9 m and coasts stably to rest inside the goal zone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

CART_MASS_KG = 8.5
GRAVITY_M_S2 = 9.81
CART_SIZE_M = (0.854, 0.412, 0.907)
CART_START_X_M = 0.98
CART_GOAL_X_M = 2.0

# Low rolling-resistance caster pad parameters (~3.34 N static breakaway, ~2.08 N dynamic rolling).
CASTER_STATIC_FRICTION = 0.04
CASTER_DYNAMIC_FRICTION = 0.025
CASTER_RESTITUTION = 0.0
CASTER_FRICTION_COMBINE_MODE = "min"
CASTER_RESTITUTION_COMBINE_MODE = "min"

# Rear push-handle collider bar at real utility-cart handle height (~0.88 m), facing G1 (-X end).
PUSH_HANDLE_HEIGHT_M = 0.88
PUSH_HANDLE_X_LOCAL_M = -0.41
PUSH_HANDLE_SIZE_M = (0.04, 0.40, 0.04)

CASTER_NAMES = ("caster0_0", "caster0_1", "caster1_0", "caster1_1")
CONCRETE_FLOOR_STATIC_FRICTION = 0.80


@dataclass(frozen=True)
class CartPushDiagnosis:
    """Analytical rolling-resistance and push-response summary for an 8.5 kg cart."""

    mass_kg: float
    static_friction: float
    dynamic_friction: float
    combine_mode: str
    floor_static_friction: float
    effective_static_mu: float
    static_breakaway_n: float
    dynamic_rolling_n: float
    single_substep_pulse_displacement_m: float
    sustained_push_displacement_m: float
    sustained_push_peak_speed_m_s: float
    sustained_push_final_x_m: float
    sustained_push_goal_error_m: float


def caster_material_cfg():
    """Return an Isaac Lab ``PhysxRigidBodyMaterialCfg`` for low-friction cart caster pads."""
    from isaaclab.sim import PhysxRigidBodyMaterialCfg

    return PhysxRigidBodyMaterialCfg(
        static_friction=CASTER_STATIC_FRICTION,
        dynamic_friction=CASTER_DYNAMIC_FRICTION,
        restitution=CASTER_RESTITUTION,
        friction_combine_mode=CASTER_FRICTION_COMBINE_MODE,
        restitution_combine_mode=CASTER_RESTITUTION_COMBINE_MODE,
    )


def _apply_collision(shape: UsdGeom.Gprim) -> None:
    shape.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    for key, value in (("contactOffset", 0.002), ("restOffset", 0.0)):
        shape.GetPrim().CreateAttribute("physxCollision:" + key, Sdf.ValueTypeNames.Float).Set(value)


def _define_box(stage: Usd.Stage, parent: Usd.Prim, name: str, size: tuple[float, float, float], center: tuple[float, float, float]) -> Usd.Prim:
    shape = UsdGeom.Cube.Define(stage, parent.GetPath().AppendChild(name))
    shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    _apply_collision(shape)
    return shape.GetPrim()


def author_caster_material(
    stage: Usd.Stage,
    material_path: str = "/Asset/CasterMaterial",
    *,
    static_friction: float = CASTER_STATIC_FRICTION,
    dynamic_friction: float = CASTER_DYNAMIC_FRICTION,
    restitution: float = CASTER_RESTITUTION,
    friction_combine_mode: str = CASTER_FRICTION_COMBINE_MODE,
    restitution_combine_mode: str = CASTER_RESTITUTION_COMBINE_MODE,
) -> UsdShade.Material:
    """Author a USD physics material prim with explicit PhysX ``min`` friction combine mode."""
    mat = UsdShade.Material.Define(stage, material_path)
    prim = mat.GetPrim()
    physics = UsdPhysics.MaterialAPI.Apply(prim)
    physics.CreateStaticFrictionAttr(float(static_friction))
    physics.CreateDynamicFrictionAttr(float(dynamic_friction))
    physics.CreateRestitutionAttr(float(restitution))
    prim.AddAppliedSchema("PhysxMaterialAPI")
    prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(friction_combine_mode)
    prim.CreateAttribute("physxMaterial:restitutionCombineMode", Sdf.ValueTypeNames.Token).Set(restitution_combine_mode)
    return mat


def author_cart_colliders(
    stage: Usd.Stage,
    root: Usd.Prim,
    *,
    size: tuple[float, float, float] = CART_SIZE_M,
    material_path: str | None = None,
) -> UsdShade.Material:
    """Author decks, end frames, rear push-handle bar (z=0.88 m), and 4 min-friction caster pads."""
    _, _, z = size
    mat_path = material_path or str(root.GetPath().AppendChild("CasterMaterial"))
    mat = author_caster_material(stage, mat_path)

    for i, h in enumerate((0.16, 0.84)):
        _define_box(stage, root, f"deck{i}", (0.8, 0.412, 0.12), (-0.026, 0.0, h - z / 2))
    for i, u in enumerate((-1, 1)):
        _define_box(stage, root, f"end{i}", (0.04, 0.4, 0.7), (0.37 * u - 0.026, 0.0, 0.5 - z / 2))
        for j, v in enumerate((-1, 1)):
            caster = _define_box(
                stage,
                root,
                f"caster{i}_{j}",
                (0.062, 0.026, 0.10),
                (0.295 * u + 0.01, 0.178 * v, 0.05 - z / 2),
            )
            UsdShade.MaterialBindingAPI.Apply(caster).Bind(mat, materialPurpose="physics")

    # Distinct rear push-handle bar at world z ~ 0.88 m for clean Inspire hand engagement.
    _define_box(
        stage,
        root,
        "push_handle",
        PUSH_HANDLE_SIZE_M,
        (PUSH_HANDLE_X_LOCAL_M, 0.0, PUSH_HANDLE_HEIGHT_M - z / 2),
    )
    return mat


def build_pushable_cart_usd(
    output_path: str | Path | None = None,
    *,
    size: tuple[float, float, float] = CART_SIZE_M,
    mass_kg: float = CART_MASS_KG,
) -> Usd.Stage:
    """Build a standalone USD stage for the pushable cart with min-friction casters and handle."""
    stage = Usd.Stage.CreateNew(str(output_path)) if output_path is not None else Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(float(mass_kg))
    author_cart_colliders(stage, root, size=size)
    if output_path is not None:
        stage.GetRootLayer().Save()
    return stage


def _prim_has_schema(prim: Usd.Prim, schema_name: str) -> bool:
    if schema_name in prim.GetAppliedSchemas():
        return True
    list_op = prim.GetMetadata("apiSchemas")
    if list_op is None:
        return False
    return schema_name in list_op.GetAddedOrExplicitItems()


def inspect_cart_physics_usd(
    stage_or_path: Usd.Stage | str | Path,
    *,
    cart_height_m: float = CART_SIZE_M[2],
    floor_static_friction: float = CONCRETE_FLOOR_STATIC_FRICTION,
) -> dict:
    """Audit a cart USD stage for mass, caster physics material, combine mode, and handle collider."""
    stage = stage_or_path if isinstance(stage_or_path, Usd.Stage) else Usd.Stage.Open(str(stage_or_path))
    root = stage.GetDefaultPrim()
    mass_kg = float(UsdPhysics.MassAPI(root).GetMassAttr().Get())

    mat_prim = stage.GetPrimAtPath(root.GetPath().AppendChild("CasterMaterial"))
    mat_api = UsdPhysics.MaterialAPI(mat_prim)
    static_mu = float(mat_api.GetStaticFrictionAttr().Get())
    dynamic_mu = float(mat_api.GetDynamicFrictionAttr().Get())
    restitution_attr = mat_api.GetRestitutionAttr()
    restitution = float(restitution_attr.Get()) if restitution_attr.HasAuthoredValue() else None
    combine_attr = mat_prim.GetAttribute("physxMaterial:frictionCombineMode")
    combine_mode = str(combine_attr.Get()) if combine_attr and combine_attr.HasAuthoredValue() else "average"
    rest_combine_attr = mat_prim.GetAttribute("physxMaterial:restitutionCombineMode")
    rest_combine_mode = (
        str(rest_combine_attr.Get()) if rest_combine_attr and rest_combine_attr.HasAuthoredValue() else None
    )

    bound_casters = []
    for name in CASTER_NAMES:
        cprim = stage.GetPrimAtPath(root.GetPath().AppendChild(name))
        if not cprim.IsValid():
            continue
        rel = cprim.GetRelationship("material:binding:physics")
        targets = [str(t) for t in rel.GetTargets()] if rel else []
        if str(mat_prim.GetPath()) in targets:
            bound_casters.append(name)

    handle_prim = stage.GetPrimAtPath(root.GetPath().AppendChild("push_handle"))
    has_push_handle = handle_prim.IsValid() and handle_prim.HasAPI(UsdPhysics.CollisionAPI)
    handle_world_z = None
    if has_push_handle:
        t = handle_prim.GetAttribute("xformOp:translate").Get()
        handle_world_z = float(t[2]) + cart_height_m / 2.0

    normal_n = mass_kg * GRAVITY_M_S2
    eff_mu_min = min(static_mu, floor_static_friction)
    eff_mu_avg = 0.5 * (static_mu + floor_static_friction)
    eff_mu = eff_mu_min if combine_mode == "min" else eff_mu_avg
    return {
        "mass_kg": mass_kg,
        "caster_material_path": str(mat_prim.GetPath()),
        "static_friction": static_mu,
        "dynamic_friction": dynamic_mu,
        "restitution": restitution,
        "friction_combine_mode": combine_mode,
        "restitution_combine_mode": rest_combine_mode,
        "has_physx_material_api": _prim_has_schema(mat_prim, "PhysxMaterialAPI"),
        "bound_casters": bound_casters,
        "has_push_handle": has_push_handle,
        "push_handle_world_z_m": handle_world_z,
        "rolling_static_force_n": eff_mu * normal_n,
        "rolling_dynamic_force_n": min(dynamic_mu, floor_static_friction) * normal_n
        if combine_mode == "min"
        else 0.5 * (dynamic_mu + floor_static_friction) * normal_n,
        "static_force_if_average_n": eff_mu_avg * normal_n,
    }


def diagnose_cart_push_dynamics(
    *,
    mass_kg: float = CART_MASS_KG,
    static_friction: float = CASTER_STATIC_FRICTION,
    dynamic_friction: float = CASTER_DYNAMIC_FRICTION,
    combine_mode: str = CASTER_FRICTION_COMBINE_MODE,
    floor_static_friction: float = CONCRETE_FLOOR_STATIC_FRICTION,
    pulse_force_n: float = 12.0,
    pulse_ticks: int = 20,
    sustained_force_n: float = 16.5,
    sustained_duration_s: float = 0.40,
    control_dt: float = 0.02,
    decimation: int = 4,
    start_x_m: float = CART_START_X_M,
    goal_x_m: float = CART_GOAL_X_M,
) -> CartPushDiagnosis:
    """Compute exact 1D Coulomb-friction response for pulsed vs sustained cart pushes."""
    physics_dt = control_dt / decimation
    normal_n = mass_kg * GRAVITY_M_S2
    if combine_mode == "min":
        mu_s = min(static_friction, floor_static_friction)
        mu_d = min(dynamic_friction, floor_static_friction)
    else:
        mu_s = 0.5 * (static_friction + floor_static_friction)
        mu_d = 0.5 * (dynamic_friction + floor_static_friction)
    f_static = mu_s * normal_n
    f_dynamic = mu_d * normal_n

    def simulate(total_ticks: int, force_schedule) -> tuple[float, float]:
        x = 0.0
        v = 0.0
        peak_v = 0.0
        for tick in range(total_ticks):
            for sub in range(decimation):
                f_ext = force_schedule(tick, sub)
                if abs(v) < 1e-9:
                    if abs(f_ext) <= f_static:
                        a = 0.0
                    else:
                        sign = 1.0 if f_ext > 0.0 else -1.0
                        a = (f_ext - sign * f_dynamic) / mass_kg
                else:
                    sign = 1.0 if v > 0.0 else -1.0
                    a = (f_ext - sign * f_dynamic) / mass_kg
                v_next = v + a * physics_dt
                if v != 0.0 and v * v_next < 0.0 and abs(f_ext) <= f_static:
                    # Stopped by Coulomb friction partway through this substep.
                    t_stop = abs(v / a)
                    x += 0.5 * v * t_stop
                    v = 0.0
                else:
                    x += 0.5 * (v + v_next) * physics_dt
                    v = v_next
                peak_v = max(peak_v, abs(v))
        return x, peak_v

    pulse_disp, _ = simulate(
        pulse_ticks + 25,
        lambda tick, sub: pulse_force_n if (tick < pulse_ticks and sub == 0) else 0.0,
    )
    sustained_ticks = round(sustained_duration_s / control_dt)
    sustained_disp, peak_v = simulate(
        sustained_ticks + 250,
        lambda tick, _sub: sustained_force_n if tick < sustained_ticks else 0.0,
    )
    final_x = start_x_m + sustained_disp
    return CartPushDiagnosis(
        mass_kg=mass_kg,
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
        combine_mode=combine_mode,
        floor_static_friction=floor_static_friction,
        effective_static_mu=mu_s,
        static_breakaway_n=f_static,
        dynamic_rolling_n=f_dynamic,
        single_substep_pulse_displacement_m=pulse_disp,
        sustained_push_displacement_m=sustained_disp,
        sustained_push_peak_speed_m_s=peak_v,
        sustained_push_final_x_m=final_x,
        sustained_push_goal_error_m=abs(final_x - goal_x_m),
    )


def verify_cart_push(
    env,
    *,
    push_force_n: float = 16.5,
    push_duration_s: float = 0.40,
    settle_duration_s: float = 3.5,
    start_delay_s: float = 0.20,
    env_id: int = 0,
    step_fn=None,
) -> dict:
    """Apply a realistic sustained force via ``permanent_wrench_composer`` and verify cart coast-to-park.

    Designed for Phase-2 GPU verification of ``g1_push_cart_forward`` (and CPU unit tests with a
    compatible mock environment). Unlike ``instantaneous_wrench_composer``, ``permanent_wrench_composer``
    applies the push force across every physics substep within each control tick until ``reset()`` is
    called, then lets the cart coast under caster rolling friction into the goal zone.
    """
    world = getattr(env, "unwrapped", env)
    cart = world.scene["cart"]
    dt = float(world.step_dt)
    start_tick = round(start_delay_s / dt)
    push_ticks = max(1, round(push_duration_s / dt))
    end_push_tick = start_tick + push_ticks
    total_ticks = end_push_tick + max(1, round(settle_duration_s / dt))

    def _step():
        if step_fn is not None:
            step_fn(env)
        else:
            action = torch.zeros(env.action_space.shape, device=world.device)
            env.step(action)

    def _cart_state():
        pose = world.arena_world.get_pose_e("cart")[env_id]
        vel = cart.data.root_link_lin_vel_w.torch[env_id]
        x = float(pose[0].item())
        y = float(pose[1].item())
        qx, qy = float(pose[3].item()), float(pose[4].item())
        upright_cos = 1.0 - 2.0 * (qx * qx + qy * qy)
        speed = float(vel.norm().item())
        return x, y, speed, upright_cos

    x0, y0, _, _ = _cart_state()
    goal_xy = (
        tuple(world.g1_benchmark.item("goal").center[:2])
        if hasattr(world, "g1_benchmark")
        else (CART_GOAL_X_M, 0.0)
    )
    force_tensor = torch.tensor([[[float(push_force_n), 0.0, 0.0]]], device=world.device, dtype=torch.float32)

    peak_speed = 0.0
    min_upright = 1.0
    parked_ticks = 0
    wrench_active = False

    try:
        for tick in range(total_ticks):
            if tick == start_tick:
                cart.permanent_wrench_composer.set_forces_and_torques_index(forces=force_tensor, is_global=True)
                wrench_active = True
            elif tick == end_push_tick and wrench_active:
                cart.permanent_wrench_composer.reset()
                wrench_active = False
            _step()
            x, y, speed, upright_cos = _cart_state()
            peak_speed = max(peak_speed, speed)
            min_upright = min(min_upright, upright_cos)
            goal_dist = ((x - goal_xy[0]) ** 2 + (y - goal_xy[1]) ** 2) ** 0.5
            if goal_dist < 0.15 and speed < 0.1 and upright_cos > 0.95:
                parked_ticks += 1
            else:
                parked_ticks = 0
    finally:
        if wrench_active:
            cart.permanent_wrench_composer.reset()

    x_end, y_end, final_speed, final_upright = _cart_state()
    displacement = ((x_end - x0) ** 2 + (y_end - y0) ** 2) ** 0.5
    goal_distance = ((x_end - goal_xy[0]) ** 2 + (y_end - goal_xy[1]) ** 2) ** 0.5
    passed = (
        displacement > 0.9
        and goal_distance < 0.15
        and final_speed < 0.1
        and min_upright > 0.95
        and parked_ticks >= 20
    )
    return {
        "push_force_n": float(push_force_n),
        "push_duration_s": float(push_duration_s),
        "start_xy_m": (x0, y0),
        "end_xy_m": (x_end, y_end),
        "displacement_m": displacement,
        "peak_speed_m_s": peak_speed,
        "final_speed_m_s": final_speed,
        "min_upright_cos": min_upright,
        "final_upright_cos": final_upright,
        "goal_distance_m": goal_distance,
        "parked_ticks": parked_ticks,
        "passed": passed,
    }

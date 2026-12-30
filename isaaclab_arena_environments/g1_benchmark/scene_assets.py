# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-authored OpenUSD scene overlays, diverse room architectures, and realistic fixtures for g1_benchmark.

All helpers in this module are pure-CPU OpenUSD (``pxr``) builders that write content-addressed
USDs under ``$XDG_CACHE_HOME/isaaclab-arena/g1/``. They use only curated revision-pinned SimReady
Central packages, IsaacLab-Arena Nucleus assets, and procedural ``OmniSurface.mdl`` PBR materials.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# ---------------------------------------------------------------------------
# Curated 4-environment assignment & diverse payload map across all 20 tasks
# ---------------------------------------------------------------------------

TASK_ENVIRONMENTS: dict[str, str] = {
    # 1. Warehouse / Industrial (Galileo locomanip + cleaned Galileo industrial bay)
    "galileo_g1_locomanip_pick_and_place": "warehouse_galileo",
    "g1_box_lift_floor": "warehouse",
    "g1_push_cart_forward": "warehouse",
    "g1_obstacle_slalom": "warehouse",
    "g1_async_dynamic_obstacle": "warehouse",
    # 2. Home / Living Room (warm residential walls, ceiling, baseboards, rug; no duplicate chair)
    "g1_halo_door": "home",
    "g1_halo_goto": "home",
    "g1_halo_push": "home",
    "g1_halo_crouch": "home",
    "g1_halo_sit": "home",
    # 3. Kitchen / Dining (axis-aligned Arena KitchenBackground with island, stove, fridge, ceiling lights)
    "g1_pick_place_local": "kitchen",
    "g1_clutter_pick": "kitchen",
    "g1_drawer_open_pick": "kitchen",
    "g1_room_transfer": "kitchen",
    "g1_async_moving_target": "kitchen",
    # 4. Workshop / Lab Workbench (enclosed epoxy/slate workshop + Arena SimReadyCentralWorkbench)
    "g1_press_button": "workshop",
    "g1_push_button_fetch": "workshop",
    "g1_lift_object": "workshop",
    "g1_bimanual_box": "workshop",
    "g1_shelf_height": "workshop",
}

# Diverse single-rigid-body SimReady payload recommendations (replaces 9 identical soda cans).
# Each entry maps task name -> (manifest_key, recommended_size_m, recommended_mass_kg).
TASK_PAYLOAD_RECOMMENDATIONS: dict[str, tuple[str, tuple[float, float, float], float]] = {
    "g1_lift_object": ("wood_block", (0.055, 0.100, 0.095), 0.25),
    "g1_pick_place_local": ("mug", (0.088, 0.122, 0.090), 0.30),
    "g1_clutter_pick": ("soup_can", (0.072, 0.072, 0.110), 0.35),
    "g1_drawer_open_pick": ("ketchup_bottle", (0.053, 0.086, 0.155), 0.30),
    "g1_room_transfer": ("cup", (0.076, 0.076, 0.108), 0.25),
    "g1_async_moving_target": ("canned_food", (0.076, 0.076, 0.108), 0.32),
    "g1_push_button_fetch": ("can", (0.066, 0.066, 0.110), 0.30),
    "g1_shelf_height": ("snack_box", (0.056, 0.098, 0.130), 0.28),
    "g1_obstacle_slalom": ("toy_block", (0.062, 0.062, 0.115), 0.25),
    "g1_async_dynamic_obstacle": ("soup_can", (0.074, 0.074, 0.112), 0.32),
    "g1_bimanual_box": ("crate_small", (0.210, 0.360, 0.160), 1.80),
    "g1_box_lift_floor": ("box_sealed", (0.302, 0.152, 0.205), 1.50),
}

# Verified non-colliding clear floor footprints for each environment (world XY meters, floor Z=0.0).
ENVIRONMENT_CLEAR_BOUNDS_M: dict[str, dict[str, tuple[float, float] | float]] = {
    "warehouse": {"x": (-4.10, 4.90), "y": (-1.70, 1.70), "floor_z": 0.0, "ceiling_z": 2.95},
    "kitchen": {"x": (-4.00, 3.50), "y": (-1.80, 1.40), "floor_z": 0.0, "ceiling_z": 2.49},
    "home": {"x": (-4.60, 4.60), "y": (-4.60, 4.60), "floor_z": 0.0, "ceiling_z": 3.10},
    "workshop": {"x": (-4.60, 4.60), "y": (-4.60, 2.80), "floor_z": 0.0, "ceiling_z": 3.20},
}

# Galileo shelf middle-tier top is -0.03185 m; brown_box half-height is 0.1000 m.
GALILEO_SHELF_TOP_Z_M = -0.03185
GALILEO_BROWN_BOX_RECOMMENDED_Z_M = 0.0682  # -0.03185 + 0.1000 + 0.00005

# storage_shelf_basic_b01 measured native deck top heights (m) and overall bbox height.
SHELF_B01_TIER_TOPS_M: tuple[float, ...] = (0.2570, 0.6620, 1.0670, 1.4720, 1.8770)
SHELF_B01_DECK_THICKNESS_M = 0.0268
SHELF_B01_TARGET_TIER_INDEX = 2  # Tier 2 at 1.0670 m (cavity above: 0.378 m)
SHELF_B01_NATIVE_SIZE_M: tuple[float, float, float] = (0.5120, 1.5120, 2.0299)

# traffic_cone.usd measured taper profile: (z_min, z_max, radius_m) in native 0.80 m height.
CONE_NATIVE_HEIGHT_M = 0.80
CONE_NATIVE_BASE_HALF_XY_M = 0.215
CONE_TAPER_RINGS_NATIVE: tuple[tuple[float, float, float], ...] = (
    (0.055, 0.110, 0.155),
    (0.110, 0.210, 0.130),
    (0.210, 0.330, 0.115),
    (0.330, 0.450, 0.098),
    (0.450, 0.570, 0.081),
    (0.570, 0.690, 0.064),
    (0.690, 0.800, 0.047),
)


# ---------------------------------------------------------------------------
# Cache & Material Utilities
# ---------------------------------------------------------------------------


def _cache_dir() -> Path:
    directory = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "isaaclab-arena/g1"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _cached_usd(stem: str, key_obj: Any, builder: Callable[[Path], None], ext: str = ".usda") -> str:
    """Build and atomically cache a deterministic CPU-authored USD."""
    digest = hashlib.sha256(
        Path(__file__).read_bytes() + repr(key_obj).encode("utf-8")
    ).hexdigest()[:20]
    directory = _cache_dir()
    target = directory / f"{stem}-{digest}{ext}"
    if not target.exists():
        with TemporaryDirectory(dir=directory) as tmp:
            dest = Path(tmp) / target.name
            builder(dest)
            dest.replace(target)
    return str(target)


def _new_stage(path: Path) -> tuple[Usd.Stage, Usd.Prim]:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    return stage, root


def define_omnisurface(stage: Usd.Stage, path: str, **kw: Any) -> UsdShade.Material:
    """Author a UV-free OmniSurface.mdl material prim (same shader contract as robot_visuals.py)."""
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
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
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


def _apply_collider(
    shape: UsdGeom.Gprim, *, invisible: bool = True, contact_offset: float = 0.002, rest_offset: float = 0.0
) -> None:
    if invisible:
        shape.CreateVisibilityAttr("invisible")
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(contact_offset))
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(rest_offset))


def _box_prim(
    stage: Usd.Stage,
    path: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    material: UsdShade.Material | None = None,
    *,
    collide: bool = False,
    invisible: bool = False,
) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    if collide:
        _apply_collider(cube, invisible=invisible)
    return cube


def _strip_physics_under(prim: Usd.Prim) -> None:
    """Remove all physics APIs and deactivate joints under a visual-only sub-hierarchy."""
    for p in Usd.PrimRange(prim):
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


def _simready_manifest() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("simready_assets.json").read_text())


def _resolve_simready_url(key: str) -> str:
    from isaaclab_arena.assets.sources.simready_central import SimReadyCentralUsdSource

    return SimReadyCentralUsdSource(_simready_manifest()[key]["url"]).to_local_usd_path()


# ---------------------------------------------------------------------------
# P0: Galileo Locomanip Clean Overlay (drill kinematic lock + flat shelf deck)
# ---------------------------------------------------------------------------


def clean_galileo_locomanip_usd(source_usd_url: str | None = None) -> str:
    """Return a cached USD overlay over ``galileo_locomanip.usd`` fixing drill topple & shelf drift.

    Fixes applied non-destructively in a sublayering overlay:
    1. ``/Lab/TaskAssets/power_drill_physics``: set ``physics:kinematicEnabled = True`` and lift
       local Z by ``+1.7 mm`` (``0.622383 -> 0.624083``) to eliminate the ``1.68 mm`` initial table
       interpenetration that caused the drill to fall at ``1.00-1.20 s``.
    2. ``/Lab/TaskAssets/table/Geometry/sm_tabletop_a01_01``: set ``physics:kinematicEnabled = True``
       so the destination table cannot shift or recoil.
    3. ``/Lab/TaskAssets/shelf/.../SM_OpenIndustrialSteelShelving_A01_Shelf``: disable its stale
       90-deg-rotated ``convexDecomposition`` collider and add 3 exact flat ``UsdGeom.Cube`` deck
       colliders matching the measured shelf planes (middle tier world Z top = ``-0.03185 m``).
    """
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

    url = source_usd_url or (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/galileo_locomanip/galileo_locomanip.usd"
    )
    source_local = retrieve_file_path(url)

    def _build(dest: Path) -> None:
        stage = Usd.Stage.CreateNew(str(dest))
        stage.GetRootLayer().subLayerPaths.append(source_local)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        lab = stage.OverridePrim("/Lab")
        stage.SetDefaultPrim(lab)

        # 1. Kinematic-lock power_drill_physics and clear 1.68 mm table penetration.
        drill = stage.OverridePrim("/Lab/TaskAssets/power_drill_physics")
        UsdPhysics.RigidBodyAPI.Apply(drill).CreateKinematicEnabledAttr(True)
        drill_t = drill.GetAttribute("xformOp:translate")
        if drill_t and drill_t.Get() is not None:
            v = drill_t.Get()
            drill_t.Set(Gf.Vec3d(float(v[0]), float(v[1]), float(v[2]) + 0.0017))

        # 2. Kinematic-lock the destination table body.
        table_body = stage.OverridePrim("/Lab/TaskAssets/table/Geometry/sm_tabletop_a01_01")
        UsdPhysics.RigidBodyAPI.Apply(table_body).CreateKinematicEnabledAttr(True)

        # 3. Replace stale 90-deg-rotated convexDecomposition shelf collider with 3 exact flat decks.
        shelf_parent = "/Lab/TaskAssets/shelf/SM_OpenIndustrialSteelShelving_A03_01"
        shelf_mesh = stage.OverridePrim(f"{shelf_parent}/SM_OpenIndustrialSteelShelving_A01_Shelf")
        UsdPhysics.CollisionAPI.Apply(shelf_mesh).CreateCollisionEnabledAttr(False)

        # Shelf parent /Lab/TaskAssets/shelf has translate=(-3.72721126, -1.4, 0), scale=(1, 1.3, 0.75)
        # and SM_OpenIndustrialSteelShelving_A01_Shelf has local translate=(0, 0, 0.08).
        # Under shelf_parent (after parent scale 1, 1.3, 0.75), mesh X=[-0.22815..0.22820],
        # Y=[-0.61111..0.61135], and the 3 measured tier Z intervals in shelf_parent local space are:
        #   world_z = 0.75 * local_z - 0.795  =>  local_z = (world_z + 0.795) / 0.75
        decks = stage.DefinePrim(f"{shelf_parent}/CleanDeckColliders", "Xform")
        tier_world_z = (
            (-0.42004, -0.38180),  # bottom tier
            (-0.07009, -0.03185),  # middle tier (brown_box support: exact top = -0.03185 m)
            (0.65430, 0.69255),  # top tier
        )
        for idx, (wz_lo, wz_hi) in enumerate(tier_world_z):
            lz_lo = (wz_lo + 0.795) / 0.75
            lz_hi = (wz_hi + 0.795) / 0.75
            _box_prim(
                stage,
                f"{decks.GetPath()}/tier_{idx}",
                size=(0.45635, 1.22246, lz_hi - lz_lo),
                center=(0.00003, 0.00012, 0.5 * (lz_lo + lz_hi)),
                collide=True,
                invisible=True,
            )

        assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
        stage.GetRootLayer().Save()

    return _cached_usd("galileo_locomanip_clean", ("galileo_clean_v1", source_local), _build)


# ---------------------------------------------------------------------------
# P1: Diverse Built-In Arena & Procedural Room Environments
# ---------------------------------------------------------------------------


def clean_galileo_industrial_bay_usd(source_usd_url: str | None = None) -> str:
    """Return an axis-aligned industrial warehouse bay wrapping Arena's ``GalileoBackground``.

    - Deactivates ``/Lab/TaskAssets/shelf`` to open a ``3.4 m x 9.0 m`` unobstructed warehouse floor.
    - Deactivates the unmaterialized ``dolly_01`` articulation root & oversized collision cube.
    - Kinematic-locks ``/Lab/BackgroundAssets/bins/small_bin_grid_01/lid``.
    - Rotates ``-90 deg`` about Z and translates by ``(+0.50, -3.85, 0.0)`` so world ``(0, 0, 0)``
      sits centered in the clear floor bay ``X in [-4.10, +4.90]``, ``Y in [-1.70, +1.70]``,
      ``floor Z = 0.000 m``, with warehouse racks/pallets flanking ``Y < -1.70`` and doors/wall along
      ``Y > +1.70``.
    """
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

    url = source_usd_url or (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/galileo_simplified/galileo_simplified.usd"
    )
    source_local = retrieve_file_path(url)

    def _build(dest: Path) -> None:
        stage, root = _new_stage(dest)
        mount = UsdGeom.Xform.Define(stage, "/Asset/WarehouseBay")
        mount.AddTranslateOp().Set(Gf.Vec3d(0.50, -3.85, 0.0))
        mount.AddRotateZOp().Set(-90.0)
        mount.GetPrim().GetReferences().AddReference(source_local)

        # Strip loose dynamics & bogus dolly collider; clear central shelf for industrial floor tasks.
        shelf = stage.GetPrimAtPath("/Asset/WarehouseBay/TaskAssets/shelf")
        if shelf.IsValid():
            shelf.SetActive(False)
        dolly = stage.GetPrimAtPath("/Asset/WarehouseBay/BackgroundAssets/dollies/dolly_01")
        if dolly.IsValid():
            if dolly.HasAPI(UsdPhysics.ArticulationRootAPI):
                dolly.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            dolly_col = stage.GetPrimAtPath("/Asset/WarehouseBay/BackgroundAssets/dollies/dolly_01/Base/Collision")
            if dolly_col.IsValid():
                dolly_col.SetActive(False)
        lid = stage.GetPrimAtPath("/Asset/WarehouseBay/BackgroundAssets/bins/small_bin_grid_01/lid")
        if lid.IsValid():
            UsdPhysics.RigidBodyAPI.Apply(lid).CreateKinematicEnabledAttr(True)

        # Disable Galileo's Floor collider so the benchmark's own flat floor prim remains sole ground.
        gfloor = stage.GetPrimAtPath("/Asset/WarehouseBay/Structure/Floor")
        if gfloor.IsValid() and gfloor.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(gfloor).CreateCollisionEnabledAttr(False)

        assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
        stage.GetRootLayer().Save()

    return _cached_usd("env_warehouse_bay", ("warehouse_bay_v1", source_local), _build)


def clean_kitchen_room_usd(source_usd_url: str | None = None) -> str:
    """Return an axis-aligned modern kitchen/dining room wrapping Arena's ``KitchenBackground``.

    Overrides the ``+15.21 deg`` root rotation authored on ``/kitchen`` in ``kitchen_background.usd``
    back to ``0 deg`` and translates by ``(-4.50, +4.20, -0.0090)`` so:
    - Floor sits at exact ``Z = 0.000 m`` (visual only; task ``floor`` provides collision).
    - Ceiling with 5 built-in overhead ``DiskLight`` fixtures sits at ``Z = 2.49 m``.
    - Clear dining/manipulation zone spans ``X in [-4.00, +3.50]``, ``Y in [-1.80, +1.40]``, with
      the kitchen island (``Y in [1.57, 2.20]``), stainless fridge, oven, sink, and cabinets framing
      ``Y > +1.55 m``.
    """
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

    url = source_usd_url or (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/kitchen_background/kitchen_background.usd"
    )
    source_local = retrieve_file_path(url)

    def _build(dest: Path) -> None:
        stage, root = _new_stage(dest)
        mount = UsdGeom.Xform.Define(stage, "/Asset/KitchenRoom")
        mount.AddTranslateOp().Set(Gf.Vec3d(-4.50, 4.20, -0.0090))
        mount.AddRotateZOp().Set(0.0)
        mount.GetPrim().GetReferences().AddReference(source_local)

        # Keep KitchenRoom strictly visual/architectural (zero duplicate floor collider or rigid bodies).
        _strip_physics_under(mount.GetPrim())
        assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
        stage.GetRootLayer().Save()

    return _cached_usd("env_kitchen_room", ("kitchen_room_v2", source_local), _build)


def _add_rect_light(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    width: float,
    height: float,
    intensity: float,
    color_temp_k: float,
) -> UsdLux.RectLight:
    light = UsdLux.RectLight.Define(stage, path)
    light.CreateWidthAttr(float(width))
    light.CreateHeightAttr(float(height))
    light.CreateIntensityAttr(float(intensity))
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(float(color_temp_k))
    light.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    return light


def build_home_room_usd(*, include_rug: bool = True, include_lounge: bool = True) -> str:
    """Return a clean enclosed warm residential Living Room USD (visual-only architectural shell).

    Includes warm linen walls, crisp white baseboards & crown molding, solid ceiling at ``3.10 m``
    (zero bright corner gaps), oak-toned visual floor veneer, recessed warm ceiling lights (3200 K),
    optional SimReady living-room rug (``textileDecor_rug_a01``), and optional perimeter sofa
    (``furniture_couch_a01``). Deliberately omits any duplicate ``guest_seat`` chair so
    ``g1_halo_sit`` has a single unambiguous target chair.
    """
    rug_local = _resolve_simready_url("rug") if include_rug else None
    sofa_local = _resolve_simready_url("sofa") if include_lounge else None

    def _build(dest: Path) -> None:
        stage, root = _new_stage(dest)
        looks = UsdGeom.Scope.Define(stage, "/Asset/Looks").GetPrim()

        mat_wall = define_omnisurface(
            stage, f"{looks.GetPath()}/WarmPlaster", color=(0.82, 0.78, 0.71), diffuse_roughness=0.72, roughness=0.82
        )
        mat_accent = define_omnisurface(
            stage, f"{looks.GetPath()}/AccentWall", color=(0.66, 0.69, 0.67), diffuse_roughness=0.68, roughness=0.78
        )
        mat_trim = define_omnisurface(
            stage, f"{looks.GetPath()}/WhiteTrim", color=(0.91, 0.90, 0.87), roughness=0.38, coat=0.15
        )
        mat_ceiling = define_omnisurface(
            stage, f"{looks.GetPath()}/MatteCeiling", color=(0.90, 0.89, 0.86), diffuse_roughness=0.85, roughness=0.90
        )
        mat_wood = define_omnisurface(
            stage, f"{looks.GetPath()}/WarmOakFloor", color=(0.48, 0.34, 0.21), roughness=0.46, coat=0.18
        )
        mat_bezel = define_omnisurface(
            stage, f"{looks.GetPath()}/LightFrame", color=(0.88, 0.88, 0.86), roughness=0.35, metalness=0.15
        )

        # Room interior spans [-5.0, +5.0] in X and Y, height 3.10 m.
        half, h, thick = 5.0, 3.10, 0.16
        # Floor visual veneer flush at z = 0.0005 (does not collide).
        _box_prim(stage, "/Asset/FloorVeneer", (2 * half, 2 * half, 0.001), (0.0, 0.0, 0.0005), mat_wood)
        # Solid ceiling slab extending past wall thickness so corners never leak light.
        _box_prim(
            stage,
            "/Asset/Ceiling",
            (2 * half + 2 * thick, 2 * half + 2 * thick, 0.14),
            (0.0, 0.0, h + 0.07),
            mat_ceiling,
        )

        # Four walls (overlap at corners by wall thickness -> zero bright corner gaps).
        wall_specs = (
            ("WallNorth", (2 * half + 2 * thick, thick, h), (0.0, half + thick / 2, h / 2), mat_accent),
            ("WallSouth", (2 * half + 2 * thick, thick, h), (0.0, -(half + thick / 2), h / 2), mat_wall),
            ("WallEast", (thick, 2 * half, h), (half + thick / 2, 0.0, h / 2), mat_wall),
            ("WallWest", (thick, 2 * half, h), (-(half + thick / 2), 0.0, h / 2), mat_wall),
        )
        for name, sz, pos, mat in wall_specs:
            _box_prim(stage, f"/Asset/{name}", sz, pos, mat)

        # Baseboards (12 cm tall) & crown molding (8 cm tall) around all 4 walls.
        for label, z_c, bh, bd in (("Baseboard", 0.06, 0.12, 0.022), ("Crown", h - 0.04, 0.08, 0.032)):
            _box_prim(stage, f"/Asset/{label}N", (2 * half, bd, bh), (0.0, half - bd / 2, z_c), mat_trim)
            _box_prim(stage, f"/Asset/{label}S", (2 * half, bd, bh), (0.0, -(half - bd / 2), z_c), mat_trim)
            _box_prim(stage, f"/Asset/{label}E", (bd, 2 * half, bh), (half - bd / 2, 0.0, z_c), mat_trim)
            _box_prim(stage, f"/Asset/{label}W", (bd, 2 * half, bh), (-(half - bd / 2), 0.0, z_c), mat_trim)

        # Motivated recessed warm ceiling panel lights (3200 K).
        for idx, (lx, ly) in enumerate(((-2.0, -1.8), (2.0, -1.8), (-2.0, 1.8), (2.0, 1.8))):
            _box_prim(stage, f"/Asset/LightTrim_{idx}", (0.85, 0.85, 0.02), (lx, ly, h - 0.01), mat_bezel)
            _add_rect_light(stage, f"/Asset/CeilingLight_{idx}", (lx, ly, h - 0.025), 0.78, 0.78, 2200.0, 3200.0)

        # SimReady area rug (visual-only, flush on floor under center/living zone).
        if rug_local is not None:
            rug = UsdGeom.Xform.Define(stage, "/Asset/AreaRug")
            rug.AddTranslateOp().Set(Gf.Vec3d(0.8, 0.2, 0.001))
            rug.AddScaleOp().Set(Gf.Vec3f(2.6, 2.4, 0.45))  # ~2.0 x 2.6 m, ~4 mm thick
            rug.GetPrim().GetReferences().AddReference(rug_local)
            _strip_physics_under(rug.GetPrim())

        # Perimeter living-room sofa along the north accent wall (completely clear of HALO tasks).
        if sofa_local is not None:
            sofa = UsdGeom.Xform.Define(stage, "/Asset/PerimeterSofa")
            sofa.AddTranslateOp().Set(Gf.Vec3d(2.6, 4.30, 0.0))
            sofa.AddRotateZOp().Set(-90.0)
            sofa.GetPrim().GetReferences().AddReference(sofa_local)
            _strip_physics_under(sofa.GetPrim())

        assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
        stage.GetRootLayer().Save()

    return _cached_usd("env_home_room", ("home_room_v1", include_rug, include_lounge, rug_local, sofa_local), _build)


def build_workshop_room_usd(*, include_workbench: bool = True) -> str:
    """Return a clean enclosed Robotics Workshop / Lab Room USD (visual-only shell).

    Features two-tone slate wainscoting + off-white upper walls, brushed steel baseboards, matte
    epoxy floor finish, solid ceiling at ``3.20 m`` with linear 4800 K overhead LED light panels,
    and an optional Arena ``SimReadyCentralWorkbench`` placed cleanly against the north wall
    (``y = +3.35 m``, completely clear of task tables and G1).
    """
    workbench_local = None
    if include_workbench:
        from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

        wb_url = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/workbench/workbench.usda"
        workbench_local = retrieve_file_path(wb_url)

    def _build(dest: Path) -> None:
        stage, root = _new_stage(dest)
        looks = UsdGeom.Scope.Define(stage, "/Asset/Looks").GetPrim()

        mat_upper = define_omnisurface(
            stage, f"{looks.GetPath()}/LabUpperWall", color=(0.76, 0.78, 0.80), diffuse_roughness=0.65, roughness=0.75
        )
        mat_lower = define_omnisurface(
            stage, f"{looks.GetPath()}/SlateWainscot", color=(0.24, 0.28, 0.33), diffuse_roughness=0.55, roughness=0.62
        )
        mat_steel = define_omnisurface(
            stage, f"{looks.GetPath()}/BrushedSteel", color=(0.45, 0.48, 0.52), metalness=0.75, roughness=0.35
        )
        mat_ceiling = define_omnisurface(
            stage, f"{looks.GetPath()}/LabCeiling", color=(0.82, 0.84, 0.86), diffuse_roughness=0.80, roughness=0.86
        )
        mat_epoxy = define_omnisurface(
            stage, f"{looks.GetPath()}/EpoxyFloor", color=(0.34, 0.37, 0.40), roughness=0.42, coat=0.22
        )

        half, h, thick = 5.0, 3.20, 0.16
        wainscot_h = 1.10
        _box_prim(stage, "/Asset/EpoxyFloorVeneer", (2 * half, 2 * half, 0.001), (0.0, 0.0, 0.0005), mat_epoxy)
        _box_prim(
            stage,
            "/Asset/Ceiling",
            (2 * half + 2 * thick, 2 * half + 2 * thick, 0.14),
            (0.0, 0.0, h + 0.07),
            mat_ceiling,
        )

        for name, sz, pos in (
            ("WallNorth", (2 * half + 2 * thick, thick, h), (0.0, half + thick / 2, h / 2)),
            ("WallSouth", (2 * half + 2 * thick, thick, h), (0.0, -(half + thick / 2), h / 2)),
            ("WallEast", (thick, 2 * half, h), (half + thick / 2, 0.0, h / 2)),
            ("WallWest", (thick, 2 * half, h), (-(half + thick / 2), 0.0, h / 2)),
        ):
            _box_prim(stage, f"/Asset/{name}", sz, pos, mat_upper)

        # Slate lower wainscoting + brushed steel chair rail & baseboard.
        w_d = 0.016
        for tag, sz, pos in (
            ("N", (2 * half, w_d, wainscot_h), (0.0, half - w_d / 2, wainscot_h / 2)),
            ("S", (2 * half, w_d, wainscot_h), (0.0, -(half - w_d / 2), wainscot_h / 2)),
            ("E", (w_d, 2 * half, wainscot_h), (half - w_d / 2, 0.0, wainscot_h / 2)),
            ("W", (w_d, 2 * half, wainscot_h), (-(half - w_d / 2), 0.0, wainscot_h / 2)),
        ):
            _box_prim(stage, f"/Asset/Wainscot{tag}", sz, pos, mat_lower)
        for tag, sz, pos in (
            ("N", (2 * half, 0.028, 0.045), (0.0, half - 0.014, wainscot_h)),
            ("S", (2 * half, 0.028, 0.045), (0.0, -(half - 0.014), wainscot_h)),
            ("E", (0.028, 2 * half, 0.045), (half - 0.014, 0.0, wainscot_h)),
            ("W", (0.028, 2 * half, 0.045), (-(half - 0.014), 0.0, wainscot_h)),
        ):
            _box_prim(stage, f"/Asset/Rail{tag}", sz, pos, mat_steel)

        # Linear overhead workshop LED panels (4800 K neutral daylight).
        for idx, ly in enumerate((-2.2, 0.0, 2.2)):
            for j, lx in enumerate((-2.0, 2.0)):
                _box_prim(stage, f"/Asset/LedFrame_{idx}_{j}", (1.60, 0.36, 0.03), (lx, ly, h - 0.015), mat_steel)
                _add_rect_light(stage, f"/Asset/LedLight_{idx}_{j}", (lx, ly, h - 0.035), 1.50, 0.30, 2600.0, 4800.0)

        # Arena SimReadyCentralWorkbench along the north wall (visual backdrop, facing -Y).
        if workbench_local is not None:
            wb = UsdGeom.Xform.Define(stage, "/Asset/BackdropWorkbench")
            wb.AddTranslateOp().Set(Gf.Vec3d(0.4, 3.65, 0.0))
            wb.AddRotateZOp().Set(-90.0)
            wb.AddScaleOp().Set(Gf.Vec3f(1.22, 1.22, 1.22))  # ~0.81 m bench height, realistic adult scale
            wb.GetPrim().GetReferences().AddReference(workbench_local)
            _strip_physics_under(wb.GetPrim())

        assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
        stage.GetRootLayer().Save()

    return _cached_usd("env_workshop_room", ("workshop_room_v1", include_workbench, workbench_local), _build)


# ---------------------------------------------------------------------------
# P1/P2: Real Multi-Tier Shelf, Crouch Clearance Gantry, Cone Taper, Drawer Bar, Realistic Mats
# ---------------------------------------------------------------------------


def shelf_size_for_height(shelf_height: float) -> tuple[float, float, float]:
    """Compute realistic overall ``(x, y, z)`` size for ``storage_shelf_basic_b01`` so Tier 2 sits at ``shelf_height``."""
    z_scale = shelf_height / SHELF_B01_TIER_TOPS_M[SHELF_B01_TARGET_TIER_INDEX]
    return (SHELF_B01_NATIVE_SIZE_M[0], SHELF_B01_NATIVE_SIZE_M[1], SHELF_B01_NATIVE_SIZE_M[2] * z_scale)


def add_shelf_colliders(
    stage: Usd.Stage,
    root: Usd.Prim,
    size_xyz: tuple[float, float, float],
) -> None:
    """Author exact 5-tier deck + 4 corner-post colliders for ``storage_shelf_basic_b01`` in centered ``/Asset`` frame."""
    sx, sy, sz = (size_xyz[i] / SHELF_B01_NATIVE_SIZE_M[i] for i in range(3))
    z_half = size_xyz[2] / 2.0

    # 5 horizontal steel decks (leaving clean open shelf cavities between every tier).
    deck_x = 0.500 * sx
    deck_y = 1.480 * sy
    deck_t = SHELF_B01_DECK_THICKNESS_M * sz
    for idx, native_top in enumerate(SHELF_B01_TIER_TOPS_M):
        top_local = native_top * sz - z_half
        _box_prim(
            stage,
            f"{root.GetPath()}/deck_{idx}",
            size=(deck_x, deck_y, deck_t),
            center=(0.0, 0.0, top_local - deck_t / 2.0),
            collide=True,
            invisible=True,
        )

    # 4 corner upright steel posts (43.2 x 41.5 mm native).
    post_x, post_y = 0.0432 * sx, 0.0415 * sy
    for idx, (ux, uy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        _box_prim(
            stage,
            f"{root.GetPath()}/post_{idx}",
            size=(post_x, post_y, size_xyz[2]),
            center=(ux * 0.2184 * sx, uy * 0.7193 * sy, 0.0),
            collide=True,
            invisible=True,
        )


def build_clearance_gantry_usd(
    width: float = 1.40,
    depth: float = 0.65,
    clearance_z: float = 1.02,
    beam_height: float = 0.14,
) -> str:
    """Build a proportionally realistic industrial steel crouch-clearance gantry in ``OmniSurface.mdl``.

    Centered in ``/Asset`` with overall height ``H = clearance_z + beam_height`` (so placing the
    prim at ``z = H / 2`` puts the floor baseplates at ``z = 0.0`` and the lintel underside at
    exact ``z = clearance_z`` — e.g. ``1.02 m``, forcing 1.27 m G1 to genuinely crouch ~25 cm).
    Collider prim ``/Asset/top`` matches ``test_instrumented_geometry`` conventions.
    """
    total_h = clearance_z + beam_height

    def _build(dest: Path) -> None:
        stage, root = _new_stage(dest)
        UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(50.0)

        looks = UsdGeom.Scope.Define(stage, "/Asset/Looks").GetPrim()
        mat_steel = define_omnisurface(
            stage, f"{looks.GetPath()}/PowderSteel", color=(0.14, 0.16, 0.19), metalness=0.65, roughness=0.38
        )
        mat_amber = define_omnisurface(
            stage, f"{looks.GetPath()}/SafetyAmber", color=(0.86, 0.56, 0.05), roughness=0.34, coat=0.20
        )
        mat_plate = define_omnisurface(
            stage, f"{looks.GetPath()}/BasePlate", color=(0.25, 0.27, 0.30), metalness=0.80, roughness=0.42
        )

        z_bot = -total_h / 2.0
        post_w = 0.08  # sturdy 80 x 80 mm structural square steel tube posts (NOT 14 mm spindly legs)
        leg_x = width / 2.0 - post_w / 2.0
        leg_y = depth / 2.0 - post_w / 2.0

        # Overhead cross-beam / lintel (visual + exact collider /Asset/top).
        lintel_zc = z_bot + clearance_z + beam_height / 2.0
        _box_prim(stage, "/Asset/VisualLintelCore", (width, depth, beam_height), (0.0, 0.0, lintel_zc), mat_steel)
        # Subtle high-visibility safety-amber front/back clearance fascia strips on lower lintel edge.
        strip_h = min(0.036, beam_height * 0.30)
        for tag, sy in (("Front", -1.0), ("Back", 1.0)):
            _box_prim(
                stage,
                f"/Asset/SafetyFascia{tag}",
                (width - 0.02, 0.008, strip_h),
                (0.0, sy * (depth / 2.0 + 0.004), z_bot + clearance_z + strip_h / 2.0 + 0.004),
                mat_amber,
            )
        # Exact lintel collider named /Asset/top (underside at z_bot + clearance_z).
        _box_prim(stage, "/Asset/top", (width, depth, beam_height), (0.0, 0.0, lintel_zc), collide=True, invisible=True)

        # 4 sturdy corner upright posts + floor baseplates + side tie-bars.
        post_zc = z_bot + clearance_z / 2.0
        for idx, (ux, uy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            px, py = ux * leg_x, uy * leg_y
            _box_prim(stage, f"/Asset/VisualPost_{idx}", (post_w, post_w, clearance_z), (px, py, post_zc), mat_steel)
            _box_prim(stage, f"/Asset/BasePlate_{idx}", (0.14, 0.14, 0.014), (px, py, z_bot + 0.007), mat_plate)
            _box_prim(
                stage,
                f"/Asset/leg{idx}",
                (post_w, post_w, clearance_z),
                (px, py, post_zc),
                collide=True,
                invisible=True,
            )
        # Left/right structural side tie-bars connecting front & back posts at mid-height.
        for idx, ux in enumerate((-1, 1)):
            _box_prim(
                stage,
                f"/Asset/SideBrace_{idx}",
                (0.05, depth - post_w, 0.06),
                (ux * leg_x, 0.0, z_bot + 0.50),
                mat_steel,
            )

        assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
        stage.GetRootLayer().Save()

    return _cached_usd("clearance_gantry", ("gantry_v1", width, depth, clearance_z, beam_height), _build)


def add_tapered_cone_colliders(
    stage: Usd.Stage,
    root: Usd.Prim,
    size_xyz: tuple[float, float, float],
) -> None:
    """Author a square base + 7 stacked tapered cylinder colliders matching ``traffic_cone.usd``."""
    sx = size_xyz[0] / (2.0 * CONE_NATIVE_BASE_HALF_XY_M)
    sy = size_xyz[1] / (2.0 * CONE_NATIVE_BASE_HALF_XY_M)
    sz = size_xyz[2] / CONE_NATIVE_HEIGHT_M
    sr = min(sx, sy)
    z_bot = -size_xyz[2] / 2.0

    # Square weighted rubber base plinth (z = 0.000..0.055 m native).
    base_h = 0.055 * sz
    _box_prim(
        stage,
        f"{root.GetPath()}/cone_base",
        size=(size_xyz[0], size_xyz[1], base_h),
        center=(0.0, 0.0, z_bot + base_h / 2.0),
        collide=True,
        invisible=True,
    )

    # 7 stacked cylinder rings following the exact measured taper up to the tip.
    for idx, (z0, z1, r_native) in enumerate(CONE_TAPER_RINGS_NATIVE):
        h = (z1 - z0) * sz
        zc = z_bot + 0.5 * (z0 + z1) * sz
        cyl = UsdGeom.Cylinder.Define(stage, f"{root.GetPath()}/cone_ring_{idx}")
        cyl.CreateRadiusAttr(float(r_native * sr))
        cyl.CreateHeightAttr(float(h))
        cyl.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(zc)))
        _apply_collider(cyl, invisible=True)


def add_drawer_bar_handle_overlay(
    stage: Usd.Stage,
    drawer_prim_path: str = "/Asset/Geometry/Drawer_1_1",
    *,
    bar_width_m: float = 0.180,
    projection_m: float = 0.038,
    front_y_m: float = -0.240,
    center_z_m: float = 0.859,
) -> Usd.Prim:
    """Attach an ergonomic brushed-steel U-bar pull handle (visual + collider) onto a drawer prim.

    Designed for ``chest_of_drawers.usda`` top drawer ``Drawer_1_1`` (whose native knobs are only
    34 mm wide at ``x = +/-0.194 m``, ``y = -0.240..-0.268 m``, ``z = 0.859 m``). Replacing or
    bridging them with a ``180 mm`` wide bar pull projecting ``38 mm`` toward ``-Y`` gives 3-finger
    and 5-finger hands a clean, hookable grasp target.
    """
    parent = stage.GetPrimAtPath(drawer_prim_path)
    assert parent.IsValid(), f"Drawer prim not found: {drawer_prim_path}"

    # Hide the original small round knobs if present so the bar handle looks clean.
    for side in ("L", "R"):
        knob = stage.GetPrimAtPath(f"{drawer_prim_path}/Drawer_1_1_Handle_{side}")
        if knob.IsValid():
            knob.SetActive(False)

    handle_root = UsdGeom.Xform.Define(stage, f"{drawer_prim_path}/BarHandle").GetPrim()
    mat = define_omnisurface(
        stage, f"{handle_root.GetPath()}/BrushedSteel", color=(0.56, 0.58, 0.60), metalness=0.88, roughness=0.26
    )

    bar_t = 0.014  # 14 mm square/chamfered bar cross-section
    bar_y = front_y_m - projection_m + bar_t / 2.0
    # Horizontal grasp bar
    _box_prim(
        stage,
        f"{handle_root.GetPath()}/bar",
        size=(bar_width_m, bar_t, bar_t),
        center=(0.0, bar_y, center_z_m),
        material=mat,
        collide=True,
        invisible=False,
    )
    # Two standoffs connecting bar to drawer front face
    standoff_len = projection_m - bar_t
    standoff_y = front_y_m - standoff_len / 2.0
    for idx, sign in enumerate((-1.0, 1.0)):
        _box_prim(
            stage,
            f"{handle_root.GetPath()}/post_{idx}",
            size=(0.016, standoff_len, 0.016),
            center=(sign * (bar_width_m / 2.0 - 0.012), standoff_y, center_z_m),
            material=mat,
            collide=True,
            invisible=False,
        )
    return handle_root


def build_placement_mat_usd(
    size_xyz: tuple[float, float, float] = (0.32, 0.32, 0.004),
    *,
    style: str = "mat",
) -> str:
    """Build a realistic muted silicone placement mat or floor-zone frame in ``OmniSurface.mdl``.

    Replaces garish neon-cyan cuboids while preserving exact XY bounds and upward-normal flat
    contact geometry:
    - ``style == "mat"``: kinematic rigid body with exact ``size_xyz`` flat collider, muted
      slate-teal silicone center pad, and subtle chamfered dark-slate perimeter frame.
    - ``style == "goal"``: visual-only floor-marking zone with charcoal inset and muted teal-amber
      corner alignment brackets (no collision).
    """
    assert style in ("mat", "goal"), f"Unsupported style: {style!r}"
    sx, sy, sz = map(float, size_xyz)

    def _build(dest: Path) -> None:
        stage, root = _new_stage(dest)
        looks = UsdGeom.Scope.Define(stage, "/Asset/Looks").GetPrim()

        if style == "mat":
            UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(root).CreateMassAttr(1.0)
            mat_pad = define_omnisurface(
                stage,
                f"{looks.GetPath()}/SiliconeSlateTeal",
                color=(0.14, 0.33, 0.36),
                diffuse_roughness=0.72,
                roughness=0.68,
            )
            mat_border = define_omnisurface(
                stage,
                f"{looks.GetPath()}/DarkSlateBorder",
                color=(0.10, 0.12, 0.14),
                diffuse_roughness=0.55,
                roughness=0.45,
                metalness=0.15,
            )
            # Subtle outer rim + slightly inset textured silicone landing surface.
            border = min(0.018, 0.08 * min(sx, sy))
            _box_prim(stage, "/Asset/BaseBorder", (sx, sy, sz * 0.85), (0.0, 0.0, -sz * 0.075), mat_border)
            _box_prim(
                stage,
                "/Asset/SiliconePad",
                (sx - 2 * border, sy - 2 * border, sz),
                (0.0, 0.0, 0.0),
                mat_pad,
            )
            # Exact flat contact collider matching nominal size_xyz for deterministic placement scoring.
            _box_prim(stage, "/Asset/Collider", (sx, sy, sz), (0.0, 0.0, 0.0), collide=True, invisible=True)
        else:
            mat_inset = define_omnisurface(
                stage,
                f"{looks.GetPath()}/FloorZoneInset",
                color=(0.17, 0.22, 0.25),
                diffuse_roughness=0.80,
                roughness=0.78,
            )
            mat_tape = define_omnisurface(
                stage,
                f"{looks.GetPath()}/SafetyTapeTeal",
                color=(0.11, 0.44, 0.48),
                diffuse_roughness=0.45,
                roughness=0.42,
            )
            tape_w = min(0.045, 0.08 * min(sx, sy))
            _box_prim(stage, "/Asset/ZoneInset", (sx - 2 * tape_w, sy - 2 * tape_w, sz * 0.6), (0.0, 0.0, 0.0), mat_inset)
            # Four crisp safety-tape perimeter strips forming a clean floor zone frame.
            _box_prim(stage, "/Asset/BorderN", (sx, tape_w, sz), (0.0, (sy - tape_w) / 2.0, 0.0), mat_tape)
            _box_prim(stage, "/Asset/BorderS", (sx, tape_w, sz), (0.0, -(sy - tape_w) / 2.0, 0.0), mat_tape)
            _box_prim(stage, "/Asset/BorderE", (tape_w, sy - 2 * tape_w, sz), ((sx - tape_w) / 2.0, 0.0, 0.0), mat_tape)
            _box_prim(
                stage, "/Asset/BorderW", (tape_w, sy - 2 * tape_w, sz), (-(sx - tape_w) / 2.0, 0.0, 0.0), mat_tape
            )

        assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
        stage.GetRootLayer().Save()

    return _cached_usd(f"placement_{style}", ("mat_v1", style, size_xyz), _build)

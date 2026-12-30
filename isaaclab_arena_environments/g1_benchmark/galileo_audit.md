# Galileo Locomanip USD Physics Audit (`galileo_locomanip.usd`)

CPU-only OpenUSD (`pxr`) inspection of `GalileoLocomanipBackground` (`galileo_locomanip.usd`) and `BrownBox` (`brown_box.usd`) with `GalileoLocomanipBackground.initial_pose = Pose(position_xyz=(4.420, 1.408, -0.795), rotation_xyzw=(0, 0, 0, 1))`.

## 1. Complete Inventory of Dynamic Rigid Bodies & Articulations

Traversing `/Lab` with `Usd.TraverseInstanceProxies()` finds **2 dynamic rigid bodies** (`physics:rigidBodyEnabled = True`, `physics:kinematicEnabled = False`) and **1 unmaterialized articulation root**:

| Prim Path | Physics APIs | Dynamic? | World Pose / BBox (`m`) | Issue |
|---|---|---|---|---|
| `/Lab/TaskAssets/power_drill_physics` | `RigidBodyAPI` (`kinematic=False`), child `_35_power_drill` (`CollisionAPI`, `convexDecomposition`, `MassAPI = 0.90 kg`) | **YES** | Origin `(0.3386, -1.6067, -0.1726)`; BBox `x=[0.2464, 0.4307]`, `y=[-1.6353, -1.5781]`, `z=[-0.26604, -0.07920]` | **Spontaneously falls onto table at `1.00–1.20 s`** |
| `/Lab/TaskAssets/table/Geometry/sm_tabletop_a01_01` | `RigidBodyAPI` (`kinematic=False`), children `top_01`, `legs_01`, `gaskets_01` (`CollisionAPI`, `convexDecomposition`) | **YES** | BBox `x=[-1.1133, 0.7076]`, `y=[-2.1742, -1.3722]`, `z=[-0.79500, -0.26436]` | **Destination table is dynamic** (can shift/recoil on contact and participates in drill depenetration) |
| `/Lab/BackgroundAssets/dollies/dolly_01` | `ArticulationRootAPI` (no `RigidBodyAPI`), `Base/Collision` Cube | No (`reset_nested_physics=False`) | `Base/Collision` Cube BBox `x=[-60.87, 62.18]`, `y=[-47.00, 38.07]`, `z=[-8.47, 7.53]` | Unmaterialized articulation root with oversized collision cube (already suppressed by `reset_nested_physics=False`, should be deactivated in clean overlays) |

## 2. Root Cause: Falling Orange-and-Black Drill (`1.00–1.20 s`)

- **Culprit prim**: `/Lab/TaskAssets/power_drill_physics` (YCB `035_power_drill` orange-and-black cordless drill mesh at `/Lab/TaskAssets/power_drill_physics/_35_power_drill`, mass `0.90 kg`).
- **Local transform**: `translate = (-4.081444, -3.014686, 0.622383)`, `orient = (0.707107, -0.707107, 0, 0)` (`-90°` about X), standing upright on its narrow battery base on `/Lab/TaskAssets/table/Geometry/sm_tabletop_a01_01/sm_tabletop_a01_top_01`.
- **Measured geometry & physics defects**:
  1. **`1.68 mm` initial table interpenetration**: The drill's bottom vertices sit at `z_min = -0.26604 m`, while the supporting table top (`sm_tabletop_a01_top_01`) sits at `z_max = -0.26436 m`. At `t = 0`, PhysX resolves a `1.68 mm` overlap between two dynamic `convexDecomposition` bodies (`power_drill_physics` and `sm_tabletop_a01_01`).
  2. **Non-flat / sloped battery base**: Measuring minimum vertex Z across the bottom contact patch (`x ∈ [0.2985, 0.4043]`, `y ∈ [-1.6353, -1.5781]`):
     - Fore-aft (X) base slope: `z = -0.26604 m` at `x ∈ [0.2985, 0.3287]` rising `+0.67 mm` to `z = -0.26537 m` at `x ∈ [0.3892, 0.4043]`.
     - Lateral (Y) base slope: `z = -0.26604 m` at `y ∈ [-1.627, -1.594]` rising `+0.33 mm` to `z = -0.26570 m` at `y ∈ [-1.586, -1.578]`.
  3. **High-aspect-ratio inverted pendulum**: The drill is `186.8 mm` tall with a volume-computed center of mass at `(0.35284, -1.60682, -0.15956)` (`106.5 mm` above the base), balanced on a `51.8 mm`-wide battery base (`±25.9 mm` Y half-width, `4.1:1` height-to-half-width ratio), with `physics:centerOfMass = (-inf, -inf, -inf)` auto-computed from its convex decomposition.
- **Mechanism**: The `t = 0` depenetration impulse between the dynamic drill and dynamic table across the uneven battery base imparts a small tipping angular velocity; as an inverted pendulum it accelerates slowly and topples onto the table between `1.00 s` and `1.20 s` with zero robot interaction.

## 3. Root Cause: `brown_box` Drift (`+10 mm` by Tick 68 Without Robot Contact)

- **`brown_box.usd` geometry**: `/RootNode/Geometry/brown_box/brown_box_01` is a `0.200 × 0.200 × 0.200 m` centered `Cube` (`local_bbox = [-0.1, -0.1, -0.1] .. [+0.1, +0.1, +0.1]`).
- **Current spawn pose** (`galileo_g1_locomanip_pick_and_place_environment.py`):
  - `position_xyz = (0.5785 ± 0.025, 0.18 ± 0.025, 0.0707)`, `rpy = (π, 0, π)`.
  - Spawn bottom Z = `0.0707 - 0.1000 = -0.02930 m`.
  - Nominal X footprint = `[0.4785, 0.6785]`; with `-0.025 m` XY randomization, the front face (`-X`) reaches **`x = 0.4535 m`**.
- **Measured shelf geometry** (`/Lab/TaskAssets/shelf/SM_OpenIndustrialSteelShelving_A03_01/SM_OpenIndustrialSteelShelving_A01_Shelf`):
  - Exact downward raycast across the middle shelf tier (`y ∈ [0.08, 0.28]`):
    - Flat top deck (`x ∈ [0.4750, 0.9100]`): **`z = -0.03185 m`** (uniform to `<0.01 mm`).
    - Rolled steel front bevel (`x ∈ [0.4646, 0.4842]`): drops **`4.89 mm`** to `z = -0.03674 m` at `x = 0.4650 m`; shelf geometry terminates at `x_min = 0.46464 m`.
- **Three compounding causes of the `+10 mm` settling drift**:
  1. **Stale 90°-rotated pre-cooked PhysX buffer (`physxCookedData:convexDecomposition:buffer`)**: The shelf prim carries a 37,544-byte pre-cooked convex decomposition (`shrinkWrap = False`, `maxConvexHulls = 256`, `voxelResolution = 5,000,000`) whose local hull bounds `x ∈ [-0.611, +0.615], y ∈ [-0.228, +0.232]` are **rotated 90° relative to the mesh** (`x ∈ [-0.228, +0.228], y ∈ [-0.611, +0.611]`), and whose voxelized middle-tier top sits at `z_max = -0.02926 m` (`+2.59 mm` above the true mesh top `-0.03185 m`). The legacy spawn height `z = 0.0707` (`bottom = -0.02930 m`) was originally tuned against that inflated `-0.02926 m` cooked hull surface.
  2. **`+2.55 mm` initial drop in OVPhysX**: OVPhysX cooks fresh colliders from the USD mesh (`z_top = -0.03185 m`) rather than trusting stale Kit buffers, so `brown_box` (`bottom = -0.02930 m`) spawns **`+2.55 mm` above the deck** and drops under gravity on step 1.
  3. **Front-edge rolled bevel overlap & randomization overhang**: Even at nominal `x = 0.5785`, the box's front edge (`x = 0.4785`) lands on the rolled steel front lip (`x ∈ [0.4646, 0.4842]`); at the `-0.025 m` X randomization extreme (`x = 0.5535`), the front face (`x = 0.4535`) **overhangs the shelf front edge (`0.4646 m`) by `11.1 mm`** over the `-4.89 mm` drop-off. Dropping `2.55 mm` onto a beveled `convexDecomposition` sheet-metal edge imparts a small forward tilt/sliding impulse that produces ~`10 mm` drift by tick 68 with no robot contact.

## 4. Clean Fix Plan (Implemented in `scene_assets.py` + Phase 2 Wiring)

1. **USD Overlay Helper (`scene_assets.clean_galileo_locomanip_usd`)** — cached non-destructive USD overlay sublayering `galileo_locomanip.usd`:
   - Set `physics:kinematicEnabled = True` on `/Lab/TaskAssets/power_drill_physics` and lift its local Z by `+0.0017 m` (`0.622383 -> 0.624083`) so the drill visually sits cleanly on the table with zero penetration and cannot fall.
   - Set `physics:kinematicEnabled = True` on `/Lab/TaskAssets/table/Geometry/sm_tabletop_a01_01` so the destination table is static/immovable.
   - Disable the stale `convexDecomposition` collider on `/Lab/TaskAssets/shelf/SM_OpenIndustrialSteelShelving_A03_01/SM_OpenIndustrialSteelShelving_A01_Shelf` (`physics:collisionEnabled = False`) and author three clean invisible `UsdGeom.Cube` flat deck colliders matching the exact visual shelf tiers (`middle tier z ∈ [-0.07009, -0.03185]`, `x ∈ [0.46464, 0.92099]`, `y ∈ [-0.78644, 0.80275]`, `contactOffset = 0.002`, `restOffset = 0.0`), giving `brown_box` a mathematically flat, level, full-width support surface with zero bevel dip or convex-hull stepping.
2. **Spawn Pose Alignment in `galileo_g1_locomanip_pick_and_place_environment.py`** (Phase 2 integration, after Subagent 1 finishes):
   - Lower `brown_box` spawn Z by `-2.50 mm`: `0.0707 -> 0.0682` (`bottom = -0.03180 m`, `0.05 mm` above the exact `-0.03185 m` shelf top deck) so the box settles with `<0.1 mm` vertical motion.
   - Optionally shift nominal X from `0.5785` to `0.600` (or keep `0.5785` with `XY_RANGE_M = 0.014` if exact legacy Mimic nominal pose is desired) so the `-X` box edge (`≥ 0.4645 m`) never overhangs the `0.4646 m` shelf front edge.
   - Point `background.usd_path` (or `env_cfg.scene.background.spawn.usd_path`) to `clean_galileo_locomanip_usd(background.usd_path)`.

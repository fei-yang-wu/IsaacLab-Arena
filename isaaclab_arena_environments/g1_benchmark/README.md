# G1 benchmark

Use the fork's Linux Pixi environment with Git LFS, Pixi 0.83 or newer and glibc 2.35 or newer.
The locked default environment builds Isaac Lab from the pinned submodule. It uses standalone
OVPhysX and OVRTX. Galileo also requires access to NVIDIA scene assets on first load.

```bash
git submodule update --init submodules/IsaacLab
pixi install --locked
pixi run python -m pytest -q isaaclab_arena/tests/test_g1_benchmark.py isaaclab_arena/tests/test_scoring_parity.py
```

The simulation dependencies follow ImitationLab 0.2.1. Arena pins pandas 2.2.3 separately.
On Torch 2.16, Arena restores the JIT entry points needed by Isaac Lab and evaluates decorated
Python functions eagerly. Kit and the RMPflow embodiments are outside this runtime.

## Selecting a task

```python
from isaaclab_arena.assets.registries import EnvironmentRegistry
from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime

prepare_standalone_runtime()
registry = EnvironmentRegistry()
cfg = registry.get_environment_cfg_types()["g1_shelf_height"](enable_cameras=True, shelf_height=0.96)
environment = registry.get_factory_type_for_cfg(cfg)().build(cfg)
print(environment.task.get_task_description(), environment.object_info)
```

Use this environment with ArenaEnvBuilder. The [catalog](catalog.py) lists all 20 registry keys.
Every layout uses G1 with three-finger hands and a 50 Hz control step. The shelf accepts heights
from 0.65 to 1.15 m. Other procedural layouts are fixed. Galileo retains its native sampling.
The standalone G1 embodiment uses Pink by default. Kinex-Sim installs its Spectral controller
in the constructed configuration for a single episode.

## Assets and contact geometry

[The Central manifest](simready_assets.json) pins the Hugging Face dataset revision, root bounds and
selected part bounds in meters (minimum XYZ, maximum XYZ). First use downloads each required USD
package through Arena's SimReadyCentralUsdSource. After warming the Hugging Face cache, set
`HF_HUB_OFFLINE=1` to skip Hub metadata checks. Isaac Lab caches the G1 and HomeOfficeHDRRobolab
environment map separately. These assets remain subject to their source licenses. No dataset files
are included here.

The [USD builder](assets.py) checks units, stage axis, BBoxCache measurements and single-body
payload variants. It references the source materials and geometry, then authors contact shapes in
a centered frame so each rigid sensor has one stable body path. Root bounds describe source geometry
before layout scaling. The chest and button poses denote joint assembly origins. Decorative walls
and furniture have no collision API. The floor and doorway partition are physical. Only the placement
mats and goal markers use plain colored surfaces. A 23 cm shift of the source assembly keeps the
initial hands clear.

| Geometry | Measured feature and OVPhysX treatment |
|---|---|
| Dining table | Top spans 0.738–0.750 m. Surface is at 0.78 m for transfers, 0.72 m for the sideboard or the selected shelf height. Crouch uses 1.225 m with a 1.2054 m underside and four separate legs. |
| Chair and door | Oak seat spans 0.412–0.450 m. Door stops leave 0.8072 m clear by 2.039 m high. Door leaf held open at 95 degrees. |
| Drawer | ForgeCAD chest keeps all four 0–0.45 m prismatic joints. Top drawer `drawer_1_1` opens toward −X. Its inner floor is at 0.785 m. The links become siblings so the authored world transforms follow placement. No additional table under this freestanding cabinet. |
| Payloads | The laboratory bottle candidate had three bodies. Use the validated beverage can, cup and cardboard box. Flat contact patches at both ends of the can stabilize its rest on the thin tabletop. |
| Button | The Central switch candidate had no prismatic joint. The local USD retains the 700 N/m spring, 4 Ns/m damping and 12 mm travel, with a metal flange, bezel, fasteners and clear-coated cap. |
| Cart | The wheel/caster articulation drifted before a test push. The current cart uses one 8.5 kg body with low-friction caster contacts and fixed visual wheels. Rolling dynamics and useful push mobility are unverified. |

## Offline scoring

Never send object poses, contacts, task history or spectator images to control. At 50 Hz, [metrics.py](metrics.py)
samples each control tick once per environment. Arena's ordered progress tracker, failures and 30 s timeout
determine episode completion. Failure overrides simultaneous success. For HALO and Newton, `reference_passed`
also scores the available trace using the source endpoint rules. It is meaningful only for a specified end
tick. A terminated Arena trace cannot predict what a longer source episode would do.

| Family | Reference rule | Additional Arena requirements |
|---|---|---|
| HALO | Below 0.30 m or over 60° tilt for 50 consecutive ticks is a fall. Standing requires pelvis above 0.62 m and tilt below 30°. | The door task also requires entering the opening. |
| Sit | Within 0.9 m, pelvis 0.35–0.68 m, 25-tick mean torso tilt ≤40°, full 50-tick mean upward pelvic/hip support ≥100 N. Top contacts require a normal within 30° of vertical and height within 2 cm. | Arena has no separate post-sit hold phase. OVPhysX provides separate friction anchors, filtered by body pair and top height. |
| Door and crouch | Maximum individual normal force strictly below 1 N. Finish standing beyond the door by 0.6 m or table by 0.3 m. Table crossing must stay inside the lateral bounds. | Fixed start side in these layouts. |
| Goto and push | Campaign goto radius 1 m. Push displacement ≥0.30 m with the robot standing. | Goto radius 0.30 m. Push also requires box upright cosine >0.95 and ten ticks. |
| Newton placements | Lift above start by >4 cm or robot-only contact on alternating ticks. Local mat XY inclusive, upright cosine >0.95, no robot pair above 0.2 N and maximum current-to-sample drift <1 cm over ten samples spaced five ticks apart. Speed is diagnostic. Same 50-tick fall rule as HALO. | Require upward mat support >0.5 N and ten ticks. Two-hand contact on bimanual lift, a 5 cm peak clutter limit and completed motion on async layouts. |
| Interactive | Button maximum ≥8 mm at first lift. Drawer maximum ≥20 cm and lifted object held at endpoint. Slalom scores a held fetch. | Drawer must open by lift and the object must be held 10 cm clear for ten ticks. Slalom requires ordered gates, no impact and placement. |
| Native and industrial | Galileo retains its bin predicate. Button travel >8 mm or block lift >10 cm. Floor box ≥55 cm with hand contact for ten ticks. Cart upright, within 15 cm at <0.1 m/s for 20 ticks. | Pelvis below 0.30 m immediately or tilt over 60° for five ticks ends the episode. |

The [replay suite](../../isaaclab_arena/tests/test_scoring_parity.py) executes the checked-out reference
definitions on shared synthetic traces and separately asserts the stricter Arena outcomes. Outside Kinex-Sim,
set `KINEX_SIM_ROOT` and `HALO_CAMPAIGN` to the source checkouts. Missing external references are reported
as skips. Identical synthetic inputs do not establish identical physical contacts, layouts or controllers.

# G1 benchmark

Use the fork's Linux Pixi environment with Git LFS, Pixi 0.83 or newer and glibc 2.35 or newer.
The locked default environment builds Isaac Lab from the pinned submodule. It uses standalone
OVPhysX and OVRTX. Galileo also requires access to NVIDIA scene assets on first load.

```bash
git submodule update --init submodules/IsaacLab
pixi install --locked
pixi run python -m pytest -q isaaclab_arena/tests/test_g1_benchmark.py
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

## Scoring

Arena's progress tracker evaluates ordered predicates. Completion, timeout at 30 s, nonfinite
robot state, or a failure ends the episode. A fall is pelvis height below 0.30 m above the floor
or tilt above 60 degrees for five consecutive control ticks. A simultaneous failure invalidates
a pass. Use the saved progress snapshot and the measurements from [metrics.py](metrics.py)
for offline grading. Keep all object metadata, ground truth, contacts, predicate values and
progress out of policy observations and control.

- **Arena** retains Galileo's lift and bin-support criteria. Press the spring button past 8 mm
  or lift the cube 10 cm above its settled height in the other two native tasks.
- **HALO** requires passage through the door, reaching a goal within 30 cm, pushing an upright
  box 30 cm for 10 ticks, clearing the table after crouching, or sitting with over 40 N of seat
  support for 50 ticks. Door and table impacts at or above 1 N fail their respective tasks.
- **Transfers** require a 4 cm lift followed by 10 ticks centered inside the destination mat,
  with upward mat support above 0.5 N, upright cosine above 0.95, robot force below 0.1 N
  and speed below 0.05 m/s. Local, cross-room, clutter, bimanual and shelf layouts share
  this rule. Clutter displacement above 5 cm fails. Bimanual lift requires simultaneous hand
  contact. Slalom requires passing both gates in order while carrying, without impacts.
- **Contact and async** require pressing before lifting and placing, or opening a drawer
  20 cm before lifting its contents and holding them 10 cm clear for 10 ticks. An early lift
  fails. Async transfers require the destination or blocker to finish moving (15–16 s).
  Blocker impacts at or above 1 N fail.
- **Industrial** requires holding a box with hand contact and center height at least 55 cm
  for 10 ticks or parking a four-wheel cart upright within 15 cm at under 0.1 m/s for 20 ticks.

## Geometry and provenance

Each object has a semantic category and role, nominal center, full dimensions, yaw (radians),
support reference, source and any joint axes and limits. Centers use local scene coordinates
in meters. These design values can differ from sampled and settled poses. Galileo uses Arena's
registered assets. HALO uses selected MJCF collision boxes, the source box bounds and a fixed
door angle. The door layout omits the table. Navigation adds a bed proxy. G1 Newton layouts
are procedural adaptations. Industrial layouts follow the floor lift and cart objectives.
These are independent Arena scoring contracts. Equivalence to the source simulators' scores,
visual appearance or randomized distributions has not been established.

To reproduce the compact [geometry manifest](geometry.json), supply read-only source directories.

```bash
pixi run python isaaclab_arena_environments/g1_benchmark/import_assets.py \
  /path/to/logs/halo_tasks/scene /path/to/ml-halo/assets/scenes/bedroom \
  /path/to/RoboEnv/.cache/simple/data
```

The importer reads HALO's objects XML and JSON, the box OBJ and RoboEnv model 000's collision
OBJ. Assets use lightweight USD primitives with diffuse colors. Meshes and material libraries
stay external. Jointed USDs are generated atomically in the user cache under
`isaaclab-arena/g1`. No source directories are needed to run the generated layouts.

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""G1 benchmark layouts in metres, with offline object annotations.

Keep this module free of Isaac Lab / pxr imports so ROS-side tests can load ``TASKS`` cleanly.
"""

import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ASSETS = json.loads(Path(__file__).with_name("simready_assets.json").read_text())
GALILEO = "galileo_g1_locomanip_pick_and_place"
OAK = (0.611, 0.452, 0.287)
TEAL = (0.14, 0.38, 0.44)
RED = (0.86, 0.22, 0.16)
XYZ = tuple[float, float, float]

# Diverse scene environment assignment across all 20 benchmark tasks.
TASK_ENVIRONMENTS: dict[str, str] = {
    GALILEO: "warehouse_galileo",
    "g1_box_lift_floor": "warehouse",
    "g1_push_cart_forward": "warehouse",
    "g1_obstacle_slalom": "warehouse",
    "g1_async_dynamic_obstacle": "warehouse",
    "g1_halo_door": "home",
    "g1_halo_goto": "home",
    "g1_halo_push": "home",
    "g1_halo_crouch": "home",
    "g1_halo_sit": "home",
    "g1_pick_place_local": "kitchen",
    "g1_clutter_pick": "kitchen",
    "g1_drawer_open_pick": "kitchen",
    "g1_room_transfer": "kitchen",
    "g1_async_moving_target": "kitchen",
    "g1_press_button": "workshop",
    "g1_push_button_fetch": "workshop",
    "g1_lift_object": "workshop",
    "g1_bimanual_box": "workshop",
    "g1_shelf_height": "workshop",
}

# Diverse single-rigid-body SimReady payload map: key -> (asset_key, category, size_xyz, mass_kg).
PAYLOAD_SPECS: dict[str, tuple[str, str, XYZ, float]] = {
    "pick_place_local": ("mug", "mug", (0.088, 0.122, 0.090), 0.30),
    "clutter_pick": ("soup_can", "can", (0.072, 0.072, 0.110), 0.35),
    "drawer_open_pick": ("ketchup_bottle", "bottle", (0.053, 0.086, 0.155), 0.30),
    "room_transfer": ("cup", "cup", (0.076, 0.076, 0.108), 0.25),
    "async_moving_target": ("canned_food", "can", (0.076, 0.076, 0.108), 0.32),
    "push_button_fetch": ("can", "can", (0.066, 0.066, 0.110), 0.30),
    "shelf_height": ("snack_box", "box", (0.056, 0.098, 0.130), 0.28),
    "obstacle_slalom": ("toy_block", "block", (0.062, 0.062, 0.115), 0.25),
    "async_dynamic_obstacle": ("soup_can", "can", (0.074, 0.074, 0.112), 0.32),
    "bimanual_box": ("crate_small", "crate", (0.210, 0.360, 0.160), 1.80),
}

# storage_shelf_basic_b01 native dimensions and Tier-2 deck top height (matches scene_assets.py).
_SHELF_NATIVE_SIZE = (0.5120, 1.5120, 2.0299)
_SHELF_NATIVE_TIER2_TOP = 1.0670


def _shelf_size_for_height(shelf_height: float) -> XYZ:
    scale_z = float(shelf_height) / _SHELF_NATIVE_TIER2_TOP
    return (_SHELF_NATIVE_SIZE[0], _SHELF_NATIVE_SIZE[1], _SHELF_NATIVE_SIZE[2] * scale_z)


@dataclass(frozen=True)
class Item:
    name: str
    category: str
    role: str
    center: XYZ
    size: XYZ
    support: str | None = None
    color: XYZ = OAK
    mass: float | None = None
    yaw: float = 0.0
    joints: tuple = ()
    source: str = "procedural"
    asset: str | None = None
    surface_z: float | None = None

    @property
    def top(self):
        return self.surface_z if self.surface_z is not None else self.center[2] + self.size[2] / 2


@dataclass(frozen=True)
class Benchmark:
    name: str
    suite: str
    instruction: str
    items: tuple[Item, ...]
    milestones: tuple[str, ...]
    spawn: XYZ = (0.0, 0.0, 0.795)
    floor: float = 0.0
    environment: str = "home"

    @property
    def object_info(self):
        info = {}
        for obj in self.items:
            fields = asdict(obj)
            fields["joints"] = [
                dict(name=name, type=kind, axis=axis, lower=lo, upper=hi) for name, kind, axis, lo, hi in obj.joints
            ]
            if obj.asset and obj.asset in ASSETS:
                fields.update(ASSETS[obj.asset])
                fields["source"] = fields["url"]
            if obj.asset:
                fields["physics"] = (
                    "visual"
                    if obj.role == "background"
                    else "articulation"
                    if obj.joints
                    else "dynamic"
                    if obj.mass
                    else "kinematic"
                )
            info[obj.name] = fields
        return info

    def item(self, name):
        return next(obj for obj in self.items if obj.name == name)


def _floor():
    return Item("floor", "floor", "support", (0.0, 0.0, -0.05), (12.0, 12.0, 0.1), asset="floor")


def _room(env_name: str) -> Item:
    sizes = {
        "warehouse": (9.0, 4.0, 3.0),
        "home": (9.6, 9.6, 3.1),
        "kitchen": (8.0, 5.0, 2.5),
        "workshop": (9.6, 9.6, 3.2),
    }
    return Item(
        "room_env",
        "room",
        "background",
        (0.0, 0.0, 0.0),
        sizes[env_name],
        asset=f"room_{env_name}",
        source=f"Arena/SimReady {env_name} room",
    )


def _bedroom(key, instruction, milestones):
    items = [_floor()]
    if key == "push":
        items.append(
            Item(
                "box",
                "box",
                "target",
                (0.98, 0.0, 0.286),
                (0.647, 0.543, 0.571),
                "floor",
                mass=0.5,
                yaw=-math.pi / 2,
                asset="box",
            )
        )
    if key == "door":
        items.append(
            Item(
                "partition_lintel",
                "door",
                "wall",
                (1.05, -0.18, 1.2),
                (1.7712, 0.124, 2.4),
                "floor",
                yaw=-math.pi / 2,
                asset="door",
            )
        )
        for i, sign in enumerate((-1, 1)):
            items.append(
                Item(
                    f"partition_{i}",
                    "wall",
                    "wall",
                    (1.05, -0.18 + sign * 2.0856, 1.2),
                    (0.12, 2.4, 2.4),
                    "floor",
                    asset="wall",
                )
            )
    if key == "crouch":
        # Purpose-built steel clearance gantry with 1.02 m underside clearance (forces real crouch for 1.27 m G1).
        items.append(
            Item(
                "table_top",
                "gantry",
                "clearance",
                (0.0, 1.25, 0.58),
                (1.40, 0.65, 1.16),
                "floor",
                asset="gantry",
                source="Procedural steel clearance gantry (1.02 m underside)",
            )
        )
    if key == "sit":
        items.append(
            Item(
                "chair_seat",
                "chair",
                "seat",
                (0.645, 0.846, 0.425),
                (0.448016, 0.472732, 0.85),
                "floor",
                yaw=math.radians(-40),
                asset="chair",
            )
        )
    if key == "goto":
        items += [
            Item(
                "sofa",
                "sofa",
                "obstacle",
                (1.45, 0.0, 0.436),
                (0.89, 1.8, 0.872),
                "floor",
                asset="sofa",
            ),
            Item("goal", "zone", "destination", (3.0, 0.0, 0.002), (0.6, 0.6, 0.004), "floor", TEAL),
        ]
    return Benchmark("g1_halo_" + key, "halo", instruction, tuple(items), milestones, environment="home")


def _button():
    return Item(
        "button",
        "button",
        "control",
        (0.55, 0.0, 0.846),
        (0.09, 0.09, 0.04),
        "source",
        (0.85, 0.12, 0.55),
        joints=(("press", "prismatic", "-Z", 0.0, 0.012),),
        source="Arena SpringButton",
    )


def _table(name, x, y, top):
    return Item(
        name,
        "table",
        "support",
        (x, y, top / 2),
        (1.35, 0.72, top),
        "floor",
        yaw=math.pi / 2,
        asset="table",
    )


def _shelf(name, x, y, shelf_height):
    size = _shelf_size_for_height(shelf_height)
    return Item(
        name,
        "shelf",
        "support",
        (x, y, size[2] / 2),
        size,
        "floor",
        asset="shelf",
        surface_z=float(shelf_height),
    )


def _transfer(key, suite, instruction, *, shelf_height=0.96):
    wide = key == "bimanual_box"
    local = key in ("pick_place_local", "clutter_pick", "push_button_fetch")
    drawer = key == "drawer_open_pick"
    height = 0.78
    items = [_floor()]
    if not drawer:
        items.append(_table("source", 0.75, 0.0, height))
    milestones = []
    if drawer:
        items.append(
            Item(
                "drawer",
                "drawer",
                "control",
                (0.77, 0.0, 0.0),
                (0.8, 0.508, 0.994),
                "floor",
                yaw=-math.pi / 2,
                joints=tuple((f"drawer_{i}_1", "prismatic", "-X", 0.0, 0.45) for i in range(1, 5)),
                asset="drawer",
            )
        )
        milestones.append("drawer_open")
    if key == "push_button_fetch":
        items.append(_button())
        milestones.append("button_pressed")
    if key == "clutter_pick":
        clutter_specs = (
            ("cup", "cup", (0.076, 0.076, 0.105), 0.25),
            ("cereal_box", "box", (0.055, 0.140, 0.180), 0.30),
            ("box", "box", (0.090, 0.070, 0.080), 0.35),
        )
        for i, ((x, y), (c_asset, c_cat, c_size, c_mass)) in enumerate(
            zip(((0.56, 0.39), (0.73, 0.16), (0.73, 0.34)), clutter_specs)
        ):
            items.append(
                Item(
                    f"clutter{i}",
                    c_cat,
                    "distractor",
                    (x, y, height + c_size[2] / 2 + 0.001),
                    c_size,
                    "source",
                    (0.22, 0.42, 0.89),
                    c_mass,
                    asset=c_asset,
                )
            )
    asset_key, cat, size, mass = PAYLOAD_SPECS[key]
    items.append(
        Item(
            "payload",
            cat,
            "target",
            (
                0.69 if drawer else 0.56,
                0.18 if local else 0.0,
                (0.785 if drawer else height) + size[2] / 2 + 0.001,
            ),
            size,
            "drawer" if drawer else "source",
            RED,
            mass,
            asset=asset_key,
        )
    )
    milestones.append("bimanual_lift" if wide else "lifted")
    if drawer:
        milestones.append("held_clear")
    else:
        top = shelf_height if key == "shelf_height" else 0.78
        if not local:
            if key == "shelf_height":
                items.append(_shelf("shelf", -2.65, 0.0, top))
            else:
                items.append(_table("destination", -2.65, 0.0, top))
        support = items[-1].name if not local else "source"
        items.append(
            Item(
                "mat",
                "mat",
                "destination",
                (0.56 if local else -2.55 if key == "shelf_height" else -2.50, -0.33 if local else 0.0, top + 0.002),
                (0.40, 0.52, 0.004) if wide else (0.32, 0.32, 0.004),
                support,
                TEAL,
            )
        )
        if key == "obstacle_slalom":
            for i, (x, y) in enumerate(((-0.6, -0.22), (-1.55, 0.22))):
                items.append(
                    Item(
                        f"gate{i}",
                        "bollard",
                        "obstacle",
                        (x, y, 0.42),
                        (0.43, 0.43, 0.84),
                        "floor",
                        asset="cone",
                    )
                )
                milestones.append(f"gate{i}_passed")
        if key == "async_dynamic_obstacle":
            items.append(
                Item(
                    "blocker",
                    "barrier",
                    "obstacle",
                    (-1.25, -1.0, 0.8),
                    (0.85, 0.36, 1.60),
                    "floor",
                    yaw=math.pi / 2,
                    asset="barrier",
                )
            )
        if suite == "async":
            milestones.append("motion_complete")
        milestones.append("placed")
    task_name = "g1_" + key
    return Benchmark(
        task_name,
        suite,
        instruction,
        tuple(items),
        tuple(milestones),
        environment=TASK_ENVIRONMENTS[task_name],
    )


def _randomize_layout(task: Benchmark, seed: int) -> Benchmark:
    """Apply bounded, physically safe pose randomization for non-zero seeds."""
    if seed == 0 or task.name == GALILEO:
        return task
    rng = random.Random(f"{task.name}:{int(seed)}")
    randomized = []
    for item in task.items:
        if item.name == "payload" and item.support in ("source", "floor"):
            dx = rng.uniform(-0.04, 0.04)
            dy = rng.uniform(-0.05, 0.05)
            dyaw = rng.uniform(-0.26, 0.26)
            x, y, z = item.center
            item = replace(item, center=(x + dx, y + dy, z), yaw=item.yaw + dyaw)
        elif item.name in ("chair_seat", "box", "goal") and item.role in ("seat", "target", "destination"):
            dx = rng.uniform(-0.06, 0.06)
            dy = rng.uniform(-0.06, 0.06)
            dyaw = rng.uniform(-0.20, 0.20) if item.name != "goal" else 0.0
            x, y, z = item.center
            item = replace(item, center=(x + dx, y + dy, z), yaw=item.yaw + dyaw)
        randomized.append(item)
    return replace(task, items=tuple(randomized))


def catalog(shelf_height=0.96, seed=0):
    assert 0.65 <= shelf_height <= 1.15
    table = _table("source", 0.75, 0.0, 0.78)
    tasks = [
        Benchmark(
            GALILEO,
            "arena",
            "Pick up the brown box and place it in the blue sorting bin.",
            (
                Item(
                    "brown_box",
                    "box",
                    "target",
                    (0.595, 0.18, 0.0682),
                    (0.2, 0.2, 0.2),
                    "shelf",
                    source="Arena brown_box",
                ),
                Item(
                    "blue_sorting_bin",
                    "bin",
                    "destination",
                    (-0.245, -1.6272, -0.2641),
                    (0.80147, 0.5, 0.05047),
                    "table",
                    source="Arena blue_sorting_bin (4x2x1)",
                ),
            ),
            ("pick_and_place",),
            (0.0, 0.18, 0.0),
            -0.795,
            environment="warehouse_galileo",
        ),
        Benchmark(
            "g1_press_button",
            "arena",
            "Depress the spring button by more than 8 mm.",
            (_floor(), table, _button()),
            ("press_button",),
            environment="workshop",
        ),
        Benchmark(
            "g1_lift_object",
            "arena",
            "Raise the wooden block 10 cm above its resting height.",
            (
                _floor(),
                table,
                Item(
                    "payload",
                    "block",
                    "target",
                    (0.54, 0.12, 0.78 + 0.095 / 2 + 0.001),
                    (0.055, 0.100, 0.095),
                    "source",
                    RED,
                    0.25,
                    asset="wood_block",
                ),
            ),
            ("lift_object",),
            environment="workshop",
        ),
        _bedroom(
            "door",
            "Cross the narrow doorway without touching the walls or door.",
            ("door_entered", "door_passed"),
        ),
        _bedroom("goto", "Walk around the sofa to the marked goal zone.", ("goal_reached",)),
        _bedroom("push", "Push the box 30 cm along the floor without tipping it.", ("pushed",)),
        _bedroom(
            "crouch",
            "Crouch and pass under the clearance gantry without impact.",
            ("under_table", "clearance_passed"),
        ),
        _bedroom("sit", "Sit on the wooden chair with sustained seat support.", ("seated",)),
        _transfer("pick_place_local", "locomanip", "Lift the mug and place it upright on the placement mat."),
        _transfer("room_transfer", "locomanip", "Carry the cup to the placement mat on the opposite table."),
        _transfer(
            "clutter_pick",
            "locomanip",
            "Transfer the soup can without disturbing the surrounding objects.",
        ),
        _transfer(
            "bimanual_box",
            "locomanip",
            "Lift the carrier crate with both hands and transfer it to the far mat.",
        ),
        _transfer(
            "shelf_height",
            "locomanip",
            "Transfer the snack box onto the open middle tier of the steel shelf.",
            shelf_height=shelf_height,
        ),
        _transfer(
            "obstacle_slalom",
            "visnav",
            "Carry the block past the first traffic cone on +Y and the second on -Y to the mat.",
        ),
        _transfer("drawer_open_pick", "contact", "Pull the top drawer out 20 cm, then lift and hold the bottle."),
        _transfer("push_button_fetch", "contact", "Press the button before lifting and placing the beverage can."),
        _transfer("async_moving_target", "async", "Carry the food tin to the placement mat after it shifts."),
        _transfer("async_dynamic_obstacle", "async", "Avoid the moving safety barrier and transfer the soup can."),
        Benchmark(
            "g1_box_lift_floor",
            "industrial",
            "Lift the sealed floor box with both hands until its centre reaches 55 cm.",
            (
                _floor(),
                Item(
                    "payload",
                    "box",
                    "target",
                    (0.52, 0.0, 0.1034),
                    (0.302, 0.152, 0.205),
                    "floor",
                    RED,
                    1.5,
                    math.pi / 2,
                    asset="box_sealed",
                ),
            ),
            ("floor_lift",),
            environment="warehouse",
        ),
        Benchmark(
            "g1_push_cart_forward",
            "industrial",
            "Push the utility cart forward into the marked parking zone.",
            (
                _floor(),
                Item(
                    "cart",
                    "cart",
                    "target",
                    (0.98, 0.0, 0.454),
                    (0.854, 0.412, 0.907),
                    "floor",
                    asset="cart",
                    mass=8.5,
                ),
                Item(
                    "goal",
                    "zone",
                    "destination",
                    (2.0, 0.0, 0.001),
                    (0.9, 0.9, 0.002),
                    "floor",
                    TEAL,
                ),
            ),
            ("parked",),
            environment="warehouse",
        ),
    ]

    def prepare_layout(task: Benchmark) -> Benchmark:
        # At reset the extended Inspire hands overlap a 0.78 m table at x=0.39.
        # Shift the whole source assembly, including its local destination.
        shifted = []
        for item in task.items:
            if item.name in ("source", "drawer") or item.support in ("source", "drawer"):
                x, y, z = item.center
                item = replace(item, center=(x + 0.23, y, z))
            shifted.append(item)
        task = replace(task, items=tuple(shifted) + (_room(task.environment),))
        return _randomize_layout(task, seed)

    return {t.name: t if t.name == GALILEO else prepare_layout(t) for t in tasks}


TASKS = catalog()

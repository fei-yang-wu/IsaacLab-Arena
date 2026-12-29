# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""G1 benchmark layouts in metres, with offline object annotations."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

GEOMETRY = json.loads(Path(__file__).with_name("geometry.json").read_text())
GALILEO = "galileo_g1_locomanip_pick_and_place"
OAK = (0.611, 0.452, 0.287)  # RoboEnv vMaterials_2/Wood/Laminate_Oak.mdl diffuse fallback
TEAL = (0.04, 0.55, 0.62)
RED = (0.86, 0.22, 0.16)
XYZ = tuple[float, float, float]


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

    @property
    def top(self):
        return self.center[2] + self.size[2] / 2


@dataclass(frozen=True)
class Benchmark:
    name: str
    suite: str
    instruction: str
    items: tuple[Item, ...]
    milestones: tuple[str, ...]
    spawn: XYZ = (0.0, 0.0, 0.795)
    floor: float = 0.0

    @property
    def object_info(self):
        info = {}
        for obj in self.items:
            fields = asdict(obj)
            fields["joints"] = [
                dict(name=name, type=kind, axis=axis, lower=lo, upper=hi) for name, kind, axis, lo, hi in obj.joints
            ]
            info[obj.name] = fields
        return info

    def item(self, name):
        return next(obj for obj in self.items if obj.name == name)


def _floor():
    return Item("floor", "floor", "support", (1.0, 0.0, -0.05), (12.0, 12.0, 0.1), color=(0.19, 0.21, 0.23))


def _bedroom(key, start, instruction, milestones):
    items = [_floor()]
    for name, geom in GEOMETRY["halo"].items():
        if name == "box" and key != "push":
            continue
        if name.startswith("table") and key == "door":
            continue
        x, y, z = geom["center"]
        category = name.split("_")[0]
        role = {"partition": "wall", "door": "wall", "table": "clearance", "box": "target"}.get(category, "furniture")
        if name == "chair_seat":
            role = "seat"
        items.append(
            Item(
                name,
                category,
                role,
                (x - start[0], y - start[1], z),
                tuple(geom["size"]),
                "floor" if name == "box" else None,
                RED if name == "box" else (0.24, 0.39, 0.42) if category == "chair" else OAK,
                0.5 if name == "box" else None,
                geom["yaw"],
                source="HALO bedroom MJCF",
            )
        )
    if key == "goto":
        items += [
            Item("bed", "bed", "obstacle", (1.45, 0.0, 0.25), (1.3, 1.6, 0.5), color=(0.4, 0.52, 0.7)),
            Item("goal", "zone", "destination", (3.0, 0.0, 0.002), (0.6, 0.6, 0.004), "floor", TEAL),
        ]
    return Benchmark("g1_halo_" + key, "halo", instruction, tuple(items), milestones)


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
        source="G1 Newton button",
    )


def _table(name, x, y, top):
    return Item(name, "table", "support", (x, y, top / 2), (0.65, 1.25, top), "floor")


def _transfer(key, suite, instruction, *, shelf_height=0.96):
    wide = key == "bimanual_box"
    local = key in ("pick_place_local", "clutter_pick", "push_button_fetch")
    drawer = key == "drawer_open_pick"
    height = 0.72 if drawer else 0.78
    items = [_floor(), _table("source", 0.75, 0.0, height)]
    milestones = []
    if drawer:
        items.append(
            Item(
                "drawer",
                "drawer",
                "control",
                (0.77, 0.0, 0.745),
                (0.48, 0.50, 0.04),
                "source",
                (0.55, 0.85, 0.1),
                joints=(("pull", "prismatic", "-X", 0.0, 0.30),),
                source="G1 Newton drawer",
            )
        )
        milestones.append("drawer_open")
    if key == "push_button_fetch":
        items.append(_button())
        milestones.append("button_pressed")
    if key == "clutter_pick":
        for i, (x, y) in enumerate(((0.56, 0.39), (0.73, 0.16), (0.73, 0.34))):
            items.append(
                Item(
                    f"clutter{i}",
                    "box",
                    "distractor",
                    (x, y, 0.821),
                    (0.09, 0.07, 0.08),
                    "source",
                    (0.22, 0.42, 0.89),
                    0.35,
                )
            )
    size = (0.21, 0.36, 0.18) if wide else (0.064, 0.064, 0.12)
    items.append(
        Item(
            "payload",
            "box" if wide else "cylinder",
            "target",
            (0.77 if drawer else 0.56, 0.18 if local else 0.0, (0.765 if drawer else height) + size[2] / 2 + 0.001),
            size,
            "drawer" if drawer else "source",
            RED,
            2.0 if wide else 0.3,
            source="G1 Newton",
        )
    )
    milestones.append("bimanual_lift" if wide else "lifted")
    if drawer:
        milestones.append("held_clear")
    else:
        top = shelf_height if key == "shelf_height" else 0.78
        if not local:
            items.append(_table("shelf" if key == "shelf_height" else "destination", -2.65, 0.0, top))
        support = items[-1].name if not local else "source"
        items.append(
            Item(
                "mat",
                "mat",
                "destination",
                (0.56 if local else -2.46, -0.33 if local else 0.0, top + 0.002),
                (0.40, 0.52, 0.004) if wide else (0.32, 0.32, 0.004),
                support,
                TEAL,
            )
        )
        if key == "obstacle_slalom":
            for i, (x, y) in enumerate(((-0.6, -0.22), (-1.55, 0.22))):
                items.append(
                    Item(
                        f"gate{i}", "bollard", "obstacle", (x, y, 0.42), (0.26, 0.60, 0.84), "floor", (0.92, 0.59, 0.13)
                    )
                )
                milestones.append(f"gate{i}_passed")
        if key == "async_dynamic_obstacle":
            items.append(
                Item(
                    "blocker", "barrier", "obstacle", (-1.25, -1.0, 0.8), (0.36, 0.4, 1.60), "floor", (0.2, 0.39, 0.78)
                )
            )
        if suite == "async":
            milestones.append("motion_complete")
        milestones.append("placed")
    return Benchmark("g1_" + key, suite, instruction, tuple(items), tuple(milestones))


def catalog(shelf_height=0.96):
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
                    (0.5785, 0.18, 0.0707),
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
        ),
        Benchmark(
            "g1_press_button",
            "arena",
            "Depress the spring button by more than 8 mm.",
            (_floor(), table, _button()),
            ("press_button",),
        ),
        Benchmark(
            "g1_lift_object",
            "arena",
            "Raise the block 10 cm above its resting height.",
            (
                _floor(),
                table,
                Item(
                    "payload",
                    "box",
                    "target",
                    (0.54, 0.12, 0.831),
                    (0.05, 0.1, 0.1),
                    "source",
                    RED,
                    0.2,
                    source="Arena procedural_cube",
                ),
            ),
            ("lift_object",),
        ),
        _bedroom(
            "door",
            (3.55, 2.58),
            "Cross the narrow doorway without touching the walls or door.",
            ("door_entered", "door_passed"),
        ),
        _bedroom("goto", (5.13, 1.45), "Walk around the bed to the teal goal.", ("goal_reached",)),
        _bedroom("push", (5.42, 3.0), "Push the box 30 cm along the floor without tipping it.", ("pushed",)),
        _bedroom(
            "crouch",
            (3.5, 1.65),
            "Crouch and pass under the table without impact.",
            ("under_table", "clearance_passed"),
        ),
        _bedroom("sit", (6.15, 3.72), "Sit on the chair with sustained seat support.", ("seated",)),
        _transfer("pick_place_local", "locomanip", "Lift the cylinder and place it upright on the teal mat."),
        _transfer("room_transfer", "locomanip", "Carry the cylinder to the mat on the opposite table."),
        _transfer("clutter_pick", "locomanip", "Transfer the red cylinder without disturbing the blue blocks."),
        _transfer("bimanual_box", "locomanip", "Lift the wide box with both hands and transfer it to the far mat."),
        _transfer("shelf_height", "locomanip", "Transfer the cylinder to the raised shelf.", shelf_height=shelf_height),
        _transfer(
            "obstacle_slalom", "visnav", "Carry the cylinder past the first post on +Y and the second on -Y to the mat."
        ),
        _transfer("drawer_open_pick", "contact", "Pull the drawer out 20 cm, then lift and hold the cylinder."),
        _transfer("push_button_fetch", "contact", "Press the button before lifting and placing the cylinder."),
        _transfer("async_moving_target", "async", "Carry the cylinder to the mat after it shifts."),
        _transfer("async_dynamic_obstacle", "async", "Avoid the moving barrier and transfer the cylinder."),
        Benchmark(
            "g1_box_lift_floor",
            "industrial",
            "Lift the floor box until its centre reaches 55 cm.",
            (
                _floor(),
                Item(
                    "payload",
                    "box",
                    "target",
                    (0.52, 0.0, 0.1034),
                    tuple(GEOMETRY["roboenv"]["size"]),
                    "floor",
                    RED,
                    1.5,
                    math.pi / 2,
                    source=GEOMETRY["roboenv"]["source"],
                ),
            ),
            ("floor_lift",),
        ),
        Benchmark(
            "g1_push_cart_forward",
            "industrial",
            "Roll the cart forward into the teal zone.",
            (
                _floor(),
                Item(
                    "cart",
                    "cart",
                    "target",
                    (0.8, 0.0, 0.16),
                    (0.58, 0.56, 0.9),
                    "floor",
                    joints=tuple((f"wheel{i}", "revolute", "Y", None, None) for i in range(4)),
                ),
                Item("goal", "zone", "destination", (2.0, 0.0, 0.001), (0.9, 0.9, 0.002), "floor", TEAL),
            ),
            ("parked",),
        ),
    ]
    return {t.name: t for t in tasks}


TASKS = catalog()

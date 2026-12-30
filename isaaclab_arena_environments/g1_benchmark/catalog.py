# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""G1 benchmark layouts in metres, with offline object annotations."""

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ASSETS = json.loads(Path(__file__).with_name("simready_assets.json").read_text())
GALILEO = "galileo_g1_locomanip_pick_and_place"
OAK = (0.611, 0.452, 0.287)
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

    asset: str | None = None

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
            if obj.asset:
                fields.update(ASSETS[obj.asset])
                fields["source"] = fields["url"]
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
        items.append(
            Item(
                "table_top",
                "table",
                "clearance",
                (0.0, 1.25, 0.6125),
                (1.4, 0.7, 1.225),
                "floor",
                asset="table",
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
        for i, (x, y) in enumerate(((0.56, 0.39), (0.73, 0.16), (0.73, 0.34))):
            items.append(
                Item(
                    f"clutter{i}",
                    ("cup", "box", "box")[i],
                    "distractor",
                    (x, y, 0.821),
                    (0.09, 0.07, 0.08),
                    "source",
                    (0.22, 0.42, 0.89),
                    0.35,
                    asset=("cup", "box", "box")[i],
                )
            )
    size = (0.21, 0.36, 0.18) if wide else (0.064, 0.064, 0.12)
    items.append(
        Item(
            "payload",
            "box" if wide else "cylinder",
            "target",
            (
                0.69 if drawer else 0.56,
                0.18 if local else 0.0,
                (0.785 if drawer else height) + size[2] / 2 + 0.001,
            ),
            size,
            "drawer" if drawer else "source",
            RED,
            2.0 if wide else 0.3,
            asset="box" if wide else "can",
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
                (0.56 if local else -2.50, -0.33 if local else 0.0, top + 0.002),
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
                    asset="box",
                ),
            ),
            ("lift_object",),
        ),
        _bedroom(
            "door",
            "Cross the narrow doorway without touching the walls or door.",
            ("door_entered", "door_passed"),
        ),
        _bedroom("goto", "Walk around the sofa to the teal goal.", ("goal_reached",)),
        _bedroom("push", "Push the box 30 cm along the floor without tipping it.", ("pushed",)),
        _bedroom(
            "crouch",
            "Crouch and pass under the table without impact.",
            ("under_table", "clearance_passed"),
        ),
        _bedroom("sit", "Sit on the chair with sustained seat support.", ("seated",)),
        _transfer("pick_place_local", "locomanip", "Lift the can and place it upright on the teal mat."),
        _transfer("room_transfer", "locomanip", "Carry the can to the mat on the opposite table."),
        _transfer(
            "clutter_pick",
            "locomanip",
            "Transfer the beverage can without disturbing the other objects.",
        ),
        _transfer(
            "bimanual_box",
            "locomanip",
            "Lift the wide box with both hands and transfer it to the far mat.",
        ),
        _transfer(
            "shelf_height",
            "locomanip",
            "Transfer the can to the raised shelf.",
            shelf_height=shelf_height,
        ),
        _transfer(
            "obstacle_slalom",
            "visnav",
            "Carry the can past the first post on +Y and the second on -Y to the mat.",
        ),
        _transfer("drawer_open_pick", "contact", "Pull the drawer out 20 cm, then lift and hold the can."),
        _transfer("push_button_fetch", "contact", "Press the button before lifting and placing the can."),
        _transfer("async_moving_target", "async", "Carry the can to the mat after it shifts."),
        _transfer("async_dynamic_obstacle", "async", "Avoid the moving barrier and transfer the can."),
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
                    (0.302, 0.152, 0.205),
                    "floor",
                    RED,
                    1.5,
                    math.pi / 2,
                    asset="box",
                ),
            ),
            ("floor_lift",),
        ),
        Benchmark(
            "g1_push_cart_forward",
            "industrial",
            "Push the cart forward into the teal zone.",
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
        ),
    ]

    walls = tuple(
        Item(f"room_{i}", "wall", "background", pos, (0.18, 10.0, 3.5), yaw=yaw, asset="wall")
        for i, (pos, yaw) in enumerate(
            [
                ((5.0, 0.0, 1.75), 0.0),
                ((-5.0, 0.0, 1.75), math.pi),
                ((0.0, 5.0, 1.75), math.pi / 2),
                ((0.0, -5.0, 1.75), -math.pi / 2),
            ]
        )
    )
    walls += (
        Item(
            "lounge",
            "sofa",
            "background",
            (2.6, 4.25, 0.436),
            (0.89, 2.28, 0.872),
            yaw=-math.pi / 2,
            asset="sofa",
        ),
        Item(
            "sideboard",
            "table",
            "background",
            (4.28, 1.1, 0.36),
            (2.0, 0.8, 0.72),
            yaw=math.pi / 2,
            asset="table",
        ),
        Item(
            "parcel",
            "box",
            "background",
            (4.24, 1.45, 0.876),
            (0.45, 0.36, 0.312),
            yaw=0.32,
            asset="box",
        ),
        Item(
            "guest_seat",
            "chair",
            "background",
            (3.57, 0.63, 0.425),
            (0.448, 0.473, 0.85),
            yaw=1.24,
            asset="chair",
        ),
    )

    def clear_hands(task):
        # At reset the extended hands overlap a 0.78 m table at x=0.39.
        # Shift the whole source assembly, including its local destination.
        shifted = []
        for item in task.items:
            if item.name in ("source", "drawer") or item.support in ("source", "drawer"):
                x, y, z = item.center
                item = replace(item, center=(x + 0.23, y, z))
            shifted.append(item)
        return replace(task, items=tuple(shifted) + walls)

    return {t.name: t if t.name == GALILEO else clear_hands(t) for t in tasks}


TASKS = catalog()

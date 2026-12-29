# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Regenerate compact collision geometry from local HALO and RoboEnv assets."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path


def numbers(text):
    return tuple(map(float, text.split()))


def bounds(path):
    with path.open() as stream:
        xyz = [numbers(line[2:])[:3] for line in stream if line.startswith("v ")]
    return [round(max(axis) - min(axis), 6) for axis in zip(*xyz)]


def convert(scene, bedroom, data):
    root = ET.parse(scene / "halo_bedroom_objects.xml")
    layout = json.loads((scene / "halo_bedroom.json").read_text())
    objects = {}
    for body in root.findall("./worldbody/body"):
        if body.attrib["name"] not in ("chair", "table", "door_leaf"):
            continue
        qw, _, _, qz = numbers(body.get("quat", "1 0 0 0"))
        yaw = 2 * math.atan2(qz, qw)
        for geom in body.findall("geom[@type='box']"):
            x, y, z = numbers(geom.get("pos"))
            offsets = (x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw), z)
            objects[geom.get("name")] = dict(
                center=[round(a + b, 6) for a, b in zip(numbers(body.get("pos")), offsets)],
                size=[2 * v for v in numbers(geom.get("size"))],
                yaw=round(yaw, 6),
            )
    for geom in root.findall("./worldbody/geom[@type='box']"):
        objects[geom.get("name")] = dict(
            center=numbers(geom.get("pos")),
            size=[2 * v for v in numbers(geom.get("size"))],
            yaw=numbers(geom.get("euler"))[-1],
        )
    box = bounds(bedroom / "objects/box_object.obj")
    objects["box"] = dict(center=[*layout["box"]["pos"][:2], box[2] / 2 + 0.001], size=box, yaw=-math.pi / 2)
    model = "assets/objects/models/000/coacd_0.05/curobo_collision.obj"
    return {"halo": objects, "roboenv": {"source": model, "size": bounds(data / model)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scene", "bedroom", "data"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = convert(args.scene, args.bedroom, args.data)
    Path(__file__).with_name("geometry.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Replay identical samples through the installed reference code and Arena's real task graph.

Set KINEX_SIM_ROOT and HALO_CAMPAIGN for a standalone checkout. Loading just the
definitions avoids importing either simulator or mutating the campaign checkout.
"""

import ast
import math
import os
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from isaaclab_arena_environments.g1_benchmark import metrics
from isaaclab_arena_environments.g1_benchmark.catalog import TASKS

KINEX = Path(os.getenv("KINEX_SIM_ROOT") or Path(__file__).resolve().parents[4])
CAMPAIGN = Path(
    os.getenv(
        "HALO_CAMPAIGN", KINEX.parent.parent / "SL/IsaacLab-Imitation/experiments/campaigns/2026-11-29-halo-tasks"
    )
)


def definition(path, name, **deps):
    if not path.is_file():
        pytest.skip(f"Missing external scoring reference: {path}")
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", None) == name]
    assert len(tree.body) == 1
    scope = dict(np=np, deque=deque, **deps)
    exec(compile(tree, str(path), "exec"), scope)
    return scope[name]


def tensor(value):
    return torch.tensor([value], dtype=torch.float64)


class Contact:
    """One pair of bodies. Pose, normal and force use the reporting body's frame convention."""

    sensor_count = filter_count = 1
    max_contact_data_count = 8
    force = 0.0
    height = 0.45
    nz = 1.0
    friction = 0.0

    def __init__(self):
        self.contact_view = self

    @property
    def data(self):
        return NS(normal_force_matrix_w=NS(torch=tensor([[[0.0, 0.0, self.force]]])))

    def read_normal_contact_data(self, forces, positions, normals, separations, counts, starts):
        counts.fill_(1)
        starts.zero_()
        positions[0, 2] = self.height
        normals[0, 2] = -self.nz
        forces[0] = self.force
        return 1

    def read_friction_contact_data(self, forces, positions, counts, starts):
        counts.fill_(1)
        starts.zero_()
        positions[0, 2] = self.height
        forces[0, 2] = -self.friction
        return 1


class Scene(dict):
    env_origins = torch.zeros(1, 3)


class Trace:
    def __init__(self, name):
        from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime

        prepare_standalone_runtime()
        from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
        from isaaclab_arena_environments.g1_benchmark.tasks import WholeBodyTask

        self.spec = TASKS["g1_" + name]
        self.device = "cpu"
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)
        self.common_step_counter = 0
        self.arena_world = NS(get_pose_e=lambda name: self.poses[name])
        self.poses = {i.name: tensor([*i.center, 0.0, 0.0, 0.0, 1.0]) for i in self.spec.items}
        self.poses["robot"] = tensor([0.0, 0.0, 0.795, 0.0, 0.0, 0.0, 1.0])
        self.scene = Scene(
            robot=NS(
                body_names=["torso_link"],
                data=NS(
                    projected_gravity_b=NS(torch=tensor([0.0, 0.0, -1.0])),
                    body_link_quat_w=NS(torch=tensor([[0.0, 0.0, 0.0, 1.0]])),
                ),
            )
        )
        for item in self.spec.items:
            self.scene[item.name] = NS(
                joint_names=[j[0] for j in item.joints],
                data=NS(
                    root_link_lin_vel_w=NS(torch=tensor([0.07, 0.0, 0.0])),
                    joint_pos=NS(torch=tensor([0.0] * len(item.joints))),
                ),
            )
        task = WholeBodyTask(self.spec)
        for key in vars(task.get_scene_cfg() or NS()):
            self.scene[key] = Contact()
        cfg = task.get_termination_cfg()
        self.tracker = ProgressTracker(cfg.success, 1, "cpu")
        self.failures = cfg.failures
        self.failed = False

    def step(self):
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.tracker.step(self, self.episode_length_buf)
        for term in self.failures.values():
            self.failed |= bool(term.func(self, **term.params)[0])
        return metrics.update(self, self.spec)

    def passed(self):
        return bool(self.tracker.is_complete()[0]) and not self.failed


@pytest.mark.parametrize(
    "task,force,ticks,expected",
    [
        ("sit", 60.0, 50, False),
        ("sit", 110.0, 50, True),
        ("sit", 100.0, 49, False),
        ("sit", 100.0, 50, True),
        ("sit", 120.0, 50, True),
        ("sit", 130.0, 50, False),
        ("sit", 140.0, 50, False),
        ("door", 0.8, 5, True),
        ("door", 1.0, 5, False),
        ("door", 1.2, 5, False),
        ("crouch", 0.8, 5, True),
        ("crouch", 1.0, 5, False),
        ("crouch", 1.2, 5, False),
        ("goto", 0.25, 5, True),
        ("goto", 0.6, 5, True),
        ("goto", 1.1, 5, False),
        ("push", 0.29, 12, False),
        ("push", 0.31, 12, True),
        ("push", 0.4, 12, True),
    ],
)
def test_halo(task, force, ticks, expected, monkeypatch):
    import mujoco

    path = KINEX / "simulators/halo/kinex_sim_halo/scoring.py"
    hip = definition(path, "hip_support")
    evidence = definition(path, "Evidence", hip_support=hip)()
    judge = definition(CAMPAIGN / "run.py", "judge")
    e = Trace("halo_" + task)
    con = {k: [] for k in evidence.peaks}
    log = {k: [] for k in ("pose", "tilt", "torso_tilt", "box", "top")}
    ctx = NS(log=log, contact=con)
    ctx.env = NS(
        m=NS(
            geom=lambda _: NS(id=0),
            geom_size=np.array([[0.0, 0.0, 0.019]]),
            geom_bodyid=[0, 1],
            body=lambda _: NS(name="left_hip_pitch_link"),
        ),
        d=NS(geom_xpos=np.array([[0.0, 0.0, 0.431]])),
        robot_geoms={1},
    )
    params = {
        "target": np.array([3.0, 0.0]),
        "chair": {"pos": np.array([0.645, 0.846])},
        "table": {"pos": [0.0, 1.25], "size": [1.4, 0.7], "yaw": 0.0, "top": 1.225},
    }
    layout = {"sit": "chair", "door": "door", "crouch": "table"}.get(task, task)
    for i in range(ticks):
        r = e.poses["robot"][0]
        for values in con.values():
            values.append(0.0)
        if task == "sit":
            r[:3] = torch.tensor([0.645, 0.846, 0.55])
            sensor = e.scene["seat_contact"]
            sensor.force = 0.0 if force == 120.0 and i == 20 else force
            sensor.height = 0.40 if force == 130.0 else 0.45
            sensor.nz = 0.6 if force == 140.0 else 1.0
            con["seat"][-1] = sensor.force
            frame = np.array([[0.0, 0.0, sensor.nz], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            ctx.env.d.contact = [NS(geom1=0, geom2=1, pos=[0.0, 0.0, sensor.height], frame=frame)]
            monkeypatch.setattr(
                mujoco, "mj_contactForce", lambda m, d, k, w: w.__setitem__(slice(None), [sensor.force, 0, 0, 0, 0, 0])
            )
        elif task in ("door", "crouch"):
            r[0 if task == "door" else 1] = [0.0, 0.4, 1.1, 1.3, 2.0][i]
            hit = force if i == 2 else 0.0
            con["wall" if task == "door" else "table"][-1] = hit
            e.scene["hit_" + metrics.hazards(e.spec)[0]].force = hit
        elif task == "goto":
            r[0] = 3.0 - force
        else:
            box = e.poses["box"][0]
            box[0] = 0.98 + (force if i else 0.0)
            if force == 0.4:
                box[3] = 0.3
            log["box"].append(box[:3].tolist())
        log["pose"].append([float(r[0]) + (3.55 if task == "door" else 0.0), float(r[1]), float(r[2])])
        for k in ("tilt", "torso_tilt", "top"):
            log[k].append(0.0)
        evidence.sample(ctx)
        m = e.step()
    if task == "sit":
        evidence.finish_sit(ticks)
    ref = evidence.measures([layout], judge(task, ctx, params, False)["success"])
    assert ref["passed"] == expected == bool(m["reference_passed"])
    for key in ("door_or_wall_contact_max_N", "table_contact_max_N", "hip_top_mean_N"):
        if ref[key] is not None:
            assert m[key].item() == pytest.approx(ref[key])
    strict = expected and not (task == "goto" and force > 0.3 or task == "push" and force == 0.4)
    assert e.passed() == strict


@pytest.mark.parametrize(
    "task,case,expected,strict",
    [
        ("pick_place_local", "rocking", True, True),
        ("pick_place_local", "drift", False, False),
        ("pick_place_local", "released", True, True),
        ("pick_place_local", "touch", False, False),
        ("pick_place_local", "tilt", False, False),
        ("pick_place_local", "outside", False, False),
        ("pick_place_local", "edge", True, True),
        ("room_transfer", "rotated", True, True),
        ("shelf_height", "fall", False, False),
        ("clutter_pick", "small", True, True),
        ("clutter_pick", "large", True, False),
        ("clutter_pick", "returned", True, False),
        ("push_button_fetch", "early", False, False),
        ("push_button_fetch", "clicked", True, True),
        ("push_button_fetch", "simultaneous", True, True),
        ("drawer_open_pick", "open", True, True),
        ("drawer_open_pick", "early", True, False),
        ("drawer_open_pick", "closed", False, False),
        ("drawer_open_pick", "on_tray", False, False),
        ("drawer_open_pick", "carried", True, False),
        ("bimanual_box", "rotated", True, True),
        ("bimanual_box", "one_hand", True, False),
        ("obstacle_slalom", "carried", True, False),
        ("async_moving_target", "rocking", True, False),
        ("async_dynamic_obstacle", "rocking", True, False),
        ("pick_place_local", "unsupported", True, False),
    ],
)
def test_newton(task, case, expected, strict):
    base = KINEX / "simulators/g1_newton/kinex_sim_g1_newton"
    Judge = definition(base / "backend.py", "Judge")
    Episode = definition(base / "physics.py", "Episode")
    e = Trace(task)
    drawer = task == "drawer_open_pick"
    button = task == "push_button_fetch"
    slalom = task == "obstacle_slalom"
    kind = "drawer_fetch" if drawer else "button_fetch" if button else "fetch" if slalom else "place"
    prop = "drawer" if drawer else "button" if button else None
    names = {"target_object": "payload", **{i.name: i.name for i in e.spec.items if i.role == "distractor"}}
    goal = dict(kind=kind, open_m=0.20, distractors=list(names)[1:])
    world = dict(
        goal=goal,
        objects=[dict(name=n) for n in names],
        mannequins=[],
        static_boxes=[],
        props=[dict(name=prop, joint=dict(type="prismatic", click=0.008))] if prop else [],
    )

    def pose(name):
        p = e.poses[names[name]][0].numpy()
        return p[:3], p[3:]

    contacts = {}
    ep = NS(
        kinematic=set(),
        events={},
        object_pose=pose,
        robot_body_names={"hand"},
        object_velocity=lambda _: np.array([0.07, 0.0, 0.0]),
        evaluation_contacts=lambda: contacts,
        prop_position=lambda n: float(e.scene[n].data.joint_pos.torch[0, 0]),
    )
    ep.carried = lambda n: Episode.carried(ep, n)
    if not drawer:
        mat = e.poses["mat"][0]
        yaw = math.pi / 2 if case == "rotated" else 0.0
        mat[5:] = torch.tensor([math.sin(yaw / 2), math.cos(yaw / 2)], dtype=torch.double)
        half = np.array(e.spec.item("mat").size) / 2
        if case == "edge":
            mat[0] = 0.0
        world["static_boxes"] = [dict(name="target_mat", pos=mat[:3].numpy(), yaw=yaw, half=half)]
    judge = Judge(ep, world)
    payload = e.poses["payload"][0]
    start = payload.clone()
    for tick in range(1, 76):
        contacts.clear()
        payload.copy_(start)
        height = 0.14 if tick >= 4 and case != "carried" else 0.0
        payload[2] += height
        held = (drawer or slalom or tick < 7) and tick >= 4
        f = 1.0 if held else 0.2 if case == "released" else 0.21 if case == "touch" else 0.0
        support = 3.0 if case == "on_tray" or tick < 4 else 0.0
        if not drawer and not slalom and tick >= 7:
            payload[:2] = mat[:2]
            payload[2] = mat[2] + 0.062
            if case == "tilt":
                payload[3] = 0.2
            if case == "edge":
                payload[0] += half[0]
            if case == "outside":
                payload[0] += 0.17
            if case == "rotated":
                payload[0] += 0.24 if task == "bimanual_box" else 0.12
                payload[1] += 0.13
            if case in ("rocking", "drift") and tick in (46, 66):
                payload[0] += 0.004 if case == "rocking" else 0.011
            support = 0.0 if case == "unsupported" else 3.0
        contacts["target_object", "hand"] = f
        contacts["target_object", "world:table"] = support
        e.scene["robot_contact"].force = f
        e.scene["support_contact"].force = support
        if not drawer:
            e.scene["mat_contact"].force = support
        if "left_contact" in e.scene:
            e.scene["left_contact"].force = f
            e.scene["right_contact"].force = 0.0 if case == "one_hand" else f
        if "clutter0" in e.poses:
            delta = 0.04 if case == "small" else 0.06
            if case == "returned" and tick > 20:
                delta = 0.0
            e.poses["clutter0"][0, 0] = e.spec.item("clutter0").center[0] + delta
        if prop:
            when = {"simultaneous": 4, "early": 6, "closed": 99}.get(case, 2)
            e.scene[prop].data.joint_pos.torch[0, 0] = (0.2 if drawer else 0.008) if tick == when else 0.0
        if case == "fall" and tick <= 50:
            e.poses["robot"][0, 2] = 0.29
        if case == "fall" and tick > 50:
            e.poses["robot"][0, 2] = 0.795
        if "peak_source" in e.scene:
            peak = 2.0 if tick == 3 else 0.8 if tick == 4 else 0.0
            contacts["hand", "world:table"] = peak
            e.scene["peak_source"].force = peak
        judge.sample(NS(low=tick if case == "fall" and tick <= 50 else 0))
        m = e.step()
        ref = judge.measures()
        for key in ("lifted", "on_mat", "released", "placed_on_target", "held", "button_clicked_before_lift", "falls"):
            if key in ref:
                assert m[key].item() == ref[key], (tick, key)
        for key in ("drift_1s_m", "object_speed_m_s", "drawer_max_open_m", "distractor_max_displacement_m"):
            if key in ref:
                assert m[key].item() == pytest.approx(ref[key]), (tick, key)
        assert bool(m["reference_passed"]) == ref["passed"], tick
    assert bool(m["reference_passed"]) == expected
    assert e.passed() == strict
    for key, value in judge.scene_metrics()["peak_contact_N"].items():
        assert m["peak_" + key + "_N"].item() == pytest.approx(value)

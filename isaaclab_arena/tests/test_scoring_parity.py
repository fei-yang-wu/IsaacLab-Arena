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
import re
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from isaaclab_arena_environments.g1_benchmark import cart_physics, metrics
from isaaclab_arena_environments.g1_benchmark.catalog import GALILEO, TASKS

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
            if task == "crouch":
                # Crouch below 0.68 m while passing under the overhead table, stand back up after clearing it.
                r[2] = 0.60 if i in (2, 3) else 0.795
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


def test_inspire_and_dex3_hand_contact_regexes():
    """Verify WholeBodyTask hand contact sensors match all Inspire 5-finger and Dex3 3-finger links."""
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime

    prepare_standalone_runtime()
    from isaaclab_arena_environments.g1_benchmark.tasks import HAND_CONTACT_PATTERNS, WholeBodyTask

    scene_cfg = WholeBodyTask(TASKS["g1_bimanual_box"]).get_scene_cfg()
    left_expr = scene_cfg.left_contact.filter_prim_paths_expr[0]
    right_expr = scene_cfg.right_contact.filter_prim_paths_expr[0]
    assert left_expr == "{ENV_REGEX_NS}/" + HAND_CONTACT_PATTERNS["left"]
    assert right_expr == "{ENV_REGEX_NS}/" + HAND_CONTACT_PATTERNS["right"]

    left_re = re.compile("^" + HAND_CONTACT_PATTERNS["left"] + "$")
    right_re = re.compile("^" + HAND_CONTACT_PATTERNS["right"] + "$")

    inspire_finger_suffixes = (
        "index_proximal",
        "index_intermediate",
        "middle_proximal",
        "middle_intermediate",
        "ring_proximal",
        "ring_intermediate",
        "pinky_proximal",
        "pinky_intermediate",
        "thumb_proximal_base",
        "thumb_proximal",
        "thumb_intermediate",
        "thumb_distal",
    )
    assert len(inspire_finger_suffixes) * 2 == 24

    left_links = (
        [f"L_{s}" for s in inspire_finger_suffixes]
        + ["L_hand_base_link", "left_hand_base_link", "left_wrist_yaw_link"]
        + [
            "left_hand_palm_link",
            "left_hand_thumb_0_link",
            "left_hand_thumb_1_link",
            "left_hand_thumb_2_link",
            "left_hand_index_0_link",
            "left_hand_index_1_link",
            "left_hand_middle_0_link",
            "left_hand_middle_1_link",
        ]
    )
    right_links = (
        [f"R_{s}" for s in inspire_finger_suffixes]
        + ["R_hand_base_link", "right_hand_base_link", "right_wrist_yaw_link"]
        + [
            "right_hand_palm_link",
            "right_hand_thumb_0_link",
            "right_hand_thumb_1_link",
            "right_hand_thumb_2_link",
            "right_hand_index_0_link",
            "right_hand_index_1_link",
            "right_hand_middle_0_link",
            "right_hand_middle_1_link",
        ]
    )
    non_hand_links = (
        "pelvis",
        "torso_link",
        "head_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_roll_link",
        "right_wrist_pitch_link",
    )

    for link in left_links:
        assert left_re.match(f"Robot/{link}"), f"left regex missed {link}"
        assert not right_re.match(f"Robot/{link}"), f"right regex falsely matched {link}"
    for link in right_links:
        assert right_re.match(f"Robot/{link}"), f"right regex missed {link}"
        assert not left_re.match(f"Robot/{link}"), f"left regex falsely matched {link}"
    for link in non_hand_links:
        assert not left_re.match(f"Robot/{link}"), f"left regex falsely matched non-hand {link}"
        assert not right_re.match(f"Robot/{link}"), f"right regex falsely matched non-hand {link}"


@pytest.mark.parametrize(
    "left_n,right_n,support_n,height_m,expected",
    [
        (5.0, 0.0, 0.0, 0.60, False),  # single-hand / one wrist alone cannot certify floor lift
        (0.0, 5.0, 0.0, 0.60, False),  # right hand alone cannot certify floor lift
        (5.0, 5.0, 1.0, 0.60, False),  # still supported by floor/pedestal
        (5.0, 5.0, 0.0, 0.50, False),  # below 0.55 m target height
        (5.0, 5.0, 0.0, 0.60, True),  # bilateral contact, clear of support, >= 0.55 m
    ],
)
def test_floor_lift_requires_bilateral_contact(left_n, right_n, support_n, height_m, expected):
    e = Trace("box_lift_floor")
    e.poses["payload"][0, 2] = height_m
    e.scene["left_contact"].force = left_n
    e.scene["right_contact"].force = right_n
    e.scene["robot_contact"].force = max(left_n, right_n)
    e.scene["support_contact"].force = support_n
    for _ in range(12):
        m = e.step()
    assert bool(m["bilateral_contact"]) == (left_n > 0.5 and right_n > 0.5)
    assert e.passed() == expected


def test_halo_crouch_rejects_upright_walk():
    """An upright walking negative control (z=0.795 m) under the table must fail g1_halo_crouch."""
    e = Trace("halo_crouch")
    for y in (0.0, 0.4, 1.1, 1.3, 2.0):
        e.poses["robot"][0, 1] = y
        e.poses["robot"][0, 2] = 0.795  # stays upright (not < 0.68 m)
        m = e.step()
    assert bool(m["ever_under_table_geom"]) is True
    assert bool(m["ever_under_table"]) is False
    assert e.passed() is False


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("clean_upright", True),
        ("tipped_then_recovered", False),
        ("lifted_off_floor_then_lowered", False),
    ],
)
def test_halo_push_continuous_uprightness_and_floor_contact(mode, expected):
    e = Trace("halo_push")
    rest_z = e.spec.item("box").center[2]
    for tick in range(1, 16):
        box = e.poses["box"][0]
        box[0] = 0.98 + (0.35 if tick >= 3 else 0.0)
        box[2] = rest_z
        box[3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
        if mode == "tipped_then_recovered" and tick == 4:
            # Tip severely on tick 4 (upright_cos = 1 - 2*0.25 = 0.50 <= 0.95), then recover.
            box[3] = 0.5
        if mode == "lifted_off_floor_then_lowered" and tick == 4:
            # Lift 12 cm off floor on tick 4, then set back down.
            box[2] = rest_z + 0.12
        m = e.step()
    assert bool(m["box_ever_tipped"]) == (mode == "tipped_then_recovered")
    assert bool(m["box_ever_off_floor"]) == (mode == "lifted_off_floor_then_lowered")
    assert e.passed() == expected


def test_clutter_pick_inplace_tipping_fails_disturbed():
    """Tipping a distractor in place (0 cm XY displacement, upright_cos < 0.85) must trigger disturbed."""
    e = Trace("clutter_pick")
    mat = e.poses["mat"][0]
    payload = e.poses["payload"][0]
    for tick in range(1, 25):
        if tick < 4:
            payload[2] = e.spec.item("payload").center[2] + 0.15
            e.scene["robot_contact"].force = 2.0
            e.scene["support_contact"].force = 0.0
            e.scene["mat_contact"].force = 0.0
        else:
            payload[:2] = mat[:2]
            payload[2] = mat[2] + 0.062
            e.scene["robot_contact"].force = 0.0
            e.scene["support_contact"].force = 3.0
            e.scene["mat_contact"].force = 3.0
        # Keep distractor XY fixed (0.0 m displacement), but tip it on tick 5 (upright_cos ~ 0.755 < 0.85)
        # and right it back on tick 6 to verify tipping latches permanently.
        if tick == 5:
            e.poses["clutter0"][0, 3:7] = torch.tensor([0.35, 0.0, 0.0, math.sqrt(1 - 0.35**2)], dtype=torch.float64)
        else:
            e.poses["clutter0"][0, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
        m = e.step()
    assert m["distractor_displacement_m"].item() == pytest.approx(0.0)
    assert m["distractor_worst_upright_cos"].item() < 0.85
    assert bool(m["distractor_tipped"]) is True
    assert bool(metrics.failed(e, e.spec, "disturbed")[0]) is True
    assert e.passed() is False


class _AsyncTrace(Trace):
    """Trace helper that also executes WholeBodyTask's real move_prop event on every tick."""

    def __init__(self, name):
        super().__init__(name)
        from isaaclab_arena_environments.g1_benchmark.tasks import WholeBodyTask

        self.step_dt = 0.02
        self.g1_benchmark = self.spec
        prop_name = "mat" if name.endswith("target") else "blocker"
        self.prop_name = prop_name
        prop_item = self.spec.item(prop_name)
        prop_pose = self.poses[prop_name]

        def write(*, root_pose, env_ids):
            prop_pose[env_ids] = root_pose.to(dtype=prop_pose.dtype)

        self.scene[prop_name] = NS(
            cfg=NS(init_state=NS(pos=prop_item.center)),
            data=NS(
                root_pose_w=NS(torch=prop_pose),
                root_link_lin_vel_w=NS(torch=tensor([0.0, 0.0, 0.0])),
                joint_pos=NS(torch=tensor([])),
            ),
            write_root_pose_to_sim_index=write,
        )
        events_cfg = WholeBodyTask(self.spec).get_events_cfg()
        self._move_event = events_cfg.move_prop

    def step(self):
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._move_event.func(self, torch.tensor([0], dtype=torch.long), **self._move_event.params)
        self.tracker.step(self, self.episode_length_buf)
        for term in self.failures.values():
            self.failed |= bool(term.func(self, **term.params)[0])
        return metrics.update(self, self.spec)


def test_async_moving_target_wait_only_vs_reactive_carry():
    # 1. Wait-only baseline: stand still for 20 s (1000 ticks) -> NEVER triggers shift or motion_complete!
    wait_env = _AsyncTrace("async_moving_target")
    for _ in range(1000):
        m_wait = wait_env.step()
    assert m_wait["async_trigger_step"].item() == -1
    assert m_wait["motion_m"].item() == pytest.approx(0.0)
    assert bool(m_wait["motion_complete"]) is False
    assert wait_env.passed() is False

    # 2. Approaching within 1.8 m WITHOUT lifting also NEVER triggers!
    no_lift = _AsyncTrace("async_moving_target")
    no_lift.poses["robot"][0, 0] = -1.2  # 1.3 m from mat at x=-2.50, but payload untouched
    for _ in range(100):
        m_nl = no_lift.step()
    assert m_nl["async_trigger_step"].item() == -1
    assert bool(m_nl["motion_complete"]) is False

    # 3. Lift + approach within 1.8 m triggers shift (+0.36 m over 1.0 s).
    #    Placing at the OLD mat position (y=0.0) FAILS; adapting to the NEW shifted mat (y=+0.36) PASSES!
    for adapt in (False, True):
        env = _AsyncTrace("async_moving_target")
        payload = env.poses["payload"][0]
        start_z = env.spec.item("payload").center[2]
        trigger_seen = None
        for tick in range(1, 140):
            if tick < 10:
                # Approach source at x=0.35 (dist to mat = 2.85 m > 1.8 m), not yet lifted.
                env.poses["robot"][0, 0] = 0.35
                env.scene["robot_contact"].force = 0.0
                env.scene["support_contact"].force = 3.0
                env.scene["mat_contact"].force = 0.0
            elif tick < 20:
                # Lift at source (x=0.35, dist=2.85 m > 1.8 m) for 0.2 s (< 0.5 s carry delay): not triggered yet!
                env.poses["robot"][0, 0] = 0.35
                payload[2] = start_z + 0.15
                env.scene["robot_contact"].force = 2.0
                env.scene["support_contact"].force = 0.0
                env.scene["mat_contact"].force = 0.0
            elif tick < 80:
                # Walk toward mat (x=-1.0 -> dist=1.5 m <= 1.8 m) while carrying -> triggers on tick 20!
                env.poses["robot"][0, 0] = -1.0
                payload[0] = -1.0
                payload[2] = start_z + 0.15
                env.scene["robot_contact"].force = 2.0
                env.scene["support_contact"].force = 0.0
                env.scene["mat_contact"].force = 0.0
            else:
                # Place after 1.0 s shift completes (tick 20 + 50 = 70).
                target_y = float(env.poses["mat"][0, 1]) if adapt else 0.0
                payload[0] = float(env.poses["mat"][0, 0])
                payload[1] = target_y
                payload[2] = float(env.poses["mat"][0, 2]) + 0.062
                env.scene["robot_contact"].force = 0.0
                env.scene["support_contact"].force = 3.0 if adapt else 0.0
                env.scene["mat_contact"].force = 3.0 if adapt else 0.0
            m = env.step()
            if tick == 19:
                assert m["async_trigger_step"].item() == -1
            if tick == 20:
                trigger_seen = m["async_trigger_step"].item()
                assert trigger_seen == 20
                assert m["motion_m"].item() == pytest.approx(0.0)
            if tick == 45:
                # Halfway through 1.0 s shift (25 ticks * 0.02 s = 0.5 s).
                assert m["motion_m"].item() == pytest.approx(0.18)
                assert bool(m["motion_complete"]) is False
            if tick == 70:
                assert m["motion_m"].item() == pytest.approx(0.36)
                assert bool(m["motion_complete"]) is True
        assert trigger_seen == 20
        assert env.passed() is adapt

    # 4. Carry fallback: lifting and holding at source (dist > 1.8 m) triggers 0.5 s after lift.
    carry_env = _AsyncTrace("async_moving_target")
    carry_env.poses["robot"][0, 0] = 0.35
    carry_env.poses["payload"][0, 2] = carry_env.spec.item("payload").center[2] + 0.15
    carry_env.scene["robot_contact"].force = 2.0
    carry_env.scene["support_contact"].force = 0.0
    for tick in range(1, 35):
        m_c = carry_env.step()
        if tick < 26:
            assert m_c["async_trigger_step"].item() == -1
    assert m_c["async_trigger_step"].item() == 26


def test_async_dynamic_obstacle_wait_only_and_corridor_trigger():
    # 1. Wait-only baseline: stand still for 20 s (1000 ticks) at x=0.0 -> NEVER triggers!
    wait_env = _AsyncTrace("async_dynamic_obstacle")
    for _ in range(1000):
        m_wait = wait_env.step()
    assert m_wait["async_trigger_step"].item() == -1
    assert m_wait["motion_m"].item() == pytest.approx(0.0)
    assert bool(m_wait["motion_complete"]) is False
    assert wait_env.passed() is False

    # 2. Lift at source (x=0.35 >= 0.2) does NOT trigger; entering corridor (x < 0.2) triggers 1.5 s sweep.
    for collide in (True, False):
        env = _AsyncTrace("async_dynamic_obstacle")
        payload = env.poses["payload"][0]
        start_z = env.spec.item("payload").center[2]
        for tick in range(1, 165):
            if tick < 15:
                env.poses["robot"][0, 0] = 0.35
                payload[2] = start_z + 0.15
                env.scene["robot_contact"].force = 2.0
                env.scene["support_contact"].force = 0.0
                env.scene["mat_contact"].force = 0.0
            elif tick < 100:
                # Enter corridor (x = 0.10 < 0.2) on tick 15 -> triggers 1.5 s (75-tick) sweep!
                env.poses["robot"][0, 0] = 0.10 if tick < 30 else -1.25
                payload[0] = env.poses["robot"][0, 0]
                payload[2] = start_z + 0.15
                env.scene["robot_contact"].force = 2.0
                env.scene["support_contact"].force = 0.0
                env.scene["mat_contact"].force = 0.0
                env.scene["hit_blocker"].force = 5.0 if (collide and tick == 50) else 0.0
            else:
                env.scene["hit_blocker"].force = 0.0
                payload[:2] = env.poses["mat"][0, :2]
                payload[2] = float(env.poses["mat"][0, 2]) + 0.062
                env.scene["robot_contact"].force = 0.0
                env.scene["support_contact"].force = 3.0
                env.scene["mat_contact"].force = 3.0
            m = env.step()
            if tick == 14:
                assert m["async_trigger_step"].item() == -1
            if tick == 15:
                assert m["async_trigger_step"].item() == 15
                assert m["motion_m"].item() == pytest.approx(0.0)
            if tick == 90:
                # 75 ticks * 0.02 s = 1.5 s after trigger tick 15 -> full +2.0 m sweep complete.
                assert m["motion_m"].item() == pytest.approx(2.0)
                assert bool(m["motion_complete"]) is True
        assert env.passed() is (not collide)


def test_async_trigger_step_resets_cleanly_on_partial_vector_reset():
    """Verify vector env partial reset clears async_trigger_step only for reset rows."""
    spec = TASKS["g1_async_moving_target"]
    mat_center = spec.item("mat").center
    mat_poses = torch.tensor([[*mat_center, 0.0, 0.0, 0.0, 1.0]] * 2, dtype=torch.float64)
    robot_poses = torch.tensor(
        [[-1.0, 0.0, 0.795, 0.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.795, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64
    )
    payload_poses = torch.tensor(
        [[0.79, 0.0, spec.item("payload").center[2] + 0.15, 0.0, 0.0, 0.0, 1.0]] * 2, dtype=torch.float64
    )

    def write(*, root_pose, env_ids):
        mat_poses[env_ids] = root_pose.to(dtype=mat_poses.dtype)

    mat_asset = NS(
        cfg=NS(init_state=NS(pos=mat_center)),
        data=NS(root_pose_w=NS(torch=mat_poses)),
        write_root_pose_to_sim_index=write,
    )

    class VecScene(dict):
        env_origins = torch.zeros(2, 3, dtype=torch.float64)

    poses = {"robot": robot_poses, "mat": mat_poses, "payload": payload_poses}
    env = NS(
        scene=VecScene(mat=mat_asset),
        arena_world=NS(get_pose_e=lambda name: poses[name]),
        step_dt=0.02,
        episode_length_buf=torch.tensor([10, 10], dtype=torch.long),
    )
    all_ids = torch.tensor([0, 1], dtype=torch.long)
    # Both envs lift and are within 1.8 m of mat -> both trigger at tick 10.
    metrics.move_prop(env, all_ids, "mat", 0.36, duration_s=1.0, spec=spec, trigger_mode="moving_target")
    assert env._g1_async_trigger_step.tolist() == [10, 10]

    # Env 0 resets to tick 1 with payload back on table; env 1 advances to tick 35 (0.5 s after trigger).
    payload_poses[0, 2] = spec.item("payload").center[2]
    env.episode_length_buf = torch.tensor([1, 35], dtype=torch.long)
    metrics.move_prop(env, all_ids, "mat", 0.36, duration_s=1.0, spec=spec, trigger_mode="moving_target")
    assert env._g1_async_trigger_step.tolist() == [-1, 10]
    assert mat_poses[0, 1].item() == pytest.approx(mat_center[1])
    assert mat_poses[1, 1].item() == pytest.approx(mat_center[1] + 0.18)


def test_galileo_no_touch_tilt_blocks_unearned_progress_and_touched_lift_succeeds():
    """Galileo no-touch +15 mm box tilt must yield 0.0 verified progress while logging native_progress=0.5."""
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena.tasks.predicates.object_settling import ObjectInitialRestPoseRecorder
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime

    prepare_standalone_runtime()
    from isaaclab_arena_environments.g1_benchmark.tasks import GalileoTask

    spec = TASKS[GALILEO]

    # Verify GalileoTask.get_scene_cfg() attaches galileo_robot_box_contact.
    dummy_box = NS(
        name="brown_box",
        object_type="rigid",
        get_contact_sensor_prim_path=lambda: "{ENV_REGEX_NS}/brown_box/Body",
        get_contact_sensor_cfg=lambda contact_against_object=None: NS(
            prim_path="{ENV_REGEX_NS}/brown_box/Body", filter_prim_paths_expr=["{ENV_REGEX_NS}/blue_sorting_bin"]
        ),
    )
    dummy_bin = NS(name="blue_sorting_bin", object_type="rigid")
    dummy_bg = NS(name="galileo_locomanip", object_min_z=-1.0)
    task = GalileoTask(dummy_box, dummy_bin, dummy_bg, episode_length_s=30.0)
    scene_cfg = task.get_scene_cfg()
    assert hasattr(scene_cfg, "galileo_robot_box_contact")
    assert scene_cfg.galileo_robot_box_contact.prim_path == "{ENV_REGEX_NS}/brown_box/Body"
    assert scene_cfg.galileo_robot_box_contact.filter_prim_paths_expr == ["{ENV_REGEX_NS}/Robot/.*"]

    term_cfg = task.get_termination_cfg()
    tracker = ProgressTracker(term_cfg.success, 1, "cpu")

    box_pos = torch.tensor([[0.5785, 0.18, 0.0707]], dtype=torch.float32)
    box_vel = torch.zeros((1, 3), dtype=torch.float32)
    box_ang_vel = torch.zeros((1, 3), dtype=torch.float32)
    bin_pos = torch.tensor([[-0.245, -1.6272, -0.2641]], dtype=torch.float32)
    robot_pose = torch.tensor([[0.0, 0.18, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)

    contact_sensor = Contact()

    class GalileoScene(dict):
        deformable_objects = {}
        num_envs = 1
        device = "cpu"

    env = NS(
        device="cpu",
        num_envs=1,
        episode_length_buf=torch.zeros(1, dtype=torch.long),
        common_step_counter=0,
        object_initial_rest_pose_recorder=ObjectInitialRestPoseRecorder(1, "cpu"),
        progress_tracker=tracker,
        scene=GalileoScene(
            robot=NS(data=NS(projected_gravity_b=NS(torch=tensor([0.0, 0.0, -1.0])))),
            galileo_robot_box_contact=contact_sensor,
        ),
        arena_world=NS(
            get_pose_e=lambda name: {
                "robot": robot_pose,
                "brown_box": torch.cat([box_pos, torch.tensor([[0.0, 0.0, 0.0, 1.0]])], dim=1),
                "blue_sorting_bin": torch.cat([bin_pos, torch.tensor([[0.0, 0.0, 0.0, 1.0]])], dim=1),
            }[name],
            get_position_w=lambda name: box_pos if name == "brown_box" else bin_pos,
            get_root_linear_velocity_w=lambda name: box_vel,
            get_root_angular_velocity_w=lambda name: box_ang_vel,
        ),
    )

    def step():
        env.episode_length_buf += 1
        env.common_step_counter += 1
        tracker.step(env, env.episode_length_buf)
        return metrics.update(env, spec)

    # Tick 1: box settles at rest (0.0707 m), 0 N contact.
    m = step()
    assert tracker.get_state()[0].overall_score == pytest.approx(0.0)
    assert bool(m["ever_box_touched"]) is False
    assert bool(m["verified_lift"]) is False

    # Tick 2: box tilts upward by +15 mm with 0 N robot-box contact -> NO unearned +0.5 progress!
    box_pos[0, 2] = 0.0707 + 0.015
    contact_sensor.force = 0.0
    m = step()
    assert bool(m["native_lifted"]) is True
    assert m["native_progress"].item() == pytest.approx(0.5)
    assert bool(m["ever_box_touched"]) is False
    assert bool(m["verified_lift"]) is False
    assert tracker.get_state()[0].overall_score == pytest.approx(0.0)

    # Tick 3: box settles back down and robot merely touches it (5 N) without lifting -> still 0.0!
    box_pos[0, 2] = 0.0707
    contact_sensor.force = 5.0
    m = step()
    assert bool(m["ever_box_touched"]) is True
    assert bool(m["verified_lift"]) is False
    assert tracker.get_state()[0].overall_score == pytest.approx(0.0)

    # Tick 4: robot lifts box by +15 mm after touching -> verified_lift True and progress reaches 0.5!
    box_pos[0, 2] = 0.0707 + 0.015
    contact_sensor.force = 5.0
    m = step()
    assert bool(m["verified_lift"]) is True
    assert tracker.get_state()[0].overall_score == pytest.approx(0.5)
    assert m["native_progress"].item() == pytest.approx(0.5)


def test_cart_physics_min_combine_mode_handle_and_sustained_push(tmp_path):
    """Verify cart caster frictionCombineMode='min', push_handle bar, and sustained push into goal."""
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime

    prepare_standalone_runtime()

    cfg = cart_physics.caster_material_cfg()
    assert cfg.static_friction == pytest.approx(0.04)
    assert cfg.dynamic_friction == pytest.approx(0.025)
    assert cfg.restitution == pytest.approx(0.0)
    assert cfg.friction_combine_mode == "min"
    assert cfg.restitution_combine_mode == "min"

    usd_path = tmp_path / "pushable_cart.usda"
    cart_physics.build_pushable_cart_usd(usd_path)
    audit = cart_physics.inspect_cart_physics_usd(usd_path)
    assert audit["mass_kg"] == pytest.approx(8.5)
    assert audit["static_friction"] == pytest.approx(0.04)
    assert audit["dynamic_friction"] == pytest.approx(0.025)
    assert audit["restitution"] == pytest.approx(0.0)
    assert audit["friction_combine_mode"] == "min"
    assert audit["restitution_combine_mode"] == "min"
    assert audit["has_physx_material_api"] is True
    assert audit["bound_casters"] == list(cart_physics.CASTER_NAMES)
    assert audit["has_push_handle"] is True
    assert audit["push_handle_world_z_m"] == pytest.approx(0.88)
    # 8.5 kg cart rolling resistance (~2.08–3.34 N) vs ~35 N if average combine mode on 0.8 concrete.
    assert 2.0 <= audit["rolling_dynamic_force_n"] <= 3.5
    assert 3.0 <= audit["rolling_static_force_n"] <= 3.5
    assert audit["static_force_if_average_n"] > 34.0

    # Diagnose both failure modes (average combine mode & 1-substep instantaneous pulse).
    avg_diag = cart_physics.diagnose_cart_push_dynamics(
        static_friction=0.045, dynamic_friction=0.035, combine_mode="average"
    )
    assert avg_diag.static_breakaway_n == pytest.approx(8.5 * 9.81 * 0.4225)
    assert avg_diag.single_substep_pulse_displacement_m == pytest.approx(0.0)

    old_pulse_diag = cart_physics.diagnose_cart_push_dynamics(
        static_friction=0.045, dynamic_friction=0.035, combine_mode="min"
    )
    assert old_pulse_diag.single_substep_pulse_displacement_m < 0.003

    tuned_diag = cart_physics.diagnose_cart_push_dynamics()
    assert tuned_diag.sustained_push_displacement_m > 0.9
    assert tuned_diag.sustained_push_goal_error_m < 0.15

    # Verify verify_cart_push() end-to-end with a 1D Coulomb-friction rigid-body mock environment.
    state = {"x": cart_physics.CART_START_X_M, "v": 0.0, "fx": 0.0, "set_calls": 0, "reset_calls": 0}
    pose_buf = torch.tensor([[state["x"], 0.0, 0.454, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    vel_buf = torch.zeros((1, 3), dtype=torch.float32)

    class MockPermanentWrench:
        def set_forces_and_torques_index(self, *, forces, is_global=False):
            assert is_global is True
            state["fx"] = float(forces[0, 0, 0].item())
            state["set_calls"] += 1

        def reset(self):
            state["fx"] = 0.0
            state["reset_calls"] += 1

    mock_cart = NS(
        permanent_wrench_composer=MockPermanentWrench(),
        data=NS(root_link_lin_vel_w=NS(torch=vel_buf)),
    )
    mock_env = NS(
        device="cpu",
        step_dt=0.02,
        g1_benchmark=TASKS["g1_push_cart_forward"],
        scene={"cart": mock_cart},
        arena_world=NS(get_pose_e=lambda name: pose_buf),
    )

    f_static = cart_physics.CART_MASS_KG * cart_physics.GRAVITY_M_S2 * cart_physics.CASTER_STATIC_FRICTION
    f_dynamic = cart_physics.CART_MASS_KG * cart_physics.GRAVITY_M_S2 * cart_physics.CASTER_DYNAMIC_FRICTION

    def step_1d(_env):
        sub_dt = 0.005
        for _ in range(4):
            f_ext = state["fx"]
            v = state["v"]
            if abs(v) < 1e-9:
                a = 0.0 if abs(f_ext) <= f_static else (f_ext - math.copysign(f_dynamic, f_ext)) / cart_physics.CART_MASS_KG
            else:
                a = (f_ext - math.copysign(f_dynamic, v)) / cart_physics.CART_MASS_KG
            v_next = v + a * sub_dt
            if v != 0.0 and v * v_next < 0.0 and abs(f_ext) <= f_static:
                t_stop = abs(v / a)
                state["x"] += 0.5 * v * t_stop
                state["v"] = 0.0
            else:
                state["x"] += 0.5 * (v + v_next) * sub_dt
                state["v"] = v_next
        pose_buf[0, 0] = state["x"]
        vel_buf[0, 0] = state["v"]

    report = cart_physics.verify_cart_push(mock_env, push_force_n=16.5, push_duration_s=0.40, step_fn=step_1d)
    assert state["set_calls"] == 1
    assert state["reset_calls"] == 1
    assert report["passed"] is True
    assert report["displacement_m"] > 0.9
    assert report["goal_distance_m"] < 0.15
    assert report["final_speed_m_s"] < 0.1
    assert report["parked_ticks"] >= 20

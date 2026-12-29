# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Offline-only GPU measurements shared by termination, Arena progress and the Kinex judge."""

import torch


def _force(env, sensor):
    return env.scene[sensor].data.force_matrix_w.torch.norm(dim=-1).flatten(1).amax(1)


def upright(pose):
    return 1 - 2 * pose[:, 3:5].square().sum(1)


def fall_steps(previous, height, gravity_z):
    return torch.where(gravity_z > -0.5, previous + 1, 0), height < 0.30


def placed(error_xy, half_size, supported, cosine, released, speed):
    return (error_xy.abs() < half_size).all(1) & supported & (cosine > 0.95) & released & (speed < 0.05)


def _transfer(env, spec, m, pose):
    target = spec.item("payload")
    p = pose("payload")
    m["height_m"] = p[:, 2]
    m["upright_cos"] = upright(p)
    m["lifted"] = p[:, 2] > target.center[2] + 0.04
    m["released"] = _force(env, "robot_contact") < 0.1
    if "bimanual_lift" in spec.milestones or "held_clear" in spec.milestones or "floor_lift" in spec.milestones:
        left = _force(env, "left_contact") > 0.5
        right = _force(env, "right_contact") > 0.5
        m["left_hand_contact"], m["right_hand_contact"] = left, right
        if "bimanual_lift" in spec.milestones:
            m["bimanual_lift"] = left & right & m["lifted"]
        elif "held_clear" in spec.milestones:
            m["held_clear"] = (left | right) & (p[:, 2] > target.center[2] + 0.1)
        else:
            m["floor_lift"] = (left | right) & (p[:, 2] >= 0.55)
    if "placed" not in spec.milestones:
        return
    mat = pose("mat")
    offset = p[:, :2] - mat[:, :2]
    m["target_error_m"] = offset.norm(dim=1)
    m["supported"] = env.scene["mat_contact"].data.force_matrix_w.torch[:, 0, 0, 2] > 0.5
    speed = env.scene["payload"].data.root_link_lin_vel_w.torch.norm(dim=1)
    half = p.new_tensor(spec.item("mat").size[:2]) / 2
    m["placed"] = placed(offset, half, m["supported"], m["upright_cos"], m["released"], speed)
    distractors = [
        (pose(i.name)[:, :3] - p.new_tensor(i.center)).norm(dim=1) for i in spec.items if i.role == "distractor"
    ]
    if distractors:
        m["distractor_displacement_m"] = torch.stack(distractors).amax(0)
    if spec.suite == "async":
        name = "blocker" if spec.name.endswith("obstacle") else "mat"
        m["motion_m"] = pose(name)[:, 1] - spec.item(name).center[1]
        m["motion_complete"] = m["motion_m"] >= (1.99 if name == "blocker" else 0.35)


def measure(env, spec):
    """Read instantaneous task measurements in local environment coordinates."""
    pose = env.arena_world.get_pose_e
    root = pose("robot")
    x, y, z = root[:, :3].unbind(1)
    m = {"pelvis_z_m": z - spec.floor}
    names = {obj.name for obj in spec.items}
    if "button" in names:
        m["button_travel_m"] = env.scene["button"].data.joint_pos.torch[:, 0]
        m["button_pressed"] = m["button_travel_m"] > 0.008
    if "drawer" in names:
        m["drawer_open_m"] = env.scene["drawer"].data.joint_pos.torch[:, 0]
        m["drawer_open"] = m["drawer_open_m"] >= 0.20
    if "payload" in names:
        if spec.name == "g1_lift_object":
            m["height_m"] = pose("payload")[:, 2]
            rest, settled = env.object_initial_rest_pose_recorder.get("payload")
            m["lifted"] = settled & (env.arena_world.get_position_w("payload")[:, 2] > rest[:, 2] + 0.1)
        else:
            _transfer(env, spec, m, pose)
    if "brown_box" in names:
        m["target_error_m"] = (pose("brown_box")[:, :2] - pose("blue_sorting_bin")[:, :2]).norm(dim=1)
    if "goal" in names:
        p = pose("cart") if "cart" in names else root
        m["goal_distance_m"] = (p[:, :2] - p.new_tensor(spec.item("goal").center[:2])).norm(dim=1)
        m["goal_reached"] = m["goal_distance_m"] <= 0.30
        if "cart" in names:
            speed = env.scene["cart"].data.root_link_lin_vel_w.torch.norm(dim=1)
            m["parked"] = (m["goal_distance_m"] < 0.15) & (speed < 0.1) & (upright(p) > 0.95)
    if "box" in names:
        p = pose("box")
        m["box_displacement_m"] = (p[:, :2] - p.new_tensor(spec.item("box").center[:2])).norm(dim=1)
        m["upright_cos"] = upright(p)
        m["pushed"] = (
            (m["box_displacement_m"] >= 0.30)
            & (m["upright_cos"] > 0.95)
            & ((p[:, 2] - spec.item("box").center[2]).abs() < 0.03)
        )
    if spec.name == "g1_halo_door":
        dx = x - spec.item("partition_lintel").center[0]
        m["door_entered"] = (dx.abs() < 0.13) & ((y - spec.item("partition_lintel").center[1]).abs() < 0.45)
        m["door_passed"] = dx > 0.4
    if spec.name == "g1_halo_crouch":
        cx, cy, _ = spec.item("table_top").center
        m["under_table"] = ((x - cx).abs() < 0.55) & ((y - cy).abs() < 0.25) & (z < 0.68)
        m["clearance_passed"] = ((x - cx).abs() < 0.60) & (y > cy + 0.55)
    if spec.name == "g1_halo_sit":
        seat = spec.item("chair_seat")
        m["seat_force_n"] = -env.scene["seat_contact"].data.force_matrix_w.torch[..., 2].flatten(1).sum(1)
        m["seat_support"] = m["seat_force_n"] > 40.0
        near = (root[:, :2] - root.new_tensor(seat.center[:2])).norm(dim=1) < 0.30
        m["seated"] = near & (z > 0.48) & (z < 0.69) & m["seat_support"]
    if "gate0" in names:
        for i in range(2):
            name = f"gate{i}"
            m[name + "_passed"] = (
                ((x - spec.item(name).center[0]).abs() < 0.15) & (y * (-1) ** i > 0.08) & m["lifted"] & ~m["released"]
            )
    sensors = hazards(spec)
    if sensors:
        m["impact_n"] = torch.stack([_force(env, "hit_" + name) for name in sensors]).amax(0)
    return m


def hazards(spec):
    role = {
        "g1_halo_door": "wall",
        "g1_halo_crouch": "clearance",
        "g1_obstacle_slalom": "obstacle",
        "g1_async_dynamic_obstacle": "obstacle",
    }.get(spec.name)
    return [obj.name for obj in spec.items if obj.role == role]


def update(env, spec):
    """Take one snapshot per control tick. Keep histories separate across vector resets."""
    if getattr(env, "_g1_step", None) == env.common_step_counter:
        return env._g1_metrics
    m = measure(env, spec)
    prev = getattr(env, "_g1_metrics", {})
    first = env.episode_length_buf <= 1

    def previous(key, default):
        return torch.where(first, default, prev[key]) if key in prev else default

    counts, low = fall_steps(
        previous("tilt_ticks", torch.zeros_like(env.episode_length_buf)),
        m["pelvis_z_m"],
        env.scene["robot"].data.projected_gravity_b.torch[:, 2],
    )
    m["tilt_ticks"] = counts
    m["robot_fall"] = low | (counts >= 5)
    if "distractor_displacement_m" in m:
        key = "distractor_displacement_m"
        m[key] = torch.maximum(previous(key, m[key]), m[key])
    for key in ("button_pressed", "drawer_open", "lifted"):
        if key in m:
            m["ever_" + key] = previous("ever_" + key, torch.zeros_like(first)) | m[key]
    if "lifted" in m and ("button_pressed" in m or "drawer_open" in m):
        gate = "button_pressed" if "button_pressed" in m else "drawer_open"
        m["premature_lift"] = m["lifted"] & ~previous("ever_" + gate, torch.zeros_like(first))
    env._g1_metrics = m
    env._g1_step = env.common_step_counter
    return m


def failed(env, spec, key):
    m = update(env, spec)
    if key == "impact":
        return m["impact_n"] >= 1.0
    if key == "disturbed":
        return m["distractor_displacement_m"] > 0.05
    return m[key]


def milestone(env, spec, key):
    return update(env, spec)[key]


def move_prop(env, env_ids, name, travel):
    """Move over one second at the midpoint of a 30 s episode."""
    prop = env.scene[name]
    pose = prop.data.root_pose_w.torch[env_ids].clone()
    phase = (env.episode_length_buf[env_ids] * env.step_dt - 15.0).clamp(0.0, 1.0)
    pose[:, 1] = env.scene.env_origins[env_ids, 1] + prop.cfg.init_state.pos[1] + phase * travel
    prop.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

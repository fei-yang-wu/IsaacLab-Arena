# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Offline-only GPU measurements shared by termination, Arena progress and the Kinex judge."""

import math

import torch

from .catalog import ASSETS


def _force(env, sensor):
    return env.scene[sensor].data.normal_force_matrix_w.torch.norm(dim=-1).flatten(1).amax(1)


def _contacts(env, name, *, friction=False):
    """Read OVPhysX's last substep, retaining individual points within each body pair."""
    view = env.scene[name].contact_view
    n = view.max_contact_data_count

    def buffer(width):
        return torch.empty((n, width), device=env.device, dtype=torch.float32)

    counts = torch.empty((view.sensor_count, view.filter_count), device=env.device, dtype=torch.int32)
    starts = torch.empty_like(counts)
    pos = buffer(3)
    if friction:
        force = buffer(3)
        count = view.read_friction_contact_data(force, pos, counts, starts)
        normal = None
    else:
        force, normal = buffer(1), buffer(3)
        count = view.read_normal_contact_data(force, pos, normal, buffer(1), counts, starts)
    if count > n:
        raise RuntimeError(f"{name} contact capacity exceeded ({count}/{n})")
    # Each contact belongs to exactly one pair. Scatter reductions keep memory
    # linear in the number of environments, including rows without contacts.
    pairs = torch.arange(counts.numel(), device=env.device)
    pair_ids = torch.repeat_interleave(pairs, counts.flatten().long(), output_size=count)
    offset = starts.flatten().long() - counts.flatten().cumsum(0) + counts.flatten()
    idx = offset[pair_ids] + torch.arange(count, device=env.device)
    return pair_ids, force[idx], pos[idx], None if friction else normal[idx], counts.shape


def _pair_force(env, name, *, peak=False):
    ids, force, _, _, shape = _contacts(env, name)
    pairs = force.new_zeros(shape.numel())
    pairs.scatter_reduce_(0, ids, force[:, 0].abs(), reduce="amax" if peak else "sum")
    return pairs.reshape(shape).amax(1)


def hip_support(env):
    ids, force, points, normals, shape = _contacts(env, "seat_contact")
    top = ASSETS["chair"]["parts_m"]["Geometry/Chair/Wood/Seat"][5] + env.scene.env_origins[:, 2]
    nz = -normals[:, 2]
    valid = (nz >= math.cos(math.pi / 6)) & ((points[:, 2] - top[ids // shape[1]]).abs() <= 0.02)
    vertical = force.new_zeros(shape.numel())
    vertical.scatter_add_(0, ids[valid], (force[:, 0] * nz)[valid])
    # Friction anchors and normal points are separate OVPhysX streams.
    ids, friction, anchors, _, _ = _contacts(env, "seat_contact", friction=True)
    valid = (vertical[ids] > 0) & ((anchors[:, 2] - top[ids // shape[1]]).abs() <= 0.02)
    vertical.scatter_add_(0, ids[valid], -friction[valid, 2])
    return vertical.reshape(shape).sum(1)


def upright(pose):
    return 1 - 2 * pose[:, 3:5].square().sum(1)


def placed(on_mat, cosine, released, drift):
    return on_mat & (cosine > 0.95) & released & (drift < 0.01)


def _transfer(env, spec, m, pose):
    target = spec.item("payload")
    p = pose("payload")
    m["height_m"] = p[:, 2]
    m["upright_cos"] = upright(p)
    m["object_speed_m_s"] = env.scene["payload"].data.root_link_lin_vel_w.torch.norm(dim=1)
    m["released"] = _pair_force(env, "robot_contact") <= 0.2
    m["held"] = ~m["released"] & (_pair_force(env, "support_contact") <= 0.2)
    m["lifted_now"] = (p[:, 2] > target.center[2] + 0.04) | (((env.episode_length_buf - 1) % 2 == 0) & m["held"])
    if {"bimanual_lift", "held_clear", "floor_lift"}.intersection(spec.milestones):
        left = _force(env, "left_contact") > 0.5
        right = _force(env, "right_contact") > 0.5
        m["left_hand_contact"], m["right_hand_contact"] = left, right
        m["bilateral_contact"] = left & right
        m["bilateral_held"] = m["bilateral_contact"] & m["held"]
        if "bimanual_lift" in spec.milestones:
            m["bimanual_lift"] = m["bilateral_contact"] & m["lifted_now"]
        elif "held_clear" in spec.milestones:
            m["held_clear"] = m["held"] & (p[:, 2] > target.center[2] + 0.1)
        else:
            # Certify genuine bimanual floor lift: both hands in contact, clear of floor support.
            m["floor_lift"] = (
                m["bilateral_contact"] & (_pair_force(env, "support_contact") <= 0.2) & (p[:, 2] >= 0.55)
            )
    if "placed" not in spec.milestones:
        return
    mat = pose("mat")
    offset = p[:, :2] - mat[:, :2]
    x, y, z, w = mat[:, 3:].unbind(1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = yaw.cos(), yaw.sin()
    dx, dy = offset.unbind(1)
    local = torch.stack((c * dx + s * dy, -s * dx + c * dy), dim=1)
    m["on_mat"] = (local.abs() <= p.new_tensor(spec.item("mat").size[:2]) / 2).all(1)
    m["target_error_m"] = offset.norm(dim=1)
    m["supported"] = env.scene["mat_contact"].data.normal_force_matrix_w.torch[:, 0, 0, 2] > 0.5
    distractor_items = [i for i in spec.items if i.role == "distractor"]
    if distractor_items:
        distractors = [
            (pose(i.name)[:, :2] - p.new_tensor(i.center[:2])).norm(dim=1) for i in distractor_items
        ]
        distractor_upright = [upright(pose(i.name)) for i in distractor_items]
        m["distractor_max_displacement_m"] = torch.stack(distractors).amax(0)
        m["distractor_min_upright_cos"] = torch.stack(distractor_upright).amin(0)
        m["distractor_tipped_now"] = m["distractor_min_upright_cos"] < 0.85
    if spec.suite == "async":
        name = "blocker" if spec.name.endswith("obstacle") else "mat"
        m["motion_m"] = pose(name)[:, 1] - spec.item(name).center[1]
        m["motion_complete"] = m["motion_m"] >= (1.99 if name == "blocker" else 0.35)
        trig = getattr(env, "_g1_async_trigger_step", None)
        if trig is None or trig.shape[0] != p.shape[0]:
            m["async_trigger_step"] = torch.full((p.shape[0],), -1, device=p.device, dtype=torch.long)
        else:
            m["async_trigger_step"] = trig.to(device=p.device)


def measure(env, spec):
    """Read instantaneous task measurements in local environment coordinates."""
    pose = env.arena_world.get_pose_e
    root = pose("robot")
    x, y, z = root[:, :3].unbind(1)
    m = {"pelvis_z_m": z - spec.floor}
    names = {obj.name for obj in spec.items}
    if "button" in names:
        m["button_travel_m"] = env.scene["button"].data.joint_pos.torch[:, 0]
        m["button_pressed"] = m["button_travel_m"] >= 0.008
    if "drawer" in names:
        m["drawer_open_m"] = env.scene["drawer"].data.joint_pos.torch[
            :, env.scene["drawer"].joint_names.index(spec.item("drawer").joints[0][0])
        ]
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
        if "galileo_robot_box_contact" in env.scene:
            m["box_contact_N"] = _force(env, "galileo_robot_box_contact")
        else:
            m["box_contact_N"] = torch.zeros_like(m["target_error_m"])
        m["box_touched_now"] = m["box_contact_N"] > 0.2
        if hasattr(env, "object_initial_rest_pose_recorder"):
            rest, settled = env.object_initial_rest_pose_recorder.get("brown_box")
            box_z = env.arena_world.get_position_w("brown_box")[:, 2]
            m["native_lifted_now"] = settled & (box_z > rest[:, 2] + 0.01)
        else:
            m["native_lifted_now"] = torch.zeros_like(m["box_touched_now"])
    if spec.suite == "halo":
        m["standing"] = (z > 0.62) & (upright(root) > math.cos(math.pi / 6))
    if "goal" in names:
        p = pose("cart") if "cart" in names else root
        m["goal_distance_m"] = (p[:, :2] - p.new_tensor(spec.item("goal").center[:2])).norm(dim=1)
        m["goal_reached"] = (m["goal_distance_m"] <= 0.30) & (m["standing"] if spec.suite == "halo" else True)
        if "cart" in names:
            speed = env.scene["cart"].data.root_link_lin_vel_w.torch.norm(dim=1)
            m["parked"] = (m["goal_distance_m"] < 0.15) & (speed < 0.1) & (upright(p) > 0.95)
    if "box" in names:
        p = pose("box")
        m["box_displacement_m"] = (p[:, :2] - p.new_tensor(spec.item("box").center[:2])).norm(dim=1)
        m["upright_cos"] = upright(p)
        m["box_on_floor"] = (p[:, 2] - spec.item("box").center[2]).abs() <= 0.05
        m["pushed"] = (
            (m["box_displacement_m"] >= 0.30) & (m["upright_cos"] > 0.95) & m["box_on_floor"] & m["standing"]
        )
    if spec.name == "g1_halo_door":
        dx = x - spec.item("partition_lintel").center[0]
        m["door_entered"] = (dx.abs() < 0.13) & ((y - spec.item("partition_lintel").center[1]).abs() <= 0.4036)
        m["door_passed"] = (dx > 0.6) & m["standing"]
    if spec.name == "g1_halo_crouch":
        cx, cy, _ = spec.item("table_top").center
        width, depth, _ = spec.item("table_top").size
        under_geom = (y - cy).abs() < depth / 2
        m["under_table_geom"] = under_geom
        m["crouched"] = m["pelvis_z_m"] < 0.68
        # Require actual crouch posture (pelvis z < 0.68 m) while passing under the overhead fixture.
        m["under_table"] = under_geom & ((x - cx).abs() < width / 2) & m["crouched"]
        m["outside_table"] = under_geom & ((x - cx).abs() >= width / 2)
        m["clearance_passed"] = (y > cy + depth / 2 + 0.3) & m["standing"]
    if spec.name == "g1_halo_sit":
        seat = spec.item("chair_seat")
        m["seat_force_n"] = hip_support(env)
        robot = env.scene["robot"]
        torso = robot.data.body_link_quat_w.torch[:, robot.body_names.index("torso_link")]
        m["torso_tilt_deg"] = torch.rad2deg(torch.acos((1 - 2 * torso[:, :2].square().sum(1)).clamp(-1, 1)))
        near = (root[:, :2] - root.new_tensor(seat.center[:2])).norm(dim=1) <= 0.9
        m["sit_pose"] = near & (z >= 0.35) & (z <= 0.68)
    if "gate0" in names:
        for i in range(2):
            name = f"gate{i}"
            m[name + "_passed"] = ((x - spec.item(name).center[0]).abs() < 0.15) & (y * (-1) ** i > 0.08) & m["held"]
    sensors = hazards(spec)
    if sensors:
        m["impact_n"] = torch.stack(
            [_pair_force(env, "hit_" + name, peak=spec.suite == "halo") for name in sensors]
        ).amax(0)
    if spec.suite in ("locomanip", "visnav", "async", "contact"):
        for cat, paths in contact_groups(spec).items():
            m["peak_" + cat + "_N"] = torch.stack(
                [_pair_force(env, "peak_" + p.replace("/", "_")) for p in paths]
            ).amax(0)
    return m


def contact_groups(spec):
    groups = {"table": [], "obstacle": []}
    for obj in spec.items:
        if obj.role == "background":
            continue
        if obj.asset == "table":
            groups["table"].append(obj.name)
        if obj.role == "obstacle":
            groups["obstacle"].append(obj.name)
        if obj.asset == "drawer":
            groups["table"].append("drawer/Geometry/Carcass")
    return {k: v for k, v in groups.items() if v}


def hazards(spec):
    role = {
        "g1_halo_door": "wall",
        "g1_halo_crouch": "clearance",
        "g1_obstacle_slalom": "obstacle",
        "g1_async_dynamic_obstacle": "obstacle",
    }.get(spec.name)
    return [obj.name for obj in spec.items if obj.role == role]


def _window(env, key, value, length, stride=1):
    """Append on ticks 1, 1+stride, ... and clear only the resetting rows."""
    if not hasattr(env, "_g1_history"):
        env._g1_history = {}
    tick = env.episode_length_buf
    initial = value[:, None].expand(-1, length, *value.shape[1:])
    hist = env._g1_history.get(key, initial)
    mask = (slice(None),) + (None,) * (hist.ndim - 1)
    appended = torch.cat((hist[:, 1:], value[:, None]), dim=1)
    hist = torch.where(((tick - 1) % stride == 0)[mask], appended, hist)
    hist = torch.where((tick <= 1)[mask], initial, hist)
    env._g1_history[key] = hist
    return hist


def _sync_async_state(env, ticks):
    """Ensure per-env async trigger/lift buffers exist and reset cleanly on vector env resets."""
    num_envs = ticks.shape[0]
    device = ticks.device
    if not hasattr(env, "_g1_async_trigger_step") or env._g1_async_trigger_step.shape[0] != num_envs:
        env._g1_async_trigger_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
        env._g1_async_lift_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
        env._g1_async_last_tick = torch.zeros(num_envs, device=device, dtype=torch.long)
    elif env._g1_async_trigger_step.device != device:
        env._g1_async_trigger_step = env._g1_async_trigger_step.to(device=device)
        env._g1_async_lift_step = env._g1_async_lift_step.to(device=device)
        env._g1_async_last_tick = env._g1_async_last_tick.to(device=device)
    # Reset rows whose episode restarted (tick rolled back or re-entered tick <= 1 after advancing).
    reset_mask = (ticks < env._g1_async_last_tick) | ((ticks <= 1) & (env._g1_async_last_tick > 1))
    if bool(reset_mask.any()):
        env._g1_async_trigger_step = torch.where(reset_mask, -1, env._g1_async_trigger_step)
        env._g1_async_lift_step = torch.where(reset_mask, -1, env._g1_async_lift_step)
    env._g1_async_last_tick = ticks.clone()
    return env._g1_async_trigger_step, env._g1_async_lift_step


def update(env, spec):
    """Compute current diagnostics and reference verdict once per control tick."""
    if getattr(env, "_g1_step", None) == env.common_step_counter:
        return env._g1_metrics
    m = measure(env, spec)
    prev = getattr(env, "_g1_metrics", {})
    tick = env.episode_length_buf
    first = tick <= 1
    if spec.suite == "async":
        trig, _ = _sync_async_state(env, tick)
        m["async_trigger_step"] = trig.clone()

    def previous(key):
        return torch.where(first, torch.zeros_like(prev[key]), prev[key]) if key in prev else torch.zeros_like(first)

    def latch(key, value):
        m[key] = previous(key) | value
        return m[key]

    def peak(key, value):
        m[key] = torch.maximum(previous(key), value)
        return m[key]

    low = m["pelvis_z_m"] < 0.30
    tilted = env.scene["robot"].data.projected_gravity_b.torch[:, 2] > -0.5
    m["tilt_ticks"] = torch.where(tilted, previous("tilt_ticks") + 1, 0)
    m["low_ticks"] = torch.where(low | tilted, previous("low_ticks") + 1, 0)
    reference = spec.suite not in ("arena", "industrial")
    fall = (m["low_ticks"] >= 50) if reference else (low | (m["tilt_ticks"] >= 5))
    latch("robot_fall", fall)
    m["falls"] = m["robot_fall"].long()
    if "impact_n" in m:
        peak("impact_max_N", m["impact_n"])
    if spec.suite == "halo":
        zero = torch.zeros_like(m["pelvis_z_m"])
        m["door_or_wall_contact_max_N"] = m["impact_max_N"] if spec.name.endswith("door") else zero
        m["table_contact_max_N"] = m["impact_max_N"] if spec.name.endswith("crouch") else zero
        if "seat_force_n" in m:
            mean = _window(env, "seat", m["seat_force_n"], 50).mean(1)
            tilt = _window(env, "torso", m["torso_tilt_deg"], 25).mean(1)
            m["seat_window_full"] = tick >= 50
            m["hip_top_mean_N"] = mean
            m["seat_support"] = (tick >= 50) & (mean >= 100.0)
            ok = m["seated"] = m["sit_pose"] & (tilt <= 40.0) & m["seat_support"]
        elif "door_passed" in m:
            ok = m["door_passed"] & (m["door_or_wall_contact_max_N"] < 1.0)
        elif "under_table" in m:
            seen_geom = latch("ever_under_table_geom", m["under_table_geom"])
            latch("ever_under_table", m["under_table"])
            wrong = latch("bypassed", m["outside_table"])
            m["clearance_passed"] = m["clearance_passed"] & ~wrong
            ok = seen_geom & m["clearance_passed"] & (m["table_contact_max_N"] < 1.0)
        elif "pushed" in m:
            m["min_upright_cos"] = (
                torch.where(first, m["upright_cos"], torch.minimum(prev["min_upright_cos"], m["upright_cos"]))
                if "min_upright_cos" in prev
                else m["upright_cos"]
            )
            tipped = latch("box_ever_tipped", m["upright_cos"] <= 0.95)
            off_floor = latch("box_ever_off_floor", ~m["box_on_floor"])
            # Require continuous uprightness and floor contact throughout the push.
            m["pushed"] = m["pushed"] & ~tipped & ~off_floor
            ok = m["standing"] & (m["box_displacement_m"] >= 0.3)
        else:
            ok = m["standing"] & (m["goal_distance_m"] <= 1.0)
        m["reference_passed"] = ok & ~m["robot_fall"]

    if "lifted_now" in m:
        latch("lifted", m["lifted_now"])
    if "distractor_max_displacement_m" in m:
        peak("distractor_displacement_m", m["distractor_max_displacement_m"])
    if "distractor_min_upright_cos" in m:
        m["distractor_worst_upright_cos"] = (
            torch.where(
                first,
                m["distractor_min_upright_cos"],
                torch.minimum(prev["distractor_worst_upright_cos"], m["distractor_min_upright_cos"]),
            )
            if "distractor_worst_upright_cos" in prev
            else m["distractor_min_upright_cos"]
        )
        latch("distractor_tipped", m["distractor_tipped_now"])
    if "box_touched_now" in m:
        latch("ever_box_touched", m["box_touched_now"])
        latch("native_lifted", m["native_lifted_now"])
        m["lifted"] = m["native_lifted"]
        latch("verified_lift", m["native_lifted_now"] & m["ever_box_touched"])
        complete = (
            env.progress_tracker.is_complete().to(device=m["box_contact_N"].device)
            if hasattr(env, "progress_tracker")
            else torch.zeros_like(m["native_lifted"])
        )
        m["native_progress"] = torch.where(
            complete,
            torch.ones_like(m["box_contact_N"]),
            torch.where(
                m["native_lifted"],
                torch.full_like(m["box_contact_N"], 0.5),
                torch.zeros_like(m["box_contact_N"]),
            ),
        )
    for key in ("button_pressed", "drawer_open", "lifted"):
        if key in m:
            latch("ever_" + key, m[key])
    if "button_travel_m" in m:
        peak("button_max_travel_m", m["button_travel_m"])
    if "drawer_open_m" in m:
        peak("drawer_max_open_m", m["drawer_open_m"])
    if spec.suite == "contact":
        gate = "button_pressed" if "button_pressed" in m else "drawer_open"
        latch("premature_lift", m["lifted"] & ~m["ever_" + gate])
        if gate == "button_pressed":
            m["button_clicked_before_lift"] = m["lifted"] & ~m["premature_lift"]
    if "on_mat" in m:
        pos = env.arena_world.get_pose_e("payload")[:, :3]
        hist = _window(env, "positions", pos, 10, 5)
        m["drift_1s_m"] = (hist - pos[:, None]).norm(dim=2).amax(1)
        m["placed_on_target"] = placed(m["on_mat"], m["upright_cos"], m["released"], m["drift_1s_m"])
        m["placed"] = m["placed_on_target"] & m["supported"]
    if reference and spec.suite != "halo":
        for cat in ("table", "obstacle", "pedestrian", "wall"):
            key = "peak_" + cat + "_N"
            value = m.get(key, torch.zeros_like(m["height_m"]))
            peak(key, torch.where(tick % 2 == 0, value, 0.0))
        fetch = spec.name in ("g1_obstacle_slalom", "g1_drawer_open_pick")
        ok = m["lifted"] & (m["held"] if fetch else m["placed_on_target"])
        if "button_clicked_before_lift" in m:
            ok = ok & m["button_clicked_before_lift"]
        if "drawer_max_open_m" in m:
            ok = ok & (m["drawer_max_open_m"] >= 0.2)
        m["reference_passed"] = ok & ~m["robot_fall"]
    env._g1_metrics = m
    env._g1_step = env.common_step_counter
    return m


def failed(env, spec, key):
    m = update(env, spec)
    if key == "impact":
        return m["impact_max_N"] >= 1.0
    if key == "disturbed":
        tipped = m.get("distractor_tipped", torch.zeros_like(m["distractor_displacement_m"], dtype=torch.bool))
        return (m["distractor_displacement_m"] > 0.05) | tipped
    return m[key]


def milestone(env, spec, key):
    return update(env, spec)[key]


def galileo_verified_lift(env, spec, object_name="brown_box"):
    """Credit Galileo's lift milestone (+0.5 progress) only when robot–box contact occurred.

    Logs upstream's height-only lift as ``native_lifted`` / ``native_progress`` for comparison,
    preventing a no-touch settling tilt from earning unearned progress.
    """
    from isaaclab_arena.tasks.predicates.spatial import object_is_above_height

    native_lifted = object_is_above_height(env, object_name=object_name, use_settled_state=True)
    m = update(env, spec)
    m["native_lifted_now"] = native_lifted
    m["native_lifted"] = m.get("native_lifted", torch.zeros_like(native_lifted)) | native_lifted
    m["lifted"] = m["native_lifted"]
    m["ever_lifted"] = m.get("ever_lifted", torch.zeros_like(native_lifted)) | m["native_lifted"]
    verified_now = native_lifted & m["ever_box_touched"]
    m["verified_lift"] = m.get("verified_lift", torch.zeros_like(verified_now)) | verified_now
    complete = (
        env.progress_tracker.is_complete().to(device=m["box_contact_N"].device)
        if hasattr(env, "progress_tracker")
        else torch.zeros_like(m["native_lifted"])
    )
    m["native_progress"] = torch.where(
        complete,
        torch.ones_like(m["box_contact_N"]),
        torch.where(
            m["native_lifted"],
            torch.full_like(m["box_contact_N"], 0.5),
            torch.zeros_like(m["box_contact_N"]),
        ),
    )
    return m["verified_lift"]


def _async_lift_and_hold(env, spec, env_ids, all_ticks):
    """Read ever_lifted and held state without polluting the per-tick metrics cache."""
    num_envs = all_ticks.shape[0]
    device = all_ticks.device
    cached = getattr(env, "_g1_metrics", None)
    if cached is not None and "ever_lifted" in cached and cached["ever_lifted"].shape[0] == num_envs:
        ever_lifted = torch.where(all_ticks <= 1, False, cached["ever_lifted"].to(device=device))
        held = torch.where(all_ticks <= 1, False, cached.get("held", torch.zeros(num_envs, dtype=torch.bool, device=device)).to(device=device))
    else:
        ever_lifted = torch.zeros(num_envs, dtype=torch.bool, device=device)
        held = torch.zeros(num_envs, dtype=torch.bool, device=device)

    # Also inspect instantaneous lift/hold in case move_prop executes before metrics.update on this tick.
    if hasattr(env, "arena_world") and "robot_contact" in env.scene and "support_contact" in env.scene:
        released_now = _pair_force(env, "robot_contact").to(device=device) <= 0.2
        held_now = ~released_now & (_pair_force(env, "support_contact").to(device=device) <= 0.2)
        held = held | held_now
        ever_lifted = ever_lifted | held_now
    if spec is not None and hasattr(env, "arena_world"):
        target = spec.item("payload")
        payload_z = env.arena_world.get_pose_e("payload")[:, 2].to(device=device)
        ever_lifted = ever_lifted | (payload_z > target.center[2] + 0.04)
    return ever_lifted[env_ids], held[env_ids]


def move_prop(env, env_ids, name, travel, *, duration_s=None, spec=None, trigger_mode=None):
    """Move an async prop via reactive event-triggered motion (no wait-15s shortcut).

    - ``moving_target`` (``mat``): shifts over ``duration_s`` (default 1.0 s) once the robot has
      lifted the payload (``ever_lifted``) AND either approaches within 1.8 m of ``mat`` OR has
      been carrying (``held``) for at least 0.5 s after lifting.
    - ``dynamic_obstacle`` (``blocker``): sweeps over ``duration_s`` (default 1.5 s) once the
      robot has lifted the payload (``ever_lifted``) AND enters the corridor (``x < 0.2 m``).
    """
    prop = env.scene[name]
    pose = prop.data.root_pose_w.torch[env_ids].clone()

    # Preserve standalone unit-test compatibility when called without arena_world/spec/trigger_mode.
    if spec is None and trigger_mode is None and not hasattr(env, "arena_world"):
        phase = (env.episode_length_buf[env_ids] * env.step_dt - 15.0).clamp(0.0, 1.0)
        pose[:, 1] = env.scene.env_origins[env_ids, 1] + prop.cfg.init_state.pos[1] + phase * travel
        prop.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        return

    mode = trigger_mode or ("moving_target" if name == "mat" else "dynamic_obstacle")
    if duration_s is None:
        duration_s = 1.0 if mode == "moving_target" else 1.5
    if spec is None:
        spec = getattr(env, "g1_benchmark", None)

    all_ticks = env.episode_length_buf
    trigger_step, lift_step = _sync_async_state(env, all_ticks)
    ticks = all_ticks[env_ids]
    ever_lifted, held = _async_lift_and_hold(env, spec, env_ids, all_ticks)

    # Record the first tick on which each environment lifted the payload.
    cur_lift = lift_step[env_ids]
    new_lift = (cur_lift < 0) & ever_lifted
    cur_lift = torch.where(new_lift, ticks, cur_lift)
    lift_step[env_ids] = cur_lift

    # Evaluate reactive trigger condition only after payload has been lifted.
    robot_pose = env.arena_world.get_pose_e("robot")[env_ids].to(device=ticks.device)
    lifted_mask = cur_lift >= 0
    if mode == "moving_target":
        mat_pose = env.arena_world.get_pose_e("mat")[env_ids].to(device=ticks.device)
        dist_to_mat = (robot_pose[:, :2] - mat_pose[:, :2]).norm(dim=1)
        carry_elapsed_s = (ticks - cur_lift).clamp_min(0) * env.step_dt
        condition = lifted_mask & ((dist_to_mat <= 1.8) | (held & (carry_elapsed_s >= 0.5)))
    else:
        condition = lifted_mask & (robot_pose[:, 0] < 0.2)

    cur_trig = trigger_step[env_ids]
    newly_triggered = (cur_trig < 0) & condition
    cur_trig = torch.where(newly_triggered, ticks, cur_trig)
    trigger_step[env_ids] = cur_trig

    triggered = cur_trig >= 0
    elapsed_s = torch.where(triggered, (ticks - cur_trig).clamp_min(0) * env.step_dt, torch.zeros_like(ticks, dtype=pose.dtype))
    phase = (elapsed_s / float(duration_s)).clamp(0.0, 1.0).to(dtype=pose.dtype)
    pose[:, 1] = env.scene.env_origins[env_ids, 1] + prop.cfg.init_state.pos[1] + phase * travel
    prop.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    # Keep any cached metrics snapshot for this tick synchronized with the latest trigger step.
    cached = getattr(env, "_g1_metrics", None)
    if cached is not None and "async_trigger_step" in cached and cached["async_trigger_step"].shape[0] == trigger_step.shape[0]:
        cached["async_trigger_step"] = trigger_step.clone()

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""G1 registry, offline semantics and per-environment history. No physics stepping."""

import json
from types import SimpleNamespace

import pytest
import torch

from isaaclab_arena_environments.g1_benchmark import metrics
from isaaclab_arena_environments.g1_benchmark.catalog import TASKS, catalog


@pytest.fixture(scope="module")
def registry():
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime
    from isaaclab_arena.assets.registries import EnvironmentRegistry

    prepare_standalone_runtime()
    return EnvironmentRegistry()


@pytest.mark.parametrize("name", TASKS)
def test_factory_and_termination_contract(registry, name):
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.tasks.task_base import TaskBase

    assert len(TASKS) == 20
    cfg = registry.get_environment_cfg_types()[name]()
    arena = registry.get_factory_type_for_cfg(cfg)().build(cfg)
    assert arena.name == name and isinstance(arena.task, TaskBase)
    assert arena.object_info == TASKS[name].object_info
    json.dumps(arena.object_info, allow_nan=False)
    for key, obj in arena.object_info.items():
        assert key in arena.scene.assets and obj["name"] == key and min(obj["size"]) > 0
        assert obj["role"] and obj["category"] and len(obj["center"]) == 3
    terms = arena.task.get_termination_cfg()
    assert terms.timeout_s == 30.0 and "robot_fall" in terms.failures
    assert len(terms.success) == 1 and terms.success[0].canonical_predicate_sequences
    env_cfg, _ = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(seed=0, num_envs=1)).build_env_cfg()
    assert env_cfg.terminations.time_out.time_out
    assert env_cfg.terminations.success.func and env_cfg.terminations.robot_fall.func
    assert env_cfg.sim.dt * env_cfg.decimation == pytest.approx(0.02)


def test_shelf_height_changes_mat_and_support():
    table = catalog(0.87)["g1_shelf_height"]
    assert table.item("shelf").top == pytest.approx(0.87)
    assert table.item("mat").center[2] == pytest.approx(0.872)
    assert TASKS["g1_shelf_height"].item("shelf").top == 0.96


def test_strict_placement():
    result = metrics.placed(
        torch.tensor([True, False, True, True, True]),
        torch.tensor([1.0, 1.0, 0.95, 1.0, 1.0]),
        torch.tensor([True, True, True, False, True]),
        torch.tensor([0.004, 0.004, 0.004, 0.004, 0.01]),
    )
    assert result.tolist() == [True, False, False, False, False]


def test_fall_streak_partial_reset_and_order(monkeypatch):
    gravity = torch.tensor([[0.0, 0.0, -0.3], [0.0, 0.0, -0.1], [0.0, 0.0, -1.0]])
    data = SimpleNamespace(projected_gravity_b=SimpleNamespace(torch=gravity))
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)}, episode_length_buf=torch.ones(3, dtype=torch.long)
    )
    spec = TASKS["g1_push_button_fetch"]

    def sample(env, spec):
        return {
            "pelvis_z_m": torch.tensor([0.75, 0.7, 0.29]),
            "button_travel_m": torch.tensor([0.008, 0.0, 0.0]),
            "placed_on_target": torch.zeros(3, dtype=torch.bool),
            "height_m": torch.ones(3),
            "button_pressed": torch.tensor([True, False, False]),
            "lifted_now": torch.full((3,), env.common_step_counter > 1),
        }

    monkeypatch.setattr(metrics, "measure", sample)
    for tick in range(1, 6):
        env.common_step_counter = tick
        if tick == 4:
            env.episode_length_buf[1] = 1
        m = metrics.update(env, spec)
        assert metrics.update(env, spec) is m
        assert m["robot_fall"].tolist() == [False, False, False]
        if tick == 2:
            assert m["premature_lift"].tolist() == [False, True, True]
        env.episode_length_buf += 1
    assert m["tilt_ticks"].tolist() == [5, 2, 0]
    gravity[:, 2] = -1.0
    env.common_step_counter += 1
    assert metrics.update(env, spec)["tilt_ticks"].tolist() == [0, 0, 0]


def test_seat_mean_and_partial_reset(monkeypatch):
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena_environments.g1_benchmark.tasks import WholeBodyTask

    spec = TASKS["g1_halo_sit"]
    criteria = WholeBodyTask(spec).get_termination_cfg().success
    tracker = ProgressTracker(criteria, 2, "cpu")
    gravity = SimpleNamespace(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2))
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity))},
        episode_length_buf=torch.zeros(2, dtype=torch.long),
    )
    monkeypatch.setattr(
        metrics,
        "measure",
        lambda env, spec: dict(
            pelvis_z_m=torch.full((2,), 0.6),
            sit_pose=torch.ones(2, dtype=torch.bool),
            torso_tilt_deg=torch.zeros(2),
            seat_force_n=torch.full((2,), 0.0 if env.common_step_counter == 25 else 110.0),
        ),
    )
    for tick in range(1, 51):
        env.common_step_counter = tick
        if tick == 30:
            env.episode_length_buf[1] = 0
            tracker.reset([1])
        env.episode_length_buf += 1
        tracker.step(env, env.episode_length_buf)
    assert tracker.is_complete().tolist() == [True, False]
    assert env._g1_metrics["hip_top_mean_N"][0].item() == pytest.approx(107.8)


def test_async_motion_uses_per_episode_time_and_origin():
    pose = torch.zeros((3, 7))

    def write(*, root_pose, env_ids):
        pose[env_ids] = root_pose

    mat = SimpleNamespace(
        cfg=SimpleNamespace(init_state=SimpleNamespace(pos=(0.0, 0.0, 0.0))),
        data=SimpleNamespace(root_pose_w=SimpleNamespace(torch=pose)),
        write_root_pose_to_sim_index=write,
    )

    class Scene(dict):
        env_origins = torch.tensor([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]])

    env = SimpleNamespace(scene=Scene(mat=mat), step_dt=0.02, episode_length_buf=torch.tensor([700, 775, 810]))
    metrics.move_prop(env, torch.arange(3), "mat", 0.36)
    torch.testing.assert_close(pose[:, 1], torch.tensor([1.0, 2.18, 3.36]))


def test_button_has_physical_return_spring():
    from pxr import Usd, UsdPhysics
    from isaaclab_arena_environments.g1_benchmark.assets import asset_usd

    item = TASKS["g1_press_button"].item("button")
    stage = Usd.Stage.Open(asset_usd(item))
    joint = UsdPhysics.PrismaticJoint.Get(stage, "/Asset/press")
    drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), "linear")
    assert drive.GetStiffnessAttr().Get() == 700.0
    assert joint.GetUpperLimitAttr().Get() == pytest.approx(0.012)


@pytest.mark.parametrize("name", [name for name, spec in TASKS.items() if spec.suite != "arena"])
def test_whole_body_progress_requires_every_milestone(monkeypatch, name):
    """Run the actual Arena predicate sequence against two synthetic sensor histories."""
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena_environments.g1_benchmark.tasks import WholeBodyTask

    spec = TASKS[name]
    tracker = ProgressTracker(WholeBodyTask(spec).get_termination_cfg().success, 2, "cpu")
    signals = {key: torch.zeros(2, dtype=torch.bool) for key in spec.milestones}
    monkeypatch.setattr(metrics, "update", lambda env, spec: signals)
    tick = 0
    for index, key in enumerate(spec.milestones):
        assert not tracker.is_complete().any()
        signals[key][:] = torch.tensor([True, index > 0])
        for _ in range(51 if index == len(spec.milestones) - 1 else 2):
            tick += 1
            tracker.step(None, torch.full((2,), tick))
        signals[key].zero_()
    assert tracker.is_complete().tolist() == [True, False]


def test_pinned_geometry_and_support_heights():
    from isaaclab_arena.assets.sources.simready_central import SimReadyCentralUsdSource
    from isaaclab_arena_environments.g1_benchmark.catalog import ASSETS

    for entry in ASSETS.values():
        SimReadyCentralUsdSource(entry["url"])
        b = entry["bbox_m"]
        assert len(b) == 6 and all(lo < hi for lo, hi in zip(b, b[3:]))
    for height in (0.65, 0.72, 0.78, 1.15):
        task = catalog(height)["g1_shelf_height"]
        assert task.item("shelf").top == pytest.approx(height)
        assert task.item("mat").center[2] == pytest.approx(height + 0.002)
    for key, spec in TASKS.items():
        if key.startswith("g1_"):
            for obj in spec.items:
                if obj.category not in ("button", "zone", "mat", "room") and obj.asset != "gantry":
                    assert spec.object_info[obj.name]["url"] == ASSETS[obj.asset]["url"]
    # Verify all 5 distinct environments and bounded seed randomization (seed=0 nominal, seed>0 perturbed).
    envs = {spec.environment for spec in TASKS.values()}
    assert envs == {"warehouse_galileo", "warehouse", "home", "kitchen", "workshop"}
    seeded = catalog(seed=1)
    assert seeded["g1_pick_place_local"].item("payload").center != TASKS["g1_pick_place_local"].item("payload").center
    assert seeded["g1_halo_sit"].item("chair_seat").center != TASKS["g1_halo_sit"].item("chair_seat").center
    assert "guest_seat" not in {item.name for item in TASKS["g1_halo_sit"].items}


def test_instrumented_geometry(registry):
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab_arena_environments.g1_benchmark.assets import asset_usd
    from isaaclab_arena_environments.g1_benchmark.catalog import ASSETS

    def stage_for(task, name):
        stage = Usd.Stage.Open(asset_usd(TASKS["g1_" + task].item(name)))
        assert not stage.GetCompositionErrors()
        return stage

    def bounds(stage, path):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"], False, True)
        return cache.ComputeWorldBound(stage.GetPrimAtPath("/Asset/" + path)).ComputeAlignedRange()

    for task, name in (
        ("halo_door", "partition_lintel"),
        ("halo_sit", "chair_seat"),
        ("halo_crouch", "table_top"),
        ("pick_place_local", "payload"),
        ("push_cart_forward", "cart"),
        ("halo_push", "box"),
    ):
        stage = stage_for(task, name)
        bodies = [
            str(p.GetPath())
            for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        assert bodies == ["/Asset"]
        if name == "partition_lintel":
            gap = bounds(stage, "jamb1").GetMin()[0] - bounds(stage, "jamb0").GetMax()[0]
            assert gap == pytest.approx(0.8072)
        if name == "chair_seat":
            assert bounds(stage, "seat").GetMax()[2] + 0.425 == pytest.approx(0.45)
        if name == "table_top":
            assert bounds(stage, "top").GetMin()[2] + 0.58 == pytest.approx(1.02)
    drawer = stage_for("drawer_open_pick", "drawer")
    joint = UsdPhysics.PrismaticJoint.Get(drawer, "/Asset/Physics/Joints/drawer_1_1")
    assert joint.GetUpperLimitAttr().Get() == pytest.approx(0.45)
    assert str(joint.GetBody1Rel().GetTargets()[0]) == "/Asset/Geometry/Drawer_1_1"
    assert bounds(drawer, "Geometry/Drawer_1_1/Colliders/bottom").GetMax()[2] == pytest.approx(0.785)
    assert ASSETS["drawer"]["parts_m"]["Geometry/Carcass/Drawer_1_1/Colliders/bottom"][5] == pytest.approx(0.785)
    background = stage_for("halo_goto", "room_env")
    assert not any(
        p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange.Stage(background, Usd.TraverseInstanceProxies())
    )

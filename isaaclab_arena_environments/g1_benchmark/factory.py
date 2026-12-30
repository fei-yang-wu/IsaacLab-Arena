# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build the fixed layouts through the same G1 embodiment and 50 Hz callback as Galileo."""

from .catalog import TASKS, catalog


def build(factory, cfg):
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.utils.assets import retrieve_file_path
    from isaaclab_arena.assets.hdr_image_library import HomeOfficeHDRRobolab
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import (
        set_control_rate_50hz,
    )
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose

    from .assets import spawn
    from .robot_visuals import configure_g1_inspire_robot_and_camera
    from .tasks import ButtonTask, LiftTask, WholeBodyTask

    spec = TASKS[factory.name]
    if spec.name == "g1_shelf_height":
        spec = catalog(cfg.shelf_height)[spec.name]
    robot = factory.asset_registry.get_asset_by_name("g1_wbc_pink")(
        enable_cameras=cfg.enable_cameras
    )
    robot.set_initial_pose(Pose(spec.spawn))
    scene = Scene(assets=[spawn(i) for i in spec.items])
    if spec.name == "g1_press_button":
        task = ButtonTask(scene.assets["button"], task_description=spec.instruction)
    elif spec.name == "g1_lift_object":
        table = scene.assets["source"]
        table.object_min_z = 0.50
        task = LiftTask(
            scene.assets["payload"], table, episode_length_s=30.0, task_description=spec.instruction
        )
    else:
        task = WholeBodyTask(spec)

    def configure(env_cfg):
        configure_g1_inspire_robot_and_camera(env_cfg)
        # Enclosed ceiling rooms (home/workshop/kitchen/warehouse) include motivated ceiling
        # RectLights/DiskLights; keep a subtle HDR dome fill for realistic metallic reflections.
        env_cfg.scene.g1_light = AssetBaseCfg(
            prim_path="/World/G1Light",
            spawn=sim.DomeLightCfg(
                intensity=450.0, texture_file=retrieve_file_path(HomeOfficeHDRRobolab.texture_file)
            ),
        )
        env_cfg.sim.render_interval = 4
        return set_control_rate_50hz(env_cfg)

    env = IsaacLabArenaEnvironment(
        name=spec.name, scene=scene, embodiment=robot, task=task, env_cfg_callback=configure
    )
    env.object_info = spec.object_info
    return env

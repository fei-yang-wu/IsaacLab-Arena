# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import gc
import os
import sys
from contextlib import nullcontext, suppress
from functools import cache
from types import SimpleNamespace




def get_isaac_sim_version() -> str:
    """Get the version of Isaac Sim."""
    import omni.kit.app

    return omni.kit.app.get_app().get_app_version()


STARTUP_COMPLETE_MARKER = "[isaaclab-arena] AppLauncher initialization complete"


@cache
def prepare_standalone_runtime() -> None:
    """Register native physics and rendering USD schemas before opening a stage."""

    from isaaclab_ov.app import OvrtxLauncher
    from isaaclab_ov.physics import OvPhysxManager

    # Register both the host and native OVStage schemas before either backend opens a scene.
    OvPhysxManager._prepare_stage_creation()  # noqa: SLF001
    OvrtxLauncher()


def configure_simulation_launch(env_cfg, *, visualizer: list[str] | None, device: str) -> None:
    """Apply the viewer selection and check the environment against the active runtime.

    Lab also resolves automatic physics and camera backends here, even for headless runs.
    """
    from isaaclab.app import validate_launch
    from isaaclab_ov.app import OvrtxLauncher

    # Lab drops views without a selected backend. Keep the camera settings for
    # viewport recording, which attaches a headless backend after the environment build.
    views = env_cfg.sim.visualizer_cfgs
    configs = validate_launch(env_cfg, {"visualizer": visualizer, "device": device})
    OvrtxLauncher.resolve_configs(configs)
    if visualizer is None and not env_cfg.sim.visualizer_cfgs:
        env_cfg.sim.visualizer_cfgs = views


class _StandaloneSimulationApp:
    """Process-level lifecycle used by Arena runners without a Kit application."""

    def __init__(self):
        prepare_standalone_runtime()
        self._running = True

    def is_running(self) -> bool:
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        return self._running and (sim is None or sim.is_running())

    def is_exiting(self) -> bool:
        return not self._running

    def close(self) -> None:
        self._running = False
        teardown_simulation_app(make_new_stage=False)


def get_app_launcher(args: argparse.Namespace) -> SimpleNamespace:
    """Launch the standalone OV runtime supported by the pinned Isaac Lab revision."""
    import time

    t0 = time.monotonic()
    visualizers = getattr(args, "visualizer", None) or ()
    # Match Lab's launcher precedence. An explicit --livestream 0 overrides LIVESTREAM.
    livestream = getattr(args, "livestream", -1)
    if livestream is None or livestream < 0:
        livestream = int(os.environ.get("LIVESTREAM", 0))
    xr = getattr(args, "xr", False) or os.environ.get("XR") == "1"
    if (
        livestream
        or xr
        or "kit" in visualizers
        or getattr(args, "experience", None)
        or getattr(args, "require_kit", False)
    ):
        raise ValueError("This Isaac Lab revision runs standalone. Remove Kit, XR and livestream launch options.")
    app_launcher = SimpleNamespace(app=_StandaloneSimulationApp())
    elapsed = time.monotonic() - t0
    sys.__stderr__.write(f"{STARTUP_COMPLETE_MARKER} ({elapsed:.1f}s)\n")
    sys.__stderr__.flush()
    return app_launcher


def teardown_simulation_app(suppress_exceptions: bool = False, make_new_stage: bool = True) -> None:
    """Release the simulation context and USD stage without restarting the application.

    Args:
        suppress_exceptions: Whether to continue cleanup after an error instead of propagating it.
        make_new_stage: Whether to create a fresh USD stage after closing the current one.
    """
    error_manager = suppress(Exception) if suppress_exceptions else nullcontext()
    with error_manager:
        from isaaclab.sim import SimulationContext

        # Lab stops simulation and releases physics, renderers, and the stage in dependency order.
        SimulationContext.clear_instance()

    with error_manager:
        from isaaclab.sim.utils import close_stage, create_new_stage, get_current_stage

        if get_current_stage() is not None:
            close_stage()
        if make_new_stage:
            create_new_stage()


def collect_garbage_and_clear_cuda_cache() -> None:
    """Run GC and release cached CUDA allocations after a sim env is torn down."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reapply_viewer_cfg(env) -> None:
    """Re-apply ViewerCfg camera position after visualizers are initialized.

    ViewportCameraController calls sim.set_camera_view() during __init__, but visualizers
    (e.g. KitVisualizer) are not yet initialized at that point and silently ignore the call.
    After gym.make() returns the visualizers are ready, so we call update_view_location()
    again to apply the configured eye/lookat position.
    """
    unwrapped = env.unwrapped
    vcc = getattr(unwrapped, "viewport_camera_controller", None)
    if vcc is not None:
        vcc.update_view_location()


class SimulationAppContext:
    """Context manager for launching and closing a simulation app."""

    def __init__(self, args: argparse.Namespace):
        """
        Args:
            args (argparse.Namespace): The arguments to the simulation app.
        """
        self.args = args
        self.app_launcher = None

    def is_running(self) -> bool:
        return self.app_launcher.app.is_running()

    def is_exiting(self) -> bool:
        return self.app_launcher.app.is_exiting()

    def __enter__(self):
        self.app_launcher = get_app_launcher(self.args)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Closing simulation app")
        self.app_launcher.app.close()

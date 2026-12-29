# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Register one typed Arena config and factory per benchmark layout."""

from dataclasses import make_dataclass
from types import new_class

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory

from .g1_benchmark.catalog import GALILEO, TASKS
from .g1_benchmark.factory import build


def _register(spec):
    stem = "".join(part.capitalize() for part in spec.name.split("_")) + "Environment"
    fields = [("shelf_height", float, 0.96)] if spec.name == "g1_shelf_height" else []
    cfg = make_dataclass(stem + "Cfg", fields, bases=(ArenaEnvironmentCfg,), module=__name__)
    factory = new_class(
        stem,
        (ArenaEnvironmentFactory[cfg],),
        exec_body=lambda ns: ns.update(__module__=__name__, name=spec.name, tags=("g1", spec.suite), build=build),
    )
    globals()[cfg.__name__] = cfg
    globals()[stem] = register_environment(factory)


for _spec in TASKS.values():
    if _spec.name != GALILEO:
        _register(_spec)

# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Compatibility for Isaac Lab 3.1 math and actuator modules on Torch 2.16."""

from types import FunctionType


def install():
    import torch

    if hasattr(torch.jit, "script"):
        return
    from torch.jit import _freeze, _script, _serialization, _trace

    # Match ImitationLab's eager math helpers without disabling module scripting.
    def script(obj=None, *args, **kwargs):
        if obj is None:
            return lambda target: script(target, *args, **kwargs)
        if isinstance(obj, FunctionType):
            return obj
        return _script.script(obj, *args, **kwargs)

    torch.jit.script = script
    torch.jit.load = _serialization.load
    torch.jit.save = _serialization.save
    torch.jit.trace = _trace.trace
    torch.jit.freeze = _freeze.freeze

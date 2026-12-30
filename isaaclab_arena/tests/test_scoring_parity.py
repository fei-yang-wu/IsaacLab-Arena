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

KINEX=Path(os.getenv("KINEX_SIM_ROOT",Path(__file__).resolve().parents[4]))
CAMPAIGN=Path(os.getenv("HALO_CAMPAIGN",KINEX.parent.parent/"SL/IsaacLab-Imitation/experiments/campaigns/2026-11-29-halo-tasks"))


def definition(path,name,**deps):
    if not path.is_file():
        pytest.skip(f"Missing external scoring reference: {path}")
    tree=ast.parse(path.read_text())
    tree.body=[node for node in tree.body if getattr(node,"name",None)==name]
    assert len(tree.body)==1
    scope=dict(np=np,deque=deque,**deps)
    exec(compile(tree,str(path),"exec"),scope)
    return scope[name]


def tensor(value):
    return torch.tensor([value],dtype=torch.float64)


class Contact:
    """One pair of bodies. Pose, normal and force use the reporting body's frame convention."""
    sensor_count=filter_count=1
    max_contact_data_count=8
    force=0.
    height=.45
    nz=1.
    friction=0.

    def __init__(self):
        self.contact_view=self

    @property
    def data(self):
        return NS(normal_force_matrix_w=NS(torch=tensor([[[0.,0.,self.force]]])))

    def read_normal_contact_data(self,forces,positions,normals,separations,counts,starts):
        counts.fill_(1)
        starts.zero_()
        positions[0,2]=self.height
        normals[0,2]=-self.nz
        forces[0]=self.force
        return 1

    def read_friction_contact_data(self,forces,positions,counts,starts):
        counts.fill_(1)
        starts.zero_()
        positions[0,2]=self.height
        forces[0,2]=-self.friction
        return 1


class Scene(dict):
    env_origins=torch.zeros(1,3)


class Trace:
    def __init__(self,name):
        from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime
        prepare_standalone_runtime()
        from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
        from isaaclab_arena_environments.g1_benchmark.tasks import WholeBodyTask
        self.spec=TASKS["g1_"+name]
        self.device="cpu"
        self.episode_length_buf=torch.zeros(1,dtype=torch.long)
        self.common_step_counter=0
        self.arena_world=NS(get_pose_e=lambda name:self.poses[name])
        self.poses={i.name:tensor([*i.center,0.,0.,0.,1.]) for i in self.spec.items}
        self.poses["robot"]=tensor([0.,0.,.795,0.,0.,0.,1.])
        self.scene=Scene(robot=NS(body_names=["torso_link"],data=NS(projected_gravity_b=NS(torch=tensor([0.,0.,-1.])),
                  body_link_quat_w=NS(torch=tensor([[0.,0.,0.,1.]])))))
        for item in self.spec.items:
            self.scene[item.name]=NS(joint_names=[j[0] for j in item.joints],data=NS(
                root_link_lin_vel_w=NS(torch=tensor([.07,0.,0.])),joint_pos=NS(torch=tensor([0.]*len(item.joints)))))
        task=WholeBodyTask(self.spec)
        for key in vars(task.get_scene_cfg() or NS()):
            self.scene[key]=Contact()
        cfg=task.get_termination_cfg()
        self.tracker=ProgressTracker(cfg.success,1,"cpu")
        self.failures=cfg.failures
        self.failed=False

    def step(self):
        self.episode_length_buf+=1
        self.common_step_counter+=1
        self.tracker.step(self,self.episode_length_buf)
        for term in self.failures.values():
            self.failed |= bool(term.func(self,**term.params)[0])
        return metrics.update(self,self.spec)

    def passed(self):
        return bool(self.tracker.is_complete()[0]) and not self.failed


@pytest.mark.parametrize("task,force,ticks,expected",[
    ("sit",60.,50,False),("sit",110.,50,True),("sit",100.,49,False),("sit",100.,50,True),
    ("sit",120.,50,True),("sit",130.,50,False),("sit",140.,50,False),
    ("door",.8,5,True),("door",1.,5,False),("door",1.2,5,False),
    ("crouch",.8,5,True),("crouch",1.,5,False),("crouch",1.2,5,False),
    ("goto",.25,5,True),("goto",.6,5,True),("goto",1.1,5,False),
    ("push",.29,12,False),("push",.31,12,True),("push",.4,12,True)])
def test_halo(task,force,ticks,expected,monkeypatch):
    import mujoco
    path=KINEX/"simulators/halo/kinex_sim_halo/scoring.py"
    hip=definition(path,"hip_support")
    evidence=definition(path,"Evidence",hip_support=hip)()
    judge=definition(CAMPAIGN/"run.py","judge")
    e=Trace("halo_"+task)
    con={k:[] for k in evidence.peaks}
    log={k:[] for k in ("pose","tilt","torso_tilt","box","top")}
    ctx=NS(log=log,contact=con)
    ctx.env=NS(m=NS(geom=lambda _:NS(id=0),geom_size=np.array([[0.,0.,.019]]),geom_bodyid=[0,1],
                 body=lambda _:NS(name="left_hip_pitch_link")),d=NS(geom_xpos=np.array([[0.,0.,.431]])),robot_geoms={1})
    params={"target":np.array([3.,0.]),"chair":{"pos":np.array([.645,.846])},
            "table":{"pos":[0.,1.25],"size":[1.4,.7],"yaw":0.,"top":1.225}}
    layout={"sit":"chair","door":"door","crouch":"table"}.get(task,task)
    for i in range(ticks):
        r=e.poses["robot"][0]
        for values in con.values():values.append(0.)
        if task=="sit":
            r[:3]=torch.tensor([.645,.846,.55])
            sensor=e.scene["seat_contact"]
            sensor.force=0. if force==120. and i==20 else force
            sensor.height=.40 if force==130. else .45
            sensor.nz=.6 if force==140. else 1.
            con["seat"][-1]=sensor.force
            frame=np.array([[0.,0.,sensor.nz],[1.,0.,0.],[0.,1.,0.]])
            ctx.env.d.contact=[NS(geom1=0,geom2=1,pos=[0.,0.,sensor.height],frame=frame)]
            monkeypatch.setattr(mujoco,"mj_contactForce",lambda m,d,k,w:w.__setitem__(slice(None),[sensor.force,0,0,0,0,0]))
        elif task in ("door","crouch"):
            r[0 if task=="door" else 1]=[0.,.4,1.1,1.3,2.][i]
            hit=force if i==2 else 0.
            con["wall" if task=="door" else "table"][-1]=hit
            e.scene["hit_"+metrics.hazards(e.spec)[0]].force=hit
        elif task=="goto":
            r[0]=3.-force
        else:
            box=e.poses["box"][0]
            box[0]=.98+(force if i else 0.)
            if force==.4:box[3]=.3
            log["box"].append(box[:3].tolist())
        log["pose"].append([float(r[0])+(3.55 if task=="door" else 0.),float(r[1]),float(r[2])])
        for k in ("tilt","torso_tilt","top"):log[k].append(0.)
        evidence.sample(ctx)
        m=e.step()
    if task=="sit":evidence.finish_sit(ticks)
    ref=evidence.measures([layout],judge(task,ctx,params,False)["success"])
    assert ref["passed"]==expected==bool(m["reference_passed"])
    for key in ("door_or_wall_contact_max_N","table_contact_max_N","hip_top_mean_N"):
        if ref[key] is not None:assert m[key].item()==pytest.approx(ref[key])
    strict=expected and not (task=="goto" and force>.3 or task=="push" and force==.4)
    assert e.passed()==strict

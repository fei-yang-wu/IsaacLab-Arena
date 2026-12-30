# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena-native G1 task and termination contracts."""

from dataclasses import fields as dataclass_fields
from functools import partial

from isaaclab.managers import EventTermCfg, TerminationTermCfg
from isaaclab.sensors import ContactSensorCfg

from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.lift_object_task import LiftObjectTask
from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg
from isaaclab_arena.tasks.press_button_task import PressButtonTask
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.configclass import make_configclass

from .catalog import GALILEO, TASKS
from .metrics import contact_groups, failed, galileo_verified_lift, hazards, milestone, move_prop

# Hand contact regexes supporting both Dex3 3-finger hands and Inspire 5-finger hands.
HAND_CONTACT_PATTERNS = {
    "left": (
        "Robot/(left_(hand_.*|wrist_yaw_link)|L_(index|middle|ring|pinky|thumb)_.*"
        "|L_hand_base_link|left_hand_base_link)"
    ),
    "right": (
        "Robot/(right_(hand_.*|wrist_yaw_link)|R_(index|middle|ring|pinky|thumb)_.*"
        "|R_hand_base_link|right_hand_base_link)"
    ),
}


def failure(spec, key):
    return TerminationTermCfg(func=failed, params={"spec": spec, "key": key})


class G1Safety:
    """Preserve native task predicates, sensors and failures."""

    def get_termination_cfg(self):
        cfg = super().get_termination_cfg()
        cfg.failures["robot_fall"] = failure(TASKS[self.benchmark_name], "robot_fall")
        return cfg


class GalileoTask(G1Safety, PickAndPlaceTask):
    benchmark_name = GALILEO

    def get_scene_cfg(self):
        base = super().get_scene_cfg()
        if self.contact_sensor_name is None:
            return base
        scene_fields = []
        if base is not None:
            for field in dataclass_fields(base):
                value = getattr(base, field.name)
                scene_fields.append((field.name, type(value), value))
        robot_box = ContactSensorCfg(
            prim_path=self.pick_up_object.get_contact_sensor_prim_path(),
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"],
            max_contact_data_count_per_prim=128,
        )
        scene_fields.append(("galileo_robot_box_contact", ContactSensorCfg, robot_box))
        return make_configclass("GalileoSceneCfg", scene_fields)()

    def get_termination_cfg(self):
        cfg = super().get_termination_cfg()
        spec = TASKS[self.benchmark_name]
        pick_and_place = cfg.success[0]
        seq = pick_and_place.get_sequence(pick_and_place.sequence_names[0])
        _, place_predicate = [pred for pred, _ in seq]
        cfg.success = [
            CompletionCriteria(
                name=pick_and_place.name,
                predicate_sequence=[
                    partial(galileo_verified_lift, spec=spec, object_name=self.pick_up_object.name),
                    place_predicate,
                ],
            )
        ]
        return cfg


class ButtonTask(G1Safety, PressButtonTask):
    benchmark_name = "g1_press_button"


class LiftTask(G1Safety, LiftObjectTask):
    benchmark_name = "g1_lift_object"


class WholeBodyTask(TaskBase):
    def __init__(self, spec):
        super().__init__(episode_length_s=30.0, task_description=spec.instruction)
        self.spec = spec

    def get_termination_cfg(self):
        spec = self.spec
        keys = ["robot_fall"]
        if hazards(spec):
            keys.append("impact")
        if spec.name == "g1_clutter_pick":
            keys.append("disturbed")
        if spec.suite == "contact":
            keys.append("premature_lift")
        holds = {"placed": 10, "pushed": 10, "floor_lift": 10, "parked": 20, "held_clear": 10}
        predicates = []
        for key in spec.milestones:
            pred = partial(milestone, spec=spec, key=key)
            predicates.append(TrueForConsecutiveStepsCfg(pred, holds[key]) if key in holds else pred)
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            failures={k: failure(spec, k) for k in keys},
            success=[CompletionCriteria(name=spec.name, predicate_sequence=predicates)],
        )

    def get_scene_cfg(self):
        fields = []

        def contact(key, body, partner="Robot/.*"):
            partners = [partner] if isinstance(partner, str) else partner
            sensor = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/" + body,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/" + p for p in partners],
                max_contact_data_count_per_prim=128,
            )
            fields.append((key, ContactSensorCfg, sensor))

        for name in hazards(self.spec):
            contact("hit_" + name, name)
        if "seated" in self.spec.milestones:
            contact("seat_contact", "chair_seat", "Robot/(pelvis|.*_hip_.*)")
        if "payload" in self.spec.object_info:
            contact("robot_contact", "payload")
            others = []
            for item in self.spec.items:
                if item.role == "background" or item.name == "payload":
                    continue
                if item.name == "button":
                    others.append("button/(base|slider)")
                elif item.name == "drawer":
                    others.append("drawer/Geometry/(Carcass|Drawer_[1-4]_1)")
                else:
                    others.append(item.name)
            contact("support_contact", "payload", others)
            if self.spec.suite != "industrial":
                for paths in contact_groups(self.spec).values():
                    for path in paths:
                        contact("peak_" + path.replace("/", "_"), path)
            if "placed" in self.spec.milestones:
                contact("mat_contact", "payload", "mat")
            if {"bimanual_lift", "held_clear", "floor_lift"}.intersection(self.spec.milestones):
                for hand, pattern in HAND_CONTACT_PATTERNS.items():
                    contact(hand + "_contact", "payload", pattern)
        return make_configclass("G1Contacts", fields)() if fields else None

    def get_events_cfg(self):
        if self.spec.suite != "async":
            return None
        if self.spec.name.endswith("target"):
            params = {
                "name": "mat",
                "travel": 0.36,
                "duration_s": 1.0,
                "trigger_mode": "moving_target",
                "spec": self.spec,
            }
        else:
            params = {
                "name": "blocker",
                "travel": 2.0,
                "duration_s": 1.5,
                "trigger_mode": "dynamic_obstacle",
                "spec": self.spec,
            }
        event = EventTermCfg(func=move_prop, mode="interval", interval_range_s=(0.02, 0.02), params=params)
        return make_configclass("Motion", [("move_prop", EventTermCfg, event)])()

    def get_mimic_env_cfg(self, arm_mode):
        return None

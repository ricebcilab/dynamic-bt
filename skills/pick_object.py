"""Skill: stateless pick. Fly to a hover above the object, descend once aligned, close on arrival."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .approach_and_align import ApproachAndAlign


class PickObject(ApproachAndAlign):
    """Merged approach + descend + grasp whose action depends only on the current pose."""

    def __init__(
        self, outer_margin=0.06, inner_margin=0.02, descend_speed=0.5,
        grasp_tolerance=0.1, grasp_offset_max=0.05, grasp_offset_min=0.0,
        grasp_offset_scale=0.4, gripper_offset=0.055,
        **kwargs):

        super().__init__(**kwargs)

        self.outer_margin = float(outer_margin)
        self.inner_margin = float(inner_margin)
        self.descend_speed = float(descend_speed)
        self.grasp_tolerance = grasp_tolerance
        self.grasp_offset_max = float(grasp_offset_max)
        self.grasp_offset_min = float(grasp_offset_min)
        self.grasp_offset_scale = float(grasp_offset_scale)
        self.gripper_offset = float(gripper_offset)
        self.grasped_id = None

    def reset(self):
        super().reset()
        self.grasped_id = None

    def get_action(self, task_state):
        eef_pos = task_state['eef_pos']
        eef_rot = R.from_quat(task_state['eef_quat'])
        tgt_id = task_state['tgt_id']
        if not self._is_compatible(tgt_id, task_state):
            return np.zeros(7)

        obj_pos = task_state['obj_pos'][tgt_id]
        obj_quat = task_state['obj_quat'][tgt_id]
        obj_bbox = task_state['obj_bbox'][tgt_id]
        target_rot = self._grasp_orientation(eef_rot, obj_quat, tgt_id)

        # Hover point above the object and grasp point at it
        hover_pos = obj_pos.copy()
        hover_pos[2] = obj_bbox[5] + self.approach_offset
        h_obj = float(obj_bbox[5] - obj_bbox[4])
        grasp_offset = float(np.clip(
            self.grasp_offset_max - h_obj * self.grasp_offset_scale,
            self.grasp_offset_min, self.grasp_offset_max))
        grasp_pos = obj_pos + target_rot.apply(
            np.array([0.0, 0.0, -(grasp_offset + self.gripper_offset)]))

        # Slide the target from hover to grasp as the gripper lines up
        d_xy = np.linalg.norm(eef_pos[:2] - obj_pos[:2])
        descent = float(np.clip(
            (self.outer_margin - d_xy) / (self.outer_margin - self.inner_margin), 0.0, 1.0))
        target_pos = hover_pos + descent * (grasp_pos - hover_pos)
        twist = self._compute_twist(eef_pos, eef_rot, target_pos, target_rot)
        if descent > 0.0:
            twist[2] = max(twist[2], -self.descend_speed)

        # APF collision avoidance (exclude target object), faded out over the descent
        obstacles = [bbox for oid, bbox in task_state['obj_bbox'].items()
                     if oid != tgt_id]
        apf = (1.0 - descent) * self._compute_apf(
            eef_pos, obstacles, self.safe_dist, self.repulsive_gain)
        if (np.dot(twist[:3], apf)
                < -np.linalg.norm(twist[:3]) * np.linalg.norm(apf) * 0.8):
            twist[:3] += np.array(
                [0.0, 0.0, abs(np.dot(twist[:3], apf))])
        twist[:3] += apf

        # Close gripper when within tolerance of the grasp point
        bbox_size = np.array([
            obj_bbox[1] - obj_bbox[0],
            obj_bbox[3] - obj_bbox[2],
            obj_bbox[5] - obj_bbox[4],
        ])
        close = np.all(np.abs(grasp_pos - eef_pos) <= self.grasp_tolerance * bbox_size)

        return np.concatenate([twist, [-1.0 if close else 1.0]])

    def is_complete(self, task_state):
        done = super().is_complete(task_state)
        if done:
            # Object actually grasped: the observed one, else the nearest
            self.grasped_id = task_state.get('acquired_id')
            if self.grasped_id is None:
                self.grasped_id = min(
                    task_state['obj_pos'],
                    key=lambda oid: np.linalg.norm(
                        task_state['obj_pos'][oid] - task_state['eef_pos']),
                    default=None)
        return done

    @property
    def message(self):
        msg = super().message
        if self.grasped_id is not None:
            msg["tgt_id"] = str(self.grasped_id)
        return msg

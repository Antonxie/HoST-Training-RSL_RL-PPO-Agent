# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_air_time(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_air_time_positive_biped(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    # Penalize feet sliding
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]

    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def track_lin_vel_xy_yaw_frame_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity aligned robot frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def stand_still_joint_deviation_l1(
    env, command_name: str, command_threshold: float = 0.06, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize offsets from the default joint positions when the command is very small."""
    command = env.command_manager.get_command(command_name)
    # Penalize motion when command is nearly zero.
    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.norm(command[:, :2], dim=1) < command_threshold)


def host_style_waist_deviation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize deviation of waist joints from neutral position (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    waist_joint_ids = [i for i, name in enumerate(asset.joint_names) if "waist" in name.lower()]
    if len(waist_joint_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    waist_pos = asset.data.joint_pos[:, waist_joint_ids]
    return torch.sum(torch.abs(waist_pos), dim=1)


def host_style_hip_yaw_deviation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize deviation of hip yaw joints from zero (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    hip_yaw_ids = [i for i, name in enumerate(asset.joint_names) if "hip_yaw" in name.lower()]
    if len(hip_yaw_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    hip_yaw_pos = asset.data.joint_pos[:, hip_yaw_ids]
    return torch.sum(torch.abs(hip_yaw_pos), dim=1)


def host_style_hip_roll_deviation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize deviation of hip roll joints from zero (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    hip_roll_ids = [i for i, name in enumerate(asset.joint_names) if "hip_roll" in name.lower()]
    if len(hip_roll_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    hip_roll_pos = asset.data.joint_pos[:, hip_roll_ids]
    return torch.sum(torch.abs(hip_roll_pos), dim=1)


def host_style_knee_deviation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize deviation of knee joints from zero (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    knee_ids = [i for i, name in enumerate(asset.joint_names) if "knee" in name.lower()]
    if len(knee_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    knee_pos = asset.data.joint_pos[:, knee_ids]
    return torch.sum(torch.abs(knee_pos), dim=1)


def host_style_shoulder_roll_deviation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize deviation of shoulder roll joints from zero (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    shoulder_roll_ids = [i for i, name in enumerate(asset.joint_names) if "shoulder_roll" in name.lower()]
    if len(shoulder_roll_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    shoulder_roll_pos = asset.data.joint_pos[:, shoulder_roll_ids]
    return torch.sum(torch.abs(shoulder_roll_pos), dim=1)


def host_style_shank_orientation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward shank (lower leg) being close to vertical/parallel to gravity (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    shank_link_ids = [i for i, name in enumerate(asset.body_names) if "shank" in name.lower() or "calf" in name.lower()]
    if len(shank_link_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    shank_quat = asset.data.body_quat_w[:, shank_link_ids, :]
    up_vec = torch.tensor([0.0, 0.0, 1.0], device=env.device).view(1, 1, 3).expand(shank_quat.shape[0], shank_quat.shape[1], 3)
    shank_up = quat_apply_inverse(shank_quat, up_vec)
    shank_up_abs = torch.abs(shank_up[:, :, 2])
    return torch.mean(shank_up_abs, dim=1)


def host_style_ground_parallel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward torso being parallel to ground (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    torso_quat = asset.data.body_quat_w[:, 0, :]
    up_vec = torch.tensor([0.0, 0.0, 1.0], device=env.device).repeat(env.num_envs, 1)
    torso_up = quat_apply_inverse(torso_quat, up_vec)
    # We want torso_up[:, 2] to be near 0 (parallel to ground) early on.
    torso_up_abs = torch.abs(torso_up[:, 2])
    return torch.exp(-5.0 * torch.square(torso_up_abs))


def host_style_feet_distance(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward feet being at a good distance apart (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    left_foot_ids = [i for i, name in enumerate(asset.body_names) if "left_ankle" in name.lower()]
    right_foot_ids = [i for i, name in enumerate(asset.body_names) if "right_ankle" in name.lower()]
    if len(left_foot_ids) == 0 or len(right_foot_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    left_foot_pos = asset.data.body_pos_w[:, left_foot_ids[0], :2]
    right_foot_pos = asset.data.body_pos_w[:, right_foot_ids[0], :2]
    foot_dist = torch.norm(left_foot_pos - right_foot_pos, dim=1)
    target_dist = torch.tensor(0.25, device=env.device)
    return torch.exp(-torch.square(foot_dist - target_dist) / 0.01)


def host_style_feet_stumble(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize feet being at wrong height or stumbling (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    # Use asset for position and velocity
    foot_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    foot_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    stumble_penalty = torch.relu(foot_height - 0.05) + torch.relu(foot_vel_xy - 0.3)
    return torch.sum(stumble_penalty, dim=1)


def host_target_feet_height_var(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward feet height variation for dynamic lift-off (HoST target reward)."""
    asset = env.scene[asset_cfg.name]
    foot_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    return torch.var(foot_height, dim=1)


def host_style_lower_body_deviation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize lower body joints deviation from natural pose (HoST style reward)."""
    asset = env.scene[asset_cfg.name]
    lower_body_joints = [
        ".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint",
        ".*_knee_joint", ".*_ankle_pitch_joint", ".*_ankle_roll_joint"
    ]
    joint_ids = [i for i, name in enumerate(asset.joint_names) if any(pattern.strip(".*") in name for pattern in lower_body_joints)]
    if len(joint_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    joint_pos = asset.data.joint_pos[:, joint_ids]
    return torch.sum(torch.abs(joint_pos), dim=1)


def host_style_ang_vel_xy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward low angular velocity in xy plane (HoST style reward for stability)."""
    asset = env.scene[asset_cfg.name]
    ang_vel_xy = asset.data.root_ang_vel_w[:, :2].norm(dim=1)
    return ang_vel_xy


def host_target_ang_vel_xy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward xy angular velocity for dynamic standing up motion (HoST target reward)."""
    asset = env.scene[asset_cfg.name]
    ang_vel_xy = asset.data.root_ang_vel_w[:, :2].norm(dim=1)
    return ang_vel_xy


def host_target_lin_vel_xy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward xy linear velocity for dynamic standing up motion (HoST target reward)."""
    asset = env.scene[asset_cfg.name]
    lin_vel_xy = asset.data.root_lin_vel_w[:, :2].norm(dim=1)
    return lin_vel_xy


def host_target_upper_dof_pos(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward upper body being close to zero pose."""
    asset = env.scene[asset_cfg.name]
    upper_body_joints = [
        ".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*"
    ]
    joint_ids = [i for i, name in enumerate(asset.joint_names) if any(pattern.strip(".*") in name for pattern in upper_body_joints)]
    if len(joint_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    joint_pos = asset.data.joint_pos[:, joint_ids]
    return torch.sum(torch.abs(joint_pos), dim=1)


def host_target_orientation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward upright orientation for successful stand-up (HoST target reward)."""
    asset = env.scene[asset_cfg.name]
    torso_quat = asset.data.body_quat_w[:, 0, :]
    up_vec = torch.tensor([0.0, 0.0, 1.0], device=env.device).repeat(env.num_envs, 1)
    torso_up = quat_apply_inverse(torso_quat, up_vec)
    # We want torso_up[:, 2] to be 1.0 (perfectly upright).
    # If it's -1 (upside down), we want 0 reward or penalty.
    # So we use a monotonic function rather than torch.square.
    return torch.exp(-5.0 * torch.square(1.0 - torso_up[:, 2]))


def host_target_base_height(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), target_height: float = 0.75) -> torch.Tensor:
    """Reward base height tracking target height."""
    asset = env.scene[asset_cfg.name]
    base_height = asset.data.root_pos_w[:, 2]
    return torch.exp(-torch.square(base_height - target_height) / 0.1)

def base_height_l2(
    env: ManagerBasedRLEnv, target_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize asset height from its target using L2 squared kernel.

    Note:
        For standing tasks, the target height is usually the initial height of the asset.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    height_error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    return height_error

def left_right_asymmetry(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize asymmetry between left and right leg joints."""
    asset = env.scene[asset_cfg.name]
    
    # Identify left and right leg joints
    left_joints = [i for i, name in enumerate(asset.joint_names) if name.startswith("left_") and any(part in name for part in ["hip", "knee", "ankle"])]
    right_joints = [i for i, name in enumerate(asset.joint_names) if name.startswith("right_") and any(part in name for part in ["hip", "knee", "ankle"])]
    
    if len(left_joints) == 0 or len(right_joints) == 0 or len(left_joints) != len(right_joints):
        return torch.zeros(env.num_envs, device=env.device)
        
    left_pos = asset.data.joint_pos[:, left_joints]
    right_pos = asset.data.joint_pos[:, right_joints]
    
    # Calculate asymmetry (assuming symmetric joints have same sign convention for G1, wait, do they?)
    # For G1, pitch joints usually have same sign, roll joints might have opposite signs, yaw opposite.
    # Let's just penalize L2 difference for now, or assume we just want to penalize large differences in magnitude.
    asymmetry = torch.abs(torch.abs(left_pos) - torch.abs(right_pos))
    return torch.sum(asymmetry, dim=1)


def both_feet_stable_contact(env, sensor_cfg: SceneEntityCfg, contact_time_threshold: float = 0.5) -> torch.Tensor:
    """Reward both feet being in stable contact with ground for a minimum duration."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    if hasattr(contact_sensor.data, 'current_contact_time'):
        contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    else:
        # Fallback if current_contact_time doesn't exist
        contact_time = torch.where(contact_sensor.data.net_forces_w_history[:, 0, sensor_cfg.body_ids, 2] > 1.0, 1.0, 0.0)
    
    # Check if both feet have contact time > threshold
    left_foot_stable = contact_time[:, 0] > contact_time_threshold
    right_foot_stable = contact_time[:, 1] > contact_time_threshold
    
    return torch.logical_and(left_foot_stable, right_foot_stable).float()

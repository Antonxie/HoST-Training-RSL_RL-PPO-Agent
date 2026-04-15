# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# HoST Fall Recovery Training - Learning to stand up from fallen state

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_assets import G1_29DOF_CFG
from .rough_env_cfg import G1RoughEnvCfg

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp


@configclass
class G1HoSTFallRecoveryEnvCfg(G1RoughEnvCfg):
    """HoST Fall Recovery Training Configuration for G1 29DOF Robot.

    This environment trains the robot to recover from fallen states and stand up.
    Based on HoST (Humanoid Standing-up) training framework.
    """

    def __post_init__(self):
        super().__post_init__()

        # Use 29DOF G1 model for training
        self.scene.robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.activate_contact_sensors = True

        # Flat terrain for simplicity
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.curriculum.terrain_levels = None

        # HoST Fall Recovery: Initial state is fallen (low height, lying pose)
        # We spawn slightly higher so random orientations/postures don't clip into the ground and explode
        fall_height = 0.6
        self.scene.robot.init_state.pos = (0.0, 0.0, fall_height)

        # Lying pose - legs bent, arms spread
        # 29DOF G1 joint names
        self.scene.robot.init_state.joint_pos = {
            # Legs - bent/lied pose
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.15,
            ".*_hip_pitch_joint": -1.5,
            ".*_knee_joint": 2.5,
            ".*_ankle_pitch_joint": -0.8,
            ".*_ankle_roll_joint": 0.0,
            # Waist - neutral
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": -0.3,
            # Arms - spread for balance during recovery
            ".*_shoulder_pitch_joint": -0.5,
            ".*_shoulder_roll_joint": 0.8,
            ".*_shoulder_yaw_joint": 0.0,
            ".*_elbow_joint": 1.0,
            ".*_wrist_roll_joint": 0.0,
            ".*_wrist_pitch_joint": 0.0,
            ".*_wrist_yaw_joint": 0.0,
        }

        # Root orientation for lying face down (90 degree pitch)
        # self.scene.robot.init_state.rot = (0.70711, 0.0, 0.70711, 0.0) # w, x, y, z
        self.scene.robot.init_state.rot = (0.70711, 0.0, 0.0, 0.0) # w, x, y, z -> maybe we just lie normally or let PD control handle it
        
        # Give random initial orientations to encourage learning from different fall states
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14), "pitch": (-3.14, 3.14), "roll": (-3.14, 3.14)},
                "velocity_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "z": (-0.5, 0.5),
                    "roll": (-0.5, 0.5),
                    "pitch": (-0.5, 0.5),
                    "yaw": (-0.5, 0.5),
                },
            }
        )

        # Randomize initial joint positions to simulate various lying, sitting, and sprawling postures
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "position_range": (-1.5, 1.5),  # Large offset to ensure diverse postures
                "velocity_range": (-0.5, 0.5),
            },
        )

        # Randomization
        self.events.push_robot = None
        self.events.add_base_mass = None
        
        # Zero out commands for pure stand-up recovery (we don't want to track random velocities)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        # More envs for fall recovery (diverse initial states)
        self.scene.num_envs = 4096

        # HoST Reward Groups: task, regularization, style, target
        # Based on g1_config_platform.py from HoST

        # ===== TASK REWARDS (Primary objectives) =====
        # Task orientation: reward torso being upright
        self.rewards.host_task_orientation = RewTerm(
            func=mdp.host_target_orientation,
            weight=1.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Task head height: reward head being high (standing up)
        self.rewards.host_task_head_height = RewTerm(
            func=mdp.host_target_base_height,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "target_height": 1.0,
            },
        )

        # Disable standard velocity tracking rewards
        self.rewards.track_lin_vel_xy_exp.weight = 0.0
        self.rewards.track_ang_vel_z_exp.weight = 0.0

        # ===== REGULARIZATION REWARDS ( discourage excessive effort) =====
        # Regularization: low joint acceleration
        self.rewards.regu_dof_acc = RewTerm(
            func=mdp.joint_acc_l2,
            weight=-2.5e-7,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Regularization: smooth action rate
        self.rewards.regu_action_rate = RewTerm(
            func=mdp.action_rate_l2,
            weight=-0.05, # Increased penalty to stop high frequency twitching
        )

        # Regularization: low torques
        self.rewards.regu_torques = RewTerm(
            func=mdp.joint_torques_l2,
            weight=-2.5e-6,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Regularization: low joint velocity
        self.rewards.regu_dof_vel = RewTerm(
            func=mdp.joint_vel_l1,
            weight=-0.001,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Regularization: joint position limits
        self.rewards.regu_dof_pos_limits = RewTerm(
            func=mdp.joint_pos_limits,
            weight=-100.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # ===== STYLE REWARDS (Encourage natural standing motion) =====
        # Style: waist deviation from neutral
        self.rewards.style_waist_deviation = RewTerm(
            func=mdp.host_style_waist_deviation,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: hip yaw deviation
        self.rewards.style_hip_yaw_deviation = RewTerm(
            func=mdp.host_style_hip_yaw_deviation,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: hip roll deviation
        self.rewards.style_hip_roll_deviation = RewTerm(
            func=mdp.host_style_hip_roll_deviation,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: knee deviation
        self.rewards.style_knee_deviation = RewTerm(
            func=mdp.host_style_knee_deviation,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: shoulder roll deviation
        self.rewards.style_shoulder_roll_deviation = RewTerm(
            func=mdp.host_style_shoulder_roll_deviation,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: shank orientation (lower leg parallel to gravity when standing)
        self.rewards.style_shank_orientation = RewTerm(
            func=mdp.host_style_shank_orientation,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: torso parallel to ground
        self.rewards.style_ground_parallel = RewTerm(
            func=mdp.host_style_ground_parallel,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: feet distance
        self.rewards.style_feet_distance = RewTerm(
            func=mdp.host_style_feet_distance,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: feet stumble (penalize feet at wrong height) - Reduced weight for HoST
        self.rewards.style_feet_stumble = RewTerm(
            func=mdp.host_style_feet_stumble,
            weight=-2.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_ankle_roll_link"]),
                "asset_cfg": SceneEntityCfg("robot", body_names=[".*_ankle_roll_link"]),
            },
        )

        # Style: lower body deviation
        self.rewards.style_lower_body_deviation = RewTerm(
            func=mdp.host_style_lower_body_deviation,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Style: angular velocity xy
        self.rewards.style_ang_vel_xy = RewTerm(
            func=mdp.host_style_ang_vel_xy,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # ===== TARGET REWARDS (Encourage successful stand-up) =====
        # Target: angular velocity xy (dynamic motion) - We want 0 for standing
        self.rewards.target_ang_vel_xy = RewTerm(
            func=mdp.host_target_ang_vel_xy,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Target: linear velocity xy - We want 0 for standing
        self.rewards.target_lin_vel_xy = RewTerm(
            func=mdp.host_target_lin_vel_xy,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Target: feet height variation (lifting feet) - Can cause twitching, let's remove
        self.rewards.target_feet_height_var = RewTerm(
            func=mdp.host_target_feet_height_var,
            weight=0.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_ankle_roll_link"]),
                "asset_cfg": SceneEntityCfg("robot")
            },
        )

        # Target: upper body DOF position (penalize non-zero pose to encourage standing up naturally)
        self.rewards.target_upper_dof_pos = RewTerm(
            func=mdp.host_target_upper_dof_pos,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Target: orientation (upright)
        self.rewards.target_orientation = RewTerm(
            func=mdp.host_target_orientation,
            weight=20.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Target: base height (standing height)
        self.rewards.target_base_height = RewTerm(
            func=mdp.host_target_base_height,
            weight=30.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "target_height": 0.75,
            },
        )

        # ===== BASE HEIGHT REWARD (Track progress to standing) =====
        # Base height target that increases as robot stands up
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2,
            weight=-2.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "target_height": 0.75,
            },
        )

        # ===== HEAD PENALTY (Prevent diving into the ground) =====
        # Penalize if head goes too low (below waist or ground)
        self.rewards.head_height_penalty = RewTerm(
            func=mdp.base_height_l2,  # Reuse base height logic for head link if we want, or define new.
            weight=0.0, # We'll just disable this one for now, since we've fixed the target orientation bug.
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "target_height": 1.0,
            },
        )

        # ===== STABILITY PENALTIES =====
        # Penalize base orientation deviation from upright
        self.rewards.flat_orientation_l2.weight = -0.5

        # Penalize vertical linear velocity
        self.rewards.lin_vel_z_l2.weight = -0.1

        # Penalize xy angular velocity
        self.rewards.ang_vel_xy_l2.weight = -0.1

        # ===== CONTACT REWARDS =====
        # Reward both feet stable contact when standing
        self.rewards.both_feet_stable_contact = RewTerm(
            func=mdp.both_feet_stable_contact,
            weight=2.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_ankle_roll_link"]),
            },
        )

        # Penalize foot sliding
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            },
        )

        # ===== SYMMETRY REWARDS =====
        # Penalize left-right asymmetry
        self.rewards.left_right_asymmetry = RewTerm(
            func=mdp.left_right_asymmetry,
            weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        ".*_hip_yaw_joint",
                        ".*_hip_roll_joint",
                        ".*_hip_pitch_joint",
                        ".*_knee_joint",
                        ".*_ankle_pitch_joint",
                        ".*_ankle_roll_joint",
                        ".*_shoulder_pitch_joint",
                        ".*_shoulder_roll_joint",
                        ".*_shoulder_yaw_joint",
                        ".*_elbow_joint",
                    ],
                )
            },
        )

        # ===== TERMINATION CONDITIONS =====
        # DO NOT terminate when standing up! We want the robot to STAY standing to accumulate rewards.
        self.terminations.standing_up = None

        # Episode length: reduce from 30s to 12s. 
        # If it hasn't stood up in 12s, it's probably stuck in a bad local minima. Reset and try again.
        self.episode_length_s = 12.0

        # Terminate on illegal contact (torso touching ground) - DISABLED for fall recovery
        self.terminations.illegal_contact = None
        self.terminations.base_contact = None

        # Terminate on time out
        self.terminations.time_out = DoneTerm(func=mdp.time_out, time_out=True)

        # ===== COMMAND SETTINGS =====
        # Minimal velocity command (standing still)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        # ===== DISTURBANCE SETTINGS =====
        # Reduce external disturbances for fall recovery training
        if hasattr(self.events, 'base_external_force_torque'):
            self.events.base_external_force_torque.params["force_range"] = (0.0, 0.0)
            self.events.base_external_force_torque.params["torque_range"] = (0.0, 0.0)


# Backward compatibility alias
G1StandEnvCfg = G1HoSTFallRecoveryEnvCfg
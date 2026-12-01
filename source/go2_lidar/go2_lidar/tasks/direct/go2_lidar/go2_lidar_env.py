# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gymnasium as gym
import torch
import math
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.buffers import DelayBuffer
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.managers import CommandManager, CurriculumManager

# Shared with the navigation env and the robot (single implementation of the sensor / observation logic)
from .go2_perception import HeightGrid
from .go2_perception.height_grid import rays_in_lidar_frame
from .go2_perception.locomotion import ProprioHistory, build_loc_obs, build_proprio_foot, loc_frame_dim, build_proprio_joint, LocomotionController
from .go2_perception.sim_noise import (
    CellDropout, LidarBlackout, LidarMisalignment, height_image, sample_lag, set_buffer_lag
)
from .go2_perception.go2_foot_ik import Go2FootIK

from .go2_lidar_env_cfg import Go2LidarFlatEnvCfg, Go2LidarRoughEnvCfg

""" windows:
python ./scripts/rsl_rl/train.py --task Isaac-Velocity-Rough-Go2-Lidar-Direct-v0 --num_envs 2048 --headless
"""

class Go2LidarEnv(DirectRLEnv):
    cfg: Go2LidarFlatEnvCfg | Go2LidarRoughEnvCfg

    def __init__(self, cfg: Go2LidarFlatEnvCfg | Go2LidarRoughEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._gait_phase = torch.rand(self.num_envs, device=self.device)        # random so envs aren't in sync
        self._foot_phase_offset = torch.tensor([0.0, 0.5, 0.5, 0.0], device=self.device)  # FL, FR, RL, RR (trot)
        self._should_move_cur = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            

        # Feet position command (deviation from default feet positions)
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._previous_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )
        self._previous_previous_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )
        self._action_scale = torch.tensor(self.cfg.action_scale, device=self.device, dtype=torch.float32)
        
        # Joint position command (deviation from default joint positions)
        self._joint_targets = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )
        self._previous_joint_targets = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )
        
        
        
        # Actor proprio history [frame(t-H), ..., frame(t)], H = cfg.proprio_hist_length (same class as nav / robot).
        # The critic keeps a single privileged frame.
        self.action_space = "foot" if self.cfg.foot_action_space else "joint"
        self.proprio_hist = ProprioHistory(
            self.num_envs, loc_frame_dim(self._actions.shape[1], self.action_space), int(self.cfg.proprio_hist_length), self.device
        )
        # IK Go2 foot pos
        if self.cfg.foot_action_space:
            self.ik : Go2FootIK = Go2FootIK(device=self.device)
            self._default_foot = self.ik.default_foot_pos(self._robot.data.default_joint_pos)
            self._foot_target = torch.zeros(self.num_envs, 4, 3, device=self.device)
            self._ik_violation = torch.zeros(self.num_envs, device=self.device)

        # X/Y linear velocity and yaw angular velocity commands
        self.command_manager = CommandManager(self.cfg.commands, self)
        
        # curriculum manager: keep track of the ability of the robot to follow the command.
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        self._cmd_path = torch.zeros(self.num_envs, device=self.device)
        self._prog_path = torch.zeros(self.num_envs, device=self.device)
        
        self._desired_hip_offset = torch.tensor([-self.cfg.desired_hip_offset, self.cfg.desired_hip_offset, -self.cfg.desired_hip_offset, self.cfg.desired_hip_offset], device=self.device)
        if self.cfg.delay:
            # Same convention as the navigation env: cfg.delay_length, lags uniform in [0, delay_length] control steps,
            # independent lag for proprio and for the height grid (separate sensors).
            L = int(self.cfg.delay_length)
            self._buffer = DelayBuffer(history_length=L, batch_size=self.num_envs, device=self.device)
            self._grid_buffer = DelayBuffer(history_length=L, batch_size=self.num_envs, device=self.device)
            set_buffer_lag(self._buffer, sample_lag(self.num_envs, L, self.device))
            set_buffer_lag(self._grid_buffer, sample_lag(self.num_envs, L, self.device))
        # Logging
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "track_lin_vel_xy_exp",
                "track_ang_vel_z_exp",
                "track_height",
                "lin_vel_z_l2",
                "ang_vel_xy_l2",
                "dof_torques_l2",
                "dof_acc_l2",
                "dof_energy_l2",
                "feet_air_time",
                "gait_phase",
                "swing_force",
                "swing_height",
                "long_air",
                "tripod",
                "stance_slip",
                "undesired_contacts",
                "flat_orientation_l2",
                "pitch_orientation_l1",
                "feet_to_hip",
                "feet_grounded_stop",
                "feet_vertical_surface",
                "heading_error",
                "progress",
                "action_rate_l2",
                "action_rate_2_l2",
                "def_foot_pos",
                "def_pos",
                "foot_clearance",
                "feet_slip",
                "ik_saturation",
                # "foot_swing_tracking",
            ]
        }
        # Get specific body indices
        self._base_id_sensor, _base_name = self._contact_sensor.find_bodies("base")
        self._feet_ids_sensor, _feet_name = self._contact_sensor.find_bodies(".*_foot")
        self._thigh_ids_sensor, _thigh_name = self._contact_sensor.find_bodies(".*_thigh")
        self._hip_ids_sensor, _hip_name = self._contact_sensor.find_bodies(".*_hip")
        self._calf_ids_sensor, _calf_name = self._contact_sensor.find_bodies(".*_calf")
        
        self._base_id, _ = self._robot.find_bodies("base")
        self._feet_ids, _ = self._robot.find_bodies(".*_foot")
        self._thigh_ids, _ = self._robot.find_bodies(".*_thigh")
        self._hip_ids, _ = self._robot.find_bodies(".*_hip")
        self._calf_ids, _ = self._robot.find_bodies(".*_calf")
        
        self._undesired_contact_body_ids_sensor = self._thigh_ids_sensor + self._hip_ids_sensor + self._base_id_sensor + self._calf_ids_sensor
        self._body_contact_info_teacher_sensor = self._base_id_sensor + self._thigh_ids_sensor + self._calf_ids_sensor
        self._finite_warn_counter = 0

        expected = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        assert [self._robot.body_names[i] for i in self._feet_ids] == expected
        assert [self._contact_sensor.body_names[i] for i in self._feet_ids_sensor] == expected

        # Total lidar outages at random moments of the episode (sim only). Optional cfg fields:
        #   lidar_blackout (bool, default True), blackout_fill_value (float, default 0.0), cell_dropout (bool, default True)
        self.blackout = None
        if isinstance(self.cfg, Go2LidarRoughEnvCfg) and getattr(self.cfg, "lidar_blackout", True):
            self.blackout = LidarBlackout(
                self.num_envs, self.max_episode_length, getattr(self.cfg, "blackout_fill_value", 0.0), self.device
            )
        
        
        # self._step_freq = torch.tensor(self.cfg.desired_step_freq, device=self.device)
        # self._duty_factor = torch.tensor(self.cfg.desired_duty_factor, device=self.device)
        # self._phase_offset = torch.tensor(self.cfg.desired_phase_offset, device=self.device).repeat(self.num_envs,1)
        # self._phase_signal = self._phase_offset.clone()
        # self._phase_signal = self._phase_signal % 1.0
        
    
    def build_col_to_subterrain(self):
        gen = self.scene.terrain.cfg.terrain_generator
        names = list(gen.sub_terrains.keys())
        props = torch.tensor([gen.sub_terrains[n].proportion for n in names])
        cum = torch.cumsum(props / props.sum(), 0)
        col_to_name = {}
        for col in range(gen.num_cols):
            idx = int((col / gen.num_cols + 0.001 < cum).nonzero()[0])
            col_to_name[col] = names[idx]
        return col_to_name
    
    def build_terrain_mask(self):
        for terrain_name in self.scene.terrain.cfg.terrain_generator.sub_terrains.keys():
            col_to_bool = torch.zeros(self.scene.terrain.cfg.terrain_generator.num_cols, dtype=torch.bool, device=self.scene.terrain.device)
            for col, name in self.build_col_to_subterrain().items():
                col_to_bool[col] = (name == terrain_name)
            # Index by terrain_types once — this never changes
            self._terrain_masks[terrain_name] = col_to_bool[self.scene.terrain.terrain_types]

    def _sanitize_tensor(self, tensor: torch.Tensor, name: str, clamp_abs: float | None = None) -> torch.Tensor:
        """Replace non-finite values and optionally clamp to avoid destabilizing PPO updates."""
        if not torch.isfinite(tensor).all():
            self._finite_warn_counter += 1
            # Print occasionally to avoid flooding logs while still surfacing instability.
            if self._finite_warn_counter <= 5 or self._finite_warn_counter % 500 == 0:
                print(f"[WARN] Non-finite values detected in {name}. Applying nan_to_num safeguard.")
            tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
        if clamp_abs is not None:
            tensor = torch.clamp(tensor, min=-clamp_abs, max=clamp_abs)
        return tensor

    def _setup_scene(self):
        if self.cfg.vis:
            self.env_markers = VisualizationMarkers(self.cfg.env_marker_cfg)
            self.vis_envs: torch.Tensor = torch.tensor([13])
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        if isinstance(self.cfg, Go2LidarRoughEnvCfg):
            # we add a height scanner for perceptive locomotion
            # Previous initialization path kept for reference:
            # self._height_scanner = RayCaster(self.cfg.height_scanner)
            self._height_scanner = self.cfg.height_scanner.class_type(self.cfg.height_scanner)
            # self._height_scanner_critic = RayCaster(self.cfg.height_scanner_critic)
            self.scene.sensors["height_scanner"] = self._height_scanner
            # self.scene.sensors["height_scanner_critic"] = self._height_scanner_critic

            # height grid (same class as the navigation env / robot) and sim-only cell dropout
            self.height_grid = HeightGrid(
                self.cfg.x_range, self.cfg.y_range, self.cfg.res, self.cfg.desired_base_height, self.device
            )
            self.dropout = CellDropout(
                self.height_grid, None, self.cfg.sigma, self.cfg.n_zeros, self.cfg.max_reset_zeros_freq, self.device
            )
            # lidar mounting error (rotations + 3D ray offset), identical to the navigation env
            self.lidar_noise = LidarMisalignment(self.num_envs, self.cfg.max_rot, self.cfg.max_offset, self.device)
            # self._rots = torch.tensor()
            

 
        self._subterrain_names = list(self.scene.terrain.cfg.terrain_generator.sub_terrains.keys())
        self._terrain_masks = {}
        self.build_terrain_mask()
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.command_manager.compute(dt=self.step_dt)
        self._previous_previous_actions = self._previous_actions.clone()
        self._previous_actions = self._actions.clone()
        self._actions = actions.clone()
        a = self._actions
        if self.cfg.filter_actions:
            a = self.cfg.filter_alpha * a + (1.0 - self.cfg.filter_alpha) * self._previous_actions
        self._previous_joint_targets = self._joint_targets.clone()
        if self.cfg.foot_action_space:
            self._foot_target = self.ik.foot_target(a, self._default_foot, self._action_scale)           # [N,4,3]
            q, self._ik_violation = self.ik.ik(self._foot_target, return_violation=True)                # [N,4,3], [N]
            self._joint_targets = self.ik.legs_to_joints(q)    
        else:
            self._joint_targets = self._action_scale * self._actions + self._robot.data.default_joint_pos
        # ---- gait clock (once per policy step, before rewards and observations) ---------------------
        cmd = self.command_manager.get_command("base_velocity")                     # [N,3]
        self._should_move_cur = torch.linalg.norm(cmd, dim=1) > 0.01                # x, y AND yaw

        # effective speed: yaw adds foot travel too (0.2 m ~ foot distance from the body centre)
        speed = torch.norm(cmd[:, :2], dim=1) + 0.2 * cmd[:, 2].abs()

        self._gait_freq_cur = (self.cfg.gait_freq_min + self.cfg.gait_freq_slope * speed).clamp(
            max=self.cfg.gait_freq_max
        )
        alpha = (speed / self.cfg.cmd_speed_max).clamp(0.0, 1.0)
        self._gait_duty_cur = self.cfg.gait_duty_max - alpha * (self.cfg.gait_duty_max - self.cfg.gait_duty_min)

        # integrate the phase: changing frequency only changes its speed, never makes it jump
        self._gait_phase = (self._gait_phase + self._gait_freq_cur * self.step_dt) % 1.0
        

    def _apply_action(self):
        
        self._robot.set_joint_position_target(self._joint_targets)
        # self._robot.set_joint_position_target(self.ik.foot_action_to_joint_targets(torch.zeros_like(self._default_foot, device=self.device), self._default_foot, self.action_scale))

    # ------------------------------------------------------------------ height sensor
    def _lidar_rays(self) -> torch.Tensor:
        """Clean ray hits in the lidar frame (policy convention). Computed once per step."""
        data = self._height_scanner.data
        return rays_in_lidar_frame(data.ray_hits_w, data.pos_w, data.quat_w)

    def is_on_terrain(self, terrain_names: list[str]) -> torch.Tensor:
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for name in terrain_names:
            mask |= self._terrain_masks[name]
        return mask
    
    def _foot_phases(self) -> torch.Tensor:                       # [N,4]
        return (self._gait_phase.unsqueeze(1) + self._foot_phase_offset) % 1.0

    def _desired_contact(self) -> torch.Tensor:                   # [N,4] bool, True = should be in stance
        des = self._foot_phases() < self._gait_duty_cur.unsqueeze(1)
        return torch.where(self._should_move_cur.unsqueeze(1), des, torch.ones_like(des))
    
    def _should_move(self):
        cmd = self.command_manager.get_command("base_velocity")
        return torch.linalg.norm(cmd, dim=1) > 0.01      # x, y AND yaw
    
    def _get_observations(self) -> dict:
        
        # Unified observation construction for all env variants.
        # Sensor model identical to the navigation env: misaligned rays -> grid (+z noise) -> sanitize -> delay.
        randomize = bool(self.cfg.randomize)
        rays_clean = self._lidar_rays()
        rays_actor = self.lidar_noise.apply(rays_clean) if (randomize and hasattr(self, "lidar_noise")) else rays_clean

        # critic: clean, privileged
        height_data, valid_critic = height_image(
            self.height_grid, rays_clean, self.dropout, noise=0.0, apply_dropout=False
        )
        # actor: noisy; partial cell dropout only when randomizing (as in the navigation env)
        height_data_actor, valid_actor = height_image(
            self.height_grid, rays_actor, self.dropout, noise=0.01 if randomize else 0.0,
            apply_dropout=randomize and getattr(self.cfg, "cell_dropout", True),
        )
        # total lidar outage: heights = preset value, valid = False, for the envs inside their blackout window
        if randomize and self.blackout is not None:
            height_data_actor, valid_actor, blackout_active = self.blackout.apply(
                height_data_actor, valid_actor, self.episode_length_buf
            )
            self.extras.setdefault("log", {})["Debug/lidar_blackout_frac"] = blackout_active.float().mean()

        height_data = self._sanitize_tensor(height_data, "height_data", clamp_abs=10.0)
        height_data_actor = self._sanitize_tensor(height_data_actor, "height_data_actor", clamp_abs=10.0)
        valid_critic = valid_critic.float()
        valid_actor = valid_actor.float()
        if self.cfg.vis:
            torch.set_printoptions(precision=2, linewidth=1000, sci_mode=False)
            print("height_data:\n", height_data[self.vis_envs] + self.cfg.desired_base_height)
            print("mean(height_data):\n", height_data[self.vis_envs].mean())
        actor_grid = torch.stack([height_data_actor, valid_actor], dim=1)     # (N, 2, x_cells, y_cells)
        critic_grid = torch.stack([height_data, valid_critic], dim=1)
        if self.cfg.foot_action_space:
            actor_proprio_noisy = build_proprio_foot(
                s = self.cfg.obs_scales,
                ang_vel=self._robot.data.root_ang_vel_b,
                gravity=self._robot.data.projected_gravity_b,
                joint_pos_rel=self._robot.data.joint_pos - self._robot.data.default_joint_pos,
                joint_vel=self._robot.data.joint_vel,
                ik=self.ik,
                default_joint_pos=self._robot.data.default_joint_pos,
                default_foot_pos=self._default_foot,
                noise_scale=float(randomize),
            )
        else:
            actor_proprio_noisy = build_proprio_joint(
                s = self.cfg.obs_scales,
                ang_vel=self._robot.data.root_ang_vel_b,
                gravity=self._robot.data.projected_gravity_b,
                joint_pos_rel=self._robot.data.joint_pos - self._robot.data.default_joint_pos,
                joint_vel=self._robot.data.joint_vel,
                noise_scale=float(randomize),
            )
        actor_proprio_noisy = self._sanitize_tensor(actor_proprio_noisy, "actor_proprio", clamp_abs=50.0)

        # sensor latency: proprio and height grid each go through their own delay buffer
        actor_proprio_delayed = actor_proprio_noisy
        if self.cfg.delay:
            actor_proprio_delayed = self._buffer.compute(actor_proprio_noisy)
            actor_grid = self._grid_buffer.compute(actor_grid)

        # command and last action are not delayed (same as the navigation env)
        actor_frame = build_loc_obs(
            s=self.cfg.obs_scales,
            proprio=actor_proprio_delayed,
            cmd_vel=self.command_manager.get_command("base_velocity"),
            last_actions=self._actions,
            device=self.device
        )
        actor_proprio = self.proprio_hist.push(actor_frame)  # [N, (H+1) * 45]
        # Critic (privileged) proprio observations — include privileged sensors like base linear velocity,
        # contact flags and other privileged terms useful for value estimation.
        
        if self.cfg.foot_action_space:
            critic_proprio = build_proprio_foot(
                s=self.cfg.obs_scales,
                ang_vel=self._robot.data.root_ang_vel_b,
                gravity=self._robot.data.projected_gravity_b,
                joint_pos_rel=self._robot.data.joint_pos - self._robot.data.default_joint_pos,
                joint_vel=self._robot.data.joint_vel,
                ik=self.ik,
                default_joint_pos=self._robot.data.default_joint_pos,
                default_foot_pos=self._default_foot,
                noise_scale=0.0,
            )
        else:
            critic_proprio = build_proprio_joint(
                s = self.cfg.obs_scales,
                ang_vel=self._robot.data.root_ang_vel_b,
                gravity=self._robot.data.projected_gravity_b,
                joint_pos_rel=self._robot.data.joint_pos - self._robot.data.default_joint_pos,
                joint_vel=self._robot.data.joint_vel,
                noise_scale=0.0,
                return_dict=False
            ) 
        critic_proprio = self._sanitize_tensor(critic_proprio, "critic_proprio", clamp_abs=100.0)
        
        critic_proprio = build_loc_obs(
            s=self.cfg.obs_scales,
            proprio=critic_proprio,
            cmd_vel=self.command_manager.get_command("base_velocity"),
            last_actions=self._actions,
            device=self.device
        )
        
        return {
            "actor_proprio": actor_proprio,
            "actor_grid": actor_grid,
            "critic_proprio": critic_proprio,
            "critic_grid": critic_grid,
        }

    def _get_rewards(self) -> torch.Tensor:
        reward, terrain_mask = self._get_rewards_common()
        if self.cfg.foot_action_space:
            
            return reward + self._get_rewards_foot(terrain_mask)
        else:
            return reward + self._get_rewards_joint(terrain_mask)
    
    def _get_rewards_joint(self, terrain_mask) -> torch.Tensor:
        
        # action rate
        action_rate = torch.sum(torch.square(self._actions - self._previous_actions), dim=1)
        
        # action rate, order 2:
        should_move = self._should_move_cur
        action_rate_2 = torch.sum(torch.square(self._actions - 2*self._previous_actions + self._previous_previous_actions), dim=1) 
        joint_deviation = torch.sum(torch.square(self._robot.data.joint_pos - self._robot.data.default_joint_pos), dim=1)
        def_pos = torch.where(should_move, joint_deviation, self.cfg.stand_still_scale * joint_deviation) * terrain_mask
        
        rewards = {
            "action_rate_l2": action_rate * self.cfg.joint_action_rate_reward_scale * self.step_dt,
            "action_rate_2_l2": action_rate_2 * self.cfg.joint_action_rate_2_reward_scale * self.step_dt,
            "def_pos" : def_pos * self.cfg.def_pos_reward_scale * self.step_dt,
        }
        
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        reward = self._sanitize_tensor(reward, "reward", clamp_abs=100.0)
        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward
    
    def _get_rewards_foot(self, terrain_mask) -> torch.Tensor:
        

        scale = self._action_scale                                              # [3] (m), tensor on device

        # action rate in METRES (a * scale), so the weight means the same thing for every axis
        d1 = (self._actions - self._previous_actions).view(-1, 4, 3) * scale
        action_rate = torch.sum(torch.square(d1), dim=(1, 2))
        d2 = (self._actions - 2 * self._previous_actions + self._previous_previous_actions).view(-1, 4, 3) * scale
        action_rate_2 = torch.sum(torch.square(d2), dim=(1, 2))

        # ---- NEW: IK saturation (commanded foot outside the reachable workspace / joint limits) -------------------
        ik_saturation = self._ik_violation                                                              # [N]
        q_legs = self.ik.joints_to_legs(self._robot.data.joint_pos)             # [N,4,3]
        foot_hip = self.ik.fk(q_legs)                                           # [N,4,3] measured foot, hip frame
        foot_rel = foot_hip - self._default_foot 
        should_move = self._should_move_cur
        # per-axis weights, e.g. (1.0, 2.0, 0.5): lateral stance width matters most, height is handled by track_height
        axis_w = torch.as_tensor(self.cfg.foot_dev_axis_weights, device=self.device, dtype=foot_rel.dtype)
        foot_dev = torch.sum(axis_w * torch.square(foot_rel), dim=(1, 2))
        def_foot_pos = torch.where(should_move, foot_dev, self.cfg.stand_still_scale * foot_dev) * terrain_mask
            

        
        rewards = {
            # --- changed (now in metres / foot space) ---
            "action_rate_l2": action_rate * self.cfg.foot_action_rate_reward_scale * self.step_dt,
            "action_rate_2_l2": action_rate_2 * self.cfg.foot_action_rate_2_reward_scale * self.step_dt,
            "def_foot_pos": def_foot_pos * self.cfg.def_foot_pos_reward_scale * self.step_dt,
            "ik_saturation": ik_saturation * self.cfg.ik_saturation_reward_scale * self.step_dt,
        }

        self.extras["log"]["Debug/ik_saturated_frac"] = (ik_saturation > 0).float().mean()
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        reward = self._sanitize_tensor(reward, "reward", clamp_abs=100.0)
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward
    
    def _get_rewards_common(self) -> tuple(torch.Tensor, torch.Tensor):
        
        if self.cfg.vis:
            self.env_markers.visualize(
                translations=self._robot.data.root_pos_w[self.vis_envs],
                orientations=self._robot.data.root_quat_w[self.vis_envs],
            )
        if not self.cfg.test:
            terrain_mask = (~self.is_on_terrain([
                "pyramid_stairs_25", "pyramid_stairs_inv_25", "pyramid_stairs_30", "pyramid_stairs_inv_30",
                "pyramid_stairs_35", "pyramid_stairs_inv_35", "pyramid_stairs_40", "pyramid_stairs_inv_40",
            ])).float()
        else:
            terrain_mask = True
            
         
        
        term = self.command_manager.get_term("base_velocity")
        cmd = self.command_manager.get_command("base_velocity")
        cmd_xy = cmd[:, :2]
        
        # ---- heading ----------------------------------------------------------------------------------------------
        heading_err = torch.abs(math_utils.wrap_to_pi(term.heading_target - self._robot.data.heading_w))
        cmd_full = torch.linalg.norm(cmd, dim=1)
        heading_rew = torch.exp(-torch.square(heading_err) / 0.25) * term.is_heading_env.float() * (cmd_full > 0.01).float()
        
        # ---- velocity tracking / progress (unchanged) ------------------------------------------------------------
        ref_yaw = torch.where(term.is_heading_env, term.heading_target, self._robot.data.heading_w)
        c, s = torch.cos(ref_yaw), torch.sin(ref_yaw)
        cmd_w = torch.stack(
            (c * cmd_xy[:, 0] - s * cmd_xy[:, 1],
            s * cmd_xy[:, 0] + c * cmd_xy[:, 1]),
            dim=1,
        )
        v_w = self._robot.data.root_lin_vel_w[:, :2]
        cmd_w_norm = torch.norm(cmd_w, dim=1)
        dir_w = cmd_w / cmd_w_norm.unsqueeze(1).clamp(min=1e-6)
        proj = (v_w * dir_w).sum(dim=1)
        proj_pos = torch.minimum(proj.clamp(min=0.0), cmd_w_norm)
        self._cmd_path += cmd_w_norm * self.step_dt
        self._prog_path += proj_pos * self.step_dt
        
        proj_clipped = torch.maximum(torch.minimum(proj, cmd_w_norm), -cmd_w_norm)
        progress = proj_clipped / cmd_w_norm.clamp(min=1e-6)
        progress = progress * (cmd_w_norm > 0.1).float()
        
        lin_vel_error = torch.sum((cmd_w - v_w) ** 2, dim=1)
        lin_vel_error_mapped = torch.exp(-lin_vel_error / 0.25)
        
        yaw_rate_error = torch.square(cmd[:, 2] - self._robot.data.root_ang_vel_b[:, 2])
        yaw_rate_error_mapped = torch.exp(-yaw_rate_error / 0.25)
        
        # ---- base height / stability (unchanged) -----------------------------------------------------------------
        rays_clean = self._lidar_rays()
        height_data_teacher, _ = height_image(
            self.height_grid, rays_clean, self.dropout, noise=0.0, apply_dropout=False
        )
        gx, gy = height_data_teacher.shape[-2:]
        cx, cy = gx // 2, gy // 2
        base_height = (
            height_data_teacher[:, cx-1:cx+2, cy-1:cy+2] + self.cfg.desired_base_height
        ).mean(dim=(1, 2))   # [300]
        
        height_error = torch.square(base_height - self._robot.data.root_state_w[:, 2])  # [300]
        height_error_mapped = torch.exp(-height_error / 0.001) * terrain_mask
        z_vel_error = torch.square(self._robot.data.root_lin_vel_b[:, 2])
        ang_vel_error = torch.sum(torch.square(self._robot.data.root_ang_vel_b[:, :2]), dim=1)
        
        # ---- joint-level regularisation (still relevant: the PD loop acts in joint space) ------------------------
        joint_torques = torch.sum(torch.square(self._robot.data.applied_torque), dim=1)
        joint_accel = torch.sum(torch.square(self._robot.data.joint_acc), dim=1)
        joint_energy = torch.sum(torch.abs(self._robot.data.applied_torque * self._robot.data.joint_vel), dim=1)
                
        
        # ---- contacts / feet ---------------------------------------------------------------------------------------
        first_contact = self._contact_sensor.compute_first_contact(self.step_dt)[:, self._feet_ids_sensor]
        last_air_time = self._contact_sensor.data.last_air_time[:, self._feet_ids_sensor]
        air_time = torch.sum(
            (last_air_time.clamp(max=0.4) - 0.2).clamp(min=0.0) * first_contact, dim=1
        ) * (torch.norm(cmd_xy, dim=1) > 0.1)
        
        
        should_move = self._should_move_cur
        
        foot_contact = torch.norm(self._contact_sensor.data.net_forces_w[:, self._feet_ids_sensor], dim=-1) > 1.0
        # ---- phase-clock leg shaping ------------------------------------------------
        des_stance = self._desired_contact()                  # [N,4] bool
        feet_speed_xy = torch.norm(self._robot.data.body_lin_vel_w[:, self._feet_ids, :2], dim=-1)    # [N,4]
        
        # (a) each foot's contact state matches the clock (the main anti-tripod term)
        gait = (foot_contact == des_stance).float().mean(dim=1)  # [N], 1 = perfect
        
        # (d) never leave a foot parked in the air (applies when standing too)
        cur_air = self._contact_sensor.data.current_air_time[:, self._feet_ids_sensor]
        long_air = torch.sum((cur_air - self.cfg.max_air_time).clamp(min=0.0), dim=1)
        # (e) tripod: three or more feet airborne
        tripod = ((~foot_contact).sum(dim=1) == 3).float()
        # (f) stance feet planted: slip penalty weighted by *desired* stance as well
        stance_slip = torch.sum(des_stance.float() * feet_speed_xy, dim=1) * should_move
        
        all_feet_grounded = foot_contact.all(dim=1).float()
        feet_ground_stop = all_feet_grounded * (~should_move).float() * terrain_mask
                                                           # [N]
        # ---- orientation / contacts (unchanged) ------------------------------------------------------------------
        flat_l2 = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)
        flat_terrain_l2 = terrain_mask * flat_l2
        
        pitch_l1 = self._robot.data.projected_gravity_b[:, 0]
        pitch_terrain_l1 = (pitch_l1.abs() - 0.05).clamp(min=0.0) * terrain_mask
        
        is_contact = (
            torch.max(torch.norm(self._contact_sensor.data.net_forces_w_history[:, :, self._undesired_contact_body_ids_sensor], dim=-1), dim=1)[0] > 1.0
        )
        contacts = torch.sum(is_contact, dim=1)
        

        forces_z = torch.abs(self._contact_sensor.data.net_forces_w[:, self._feet_ids_sensor, 2])
        forces_xy = torch.linalg.norm(self._contact_sensor.data.net_forces_w[:, self._feet_ids_sensor, :2], dim=2)
        feet_vertical_surface_contacts = torch.any(forces_xy > 4 * forces_z, dim=1).float()
        feet_vertical_surface_contacts *= torch.clamp(-self._robot.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
        
        # ---- feet to hip distance (kept: gravity-aligned yaw frame, complements the body-frame foot deviation) -------
        ROT_W2H = math_utils.matrix_from_quat(math_utils.yaw_quat(self._robot.data.root_quat_w))
        feet_to_base_w = self._robot.data.body_pos_w[:, self._feet_ids, :3] - self._robot.data.root_state_w[:, :3].unsqueeze(1)
        feet_to_base_h = torch.matmul(ROT_W2H.transpose(1, 2), feet_to_base_w.transpose(1, 2))
        hip_to_base_w = self._robot.data.body_pos_w[:, self._hip_ids, :3] - self._robot.data.root_state_w[:, :3].unsqueeze(1)
        hip_to_base_h = torch.matmul(ROT_W2H.transpose(1, 2), hip_to_base_w.transpose(1, 2))
        
        desired_hip_offset = self._desired_hip_offset
        feet_to_hip_distance_x = torch.square(feet_to_base_h[:, 0] - hip_to_base_h[:, 0])
        feet_to_hip_distance_y = torch.square(feet_to_base_h[:, 1] + desired_hip_offset.unsqueeze(0) - hip_to_base_h[:, 1])
        feet_to_hip_distance = -torch.mean(torch.sqrt(feet_to_hip_distance_x + feet_to_hip_distance_y), dim=1)
        feet_to_hip_distance = feet_to_hip_distance * torch.where(
            should_move, torch.ones_like(feet_to_hip_distance), torch.full_like(feet_to_hip_distance, 3.0)
        )
        
        
        rewards = {
            # --- unchanged ---
            "track_lin_vel_xy_exp": lin_vel_error_mapped * self.cfg.lin_vel_reward_scale * self.step_dt,
            "track_ang_vel_z_exp": yaw_rate_error_mapped * self.cfg.yaw_rate_reward_scale * self.step_dt,
            "track_height": height_error_mapped * self.cfg.height_reward_scale * self.step_dt,
            "lin_vel_z_l2": z_vel_error * self.cfg.z_vel_reward_scale * self.step_dt,
            "ang_vel_xy_l2": ang_vel_error * self.cfg.ang_vel_reward_scale * self.step_dt,
            "dof_torques_l2": joint_torques * self.cfg.joint_torque_reward_scale * self.step_dt,
            "dof_acc_l2": joint_accel * self.cfg.joint_accel_reward_scale * self.step_dt,
            "dof_energy_l2": joint_energy * self.cfg.joint_energy_reward_scale * self.step_dt,
            "feet_air_time": air_time * self.cfg.feet_air_time_reward_scale * self.step_dt,
            "gait_phase":    gait   * self.cfg.gait_phase_reward_scale   * self.step_dt,   # +1.0
            "long_air":      long_air     * self.cfg.long_air_reward_scale     * self.step_dt,   # -5
            "tripod":        tripod       * self.cfg.tripod_reward_scale       * self.step_dt,   # -1.0
            "stance_slip":   stance_slip  * self.cfg.stance_slip_reward_scale  * self.step_dt,   # -0.1
            "undesired_contacts": contacts * self.cfg.undesired_contact_reward_scale * self.step_dt,
            "flat_orientation_l2": flat_terrain_l2 * self.cfg.flat_orientation_reward_scale * self.step_dt,
            "pitch_orientation_l1": pitch_terrain_l1 * self.cfg.pitch_orientation_reward_scale * self.step_dt,
            "feet_to_hip": feet_to_hip_distance * self.cfg.feet_to_hip_reward_scale * self.step_dt,
            "feet_grounded_stop": feet_ground_stop * self.cfg.feet_grounded_scale * self.step_dt,
            "feet_vertical_surface": feet_vertical_surface_contacts * self.cfg.feet_vertical_surface_contacts_reward_scale * self.step_dt,
            "heading_error": heading_rew * self.cfg.heading_rew_reward_scale * self.step_dt,
            "progress": progress * self.cfg.progress_reward_scale * self.step_dt,
        }
        cmd_norm = torch.linalg.norm(cmd, dim=1)
        standing = cmd_norm < 0.01
        self.extras["log"]["Debug/heading_err_standing"] = heading_err[standing].mean()
        self.extras["log"]["Debug/gait_rew_standing"] = gait[standing].mean()
        # diagnostics for the new action space
        a_abs = self._actions.view(-1, 4, 3).abs().mean(dim=(0, 1))
        self.extras["log"]["Debug/mean_abs_action_x"] = a_abs[0]
        self.extras["log"]["Debug/mean_abs_action_y"] = a_abs[1]
        self.extras["log"]["Debug/mean_abs_action_z"] = a_abs[2]
        self.extras["log"]["Debug/foot_contact_frac_FL_FR_RL_RR"] = foot_contact.float().mean(0)  # log each element separately
        self.extras["log"]["Debug/gait_match"] = gait.mean()
        self.extras["log"]["Debug/long_air_frac"] = (long_air > 0).float().mean()
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        reward = self._sanitize_tensor(reward, "reward", clamp_abs=100.0)
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward, terrain_mask


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        died_base = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self._base_id_sensor], dim=-1), dim=1)[0] > 1.0, dim=1)
        died_hips = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self._hip_ids_sensor], dim=-1), dim=1)[0] > 1.0, dim=1) 
        died = torch.logical_or(died_base, died_hips)
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        
        reset_env_ids: torch.Tensor = self._robot._ALL_INDICES if env_ids is None else env_ids
        if reset_env_ids.numel() == self.num_envs:
            reset_env_ids = self._robot._ALL_INDICES
        
        # curriculum
        self.curriculum_manager.compute(env_ids=reset_env_ids)
        self._cmd_path[reset_env_ids] = 0.0
        self._prog_path[reset_env_ids] = 0.0
        
        super()._reset_idx(reset_env_ids)
        if reset_env_ids.numel() == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
            
        self._actions[reset_env_ids] = 0.0
        self._previous_actions[reset_env_ids] = 0.0
        self._previous_previous_actions[reset_env_ids] = 0.0
        
        self._joint_targets[reset_env_ids] = 0.0
        self._previous_joint_targets[reset_env_ids] = 0.0
        
        # --- foot-space action state ---
        if self.cfg.foot_action_space:
            self._foot_target[env_ids] = self._default_foot[env_ids]      # swing-tracking term is 0 on the first step
            self._ik_violation[env_ids] = 0.0
        
        self._gait_phase[env_ids] = torch.rand(len(reset_env_ids), device=self.device)
        self._should_move_cur[env_ids] = False

        # Sample new commands
        self.command_manager.reset(reset_env_ids)
        term = self.command_manager.get_term("base_velocity")
        upper = 10.0
        min_sample_range = 2.0
        lower = torch.empty(len(reset_env_ids), device=self.device).uniform_(min_sample_range, upper)  # one lower bound per env
        # time_left_i ~ U(lower_i, upper)
        term.time_left[env_ids] = lower + (upper - lower) * torch.rand(len(reset_env_ids), device=self.device)
        if hasattr(self, "lidar_noise"):
            self.lidar_noise.resample(reset_env_ids)
        if self.blackout is not None:
            self.blackout.resample(reset_env_ids)

        if self.cfg.delay:
            L = int(self.cfg.delay_length)
            n = reset_env_ids.numel()
            self._buffer.reset(reset_env_ids)
            set_buffer_lag(self._buffer, sample_lag(n, L, self.device), batch_ids=reset_env_ids)
            self._grid_buffer.reset(reset_env_ids)
            set_buffer_lag(self._grid_buffer, sample_lag(n, L, self.device), batch_ids=reset_env_ids)

        # reset phase
        # self._phase_signal[env_ids] = self._phase_offset[env_ids].clone()
        # self._phase_signal[env_ids] = self._phase_signal[env_ids]  % 1.0
        
        # Reset buffers
        self.proprio_hist.reset(reset_env_ids)
        
        # Logging
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][reset_env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][reset_env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()
        extras["Curriculum/terrain_level"] = self.scene.terrain.terrain_levels.float().mean()
        extras["Episode_Termination/base_contact"] = torch.count_nonzero(self.reset_terminated[reset_env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[reset_env_ids]).item()
        self.extras["log"].update(extras)
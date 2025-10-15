# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin
from isaacgym import gymapi, gymutil, gymtorch  # ✅ Import core Isaac Gym modules first

# Only now it is safe to import torch and torch_utils
import torch
from torch import Tensor
from torch.xpu import device
from isaacgym.torch_utils import *  # torch_utils uses torch, so keep it after core gym imports

from legged_gym import LEGGED_GYM_ROOT_DIR, envs
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.kinematics import Stoch3Kinematics
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float, get_scale_shift
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg

from typing import Tuple, Dict
from time import time
from warnings import WarningMessage
import numpy as np
import os


class LeggedRobot(BaseTask):
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initializes pytorch buffers used during training
        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False

        self.link_parameters = [0.080, 0.213, 0.213]
        self.torso_dims = [0.376, 0.093, 0.0]
        self.go1_kinematics = Stoch3Kinematics(link_parameters=self.link_parameters,
                                               torso_dims=self.torso_dims)

        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self._prepare_adapt_reward_function()
        self.init_done = True

    def make_dict(self, tensor, order=['FL', 'FR', 'BL', 'BR']):
        tensor_dict = dict()
        for i in range(len(order)):
            tensor_dict[order[i]] = tensor[:, 3 * i:3 * (i + 1)]
        return tensor_dict

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()
        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        delta_actions = torch.tensor([0.2, 0.0, 0.0, -0.2, 0.0, 0.0,
                                      0.2, 0.0, 0.0, -0.2, 0.0, 0.0], dtype=torch.float, device=self.device)
        self.actions += delta_actions * 1.0

        self.obs_hist_buf = self.obs_hist_buf[:, self.num_obs:]
        self.obs_hist_buf = torch.cat((self.obs_hist_buf, self.obs_buf), dim=-1)
        self.prev_foot_velocities = self.foot_velocities

        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)

        # step physics and render each frame
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)

        self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        self.adapt_obs_hist_buf = self.adapt_obs_hist_buf[:, self.num_adapt_obs:]
        self.adapt_obs_hist_buf = torch.cat((self.adapt_obs_hist_buf,
                                         self.adapt_obs_buf), dim=-1)


        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)

        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)

        return (self.obs_buf, self.obs_hist_buf, self.adapt_obs_buf, self.adapt_obs_hist_buf,
                self.privileged_obs_buf, self.rew_buf, self.adapt_rew_buf, self.reset_buf, self.extras)

    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        # self.gym.refresh_force_sensor_tensor(self.sim)

        if self.cfg.env.predict_com and self.cfg.env.predict_mass:
            self.update_com_displacements()

        self.episode_length_buf += 1
        self.disturbance_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[self.robot_indices, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat,
                                                   self.root_states[self.robot_indices, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat,
                                                   self.root_states[self.robot_indices, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        if not self.cfg.env.add_balls:
            self.foot_positions[:] = self.rigid_body_state.view(self.num_envs, self.num_bodies,
                                                                13)[:, self.feet_indices, 0:3]
            self.foot_velocities[:] = self.rigid_body_state.view(self.num_envs, self.num_bodies,
                                                                 13)[:, self.feet_indices, 7:10]
        else:
            self.foot_positions[:] = self.rigid_body_state.view(self.num_envs, self.num_bodies + self.num_balls,
                                                                13)[:, self.feet_indices, 0:3]
            self.foot_velocities[:] = self.rigid_body_state.view(self.num_envs, self.num_bodies + self.num_balls,
                                                                 13)[:, self.feet_indices, 7:10]

        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        self.compute_adapt_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.compute_observations()
        # in some cases a simulation step might be required to refresh some obs (for example body positions)

        if not self.cfg.env.add_disturbance:
            self.disturbance[:, :, :] = 0.0

        self.slast_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_last_joint_pos_target[:] = self.last_joint_pos_target[:]
        self.last_joint_pos_target[:] = self.joint_pos_target[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[self.robot_indices, 7:13]
        self.prev_base_lin_vel[:] = self.base_lin_vel[:]

        # print(torch.mean(torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1),dim=-1))

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def check_termination(self):
        """ Check if environments need to be reset
        """
        roll, pitch, yaw = get_euler_xyz(self.base_quat)
        roll[roll > np.pi] = 2 * np.pi - roll[roll > np.pi]
        pitch[pitch > np.pi] = 2 * np.pi - pitch[pitch > np.pi]
        roll_indices = torch.abs(roll) > (0.40 * np.pi)
        pitch_indices = torch.abs(pitch) > (0.40 * np.pi)
        base_height = self._get_base_heights()
        height_indices = base_height < -0.5
        vel_indices = torch.abs(self.base_lin_vel[:, 2]) > 2.0
        contact_indices = torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.0
        self.reset_buf = torch.any(contact_indices, dim=1)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length  # no terminal reward for time-outs
        min_time_buf = self.episode_length_buf > 100
        self.reset_buf |= self.time_out_buf
        self.reset_buf |= height_indices
        self.reset_buf |= vel_indices
        # self.reset_buf |= roll_indices
        # self.reset_buf |= pitch_indices
        # self.reset_buf &= min_time_buf

    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers
        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return

        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
            self.disturbance[env_ids, :, :] = 0.0
            self.disturbance_in_progress[env_ids] = False

        if self.cfg.env.add_disturbance:
            self._update_disturbance_curriculum(env_ids)

        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length == 0):
            self.update_command_curriculum(env_ids)

        self._resample_commands(env_ids)
        self._randomize_dof_props(env_ids, self.cfg)
        self.refresh_actor_rigid_shape_props(env_ids, self.cfg)

        if self.cfg.env.train_for_loads:
            if self.cfg.env.add_balls:
                self._randomize_ball_props(env_ids, self.cfg, reset=True)
                self.refresh_ball_props(env_ids, self.cfg)
            else:
                self._randomize_rigid_body_props(env_ids, self.cfg, reset=True)
                self.refresh_rigid_body_props(env_ids, self.cfg)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        # reset buffers
        self.slast_actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.disturbance_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(
                self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.

        # fill extras
        self.extras["adapt_episode"] = {}
        for key in self.adapt_episode_sums.keys():
            self.extras["adapt_episode"]['rew_' + key] = torch.mean(
                self.adapt_episode_sums[key][env_ids]) / self.max_episode_length_s
            self.adapt_episode_sums[key][env_ids] = 0.

        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        self.extras["episode"]["mass_level"] = torch.mean(self.mass_levels.float())
        self.extras["episode"]["disturbance_level"] = torch.mean(self.disturbance_levels.float())

        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards_policy.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)

        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_adapt_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.adapt_rew_buf[:] = 0.
        for i in range(len(self.adapt_reward_functions)):
            name = self.adapt_reward_names[i]
            rew = self.adapt_reward_functions[i]() * self.adapt_reward_scales[name]
            self.adapt_rew_buf += rew
            self.adapt_episode_sums[name] += rew
        if self.cfg.rewards_adap_policy.only_positive_rewards:
            self.adapt_rew_buf[:] = torch.clip(self.adapt_rew_buf[:], min=0.)

        # add termination reward after clipping
        if "termination" in self.adapt_reward_scales:
            rew = self._reward_termination() * self.adapt_reward_scales["termination"]
            self.adapt_rew_buf += rew
            self.adapt_episode_sums["termination"] += rew

    def compute_observations(self):
        """ Computes observations """
        com_scale, com_shift = 1.0, 0.0
        contact_forces_scale, contact_forces_shift = get_scale_shift(self.cfg.normalization.contact_force_range)
        grfs = self.contact_forces[:, self.feet_indices, :].view(self.num_envs, -1)
        # grf_actual_obs = (grfs - contact_forces_shift) * contact_forces_scale

        grf_dict = self.make_dict(grfs)
        q_dict = self.make_dict(self.dof_pos)
        # tau_est_dict = self.go1_kinematics.getTorques(q_dict, grf_dict)
        tau_noise = torch.rand(self.num_envs, 12, dtype=torch.float, device=self.device,
                               requires_grad=False) * 0.05
        grf_est_dict = self.go1_kinematics.getForces(q_dict, self.make_dict(self.torques + tau_noise * self.torques))
        grf_est = - torch.cat([grf_est_dict[key] for key in ["FL", "FR", "BL", "BR"]], dim=-1).to(self.device).float()

        # print('------------------------------------------')
        # print('GRFs actual: ', grf_dict)
        # print('GRFS estimated: ',  grf_est_dict)

        grf_estimated_obs = (grf_est - contact_forces_shift) * contact_forces_scale
        self.obs_buf = torch.cat((self.base_ang_vel * self.obs_scales.ang_vel,
                                  self.projected_gravity,
                                  (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                  self.dof_vel * self.obs_scales.dof_vel,
                                  self.commands[:, :3] * self.commands_scale,
                                  self.actions
                                  ), dim=-1)

        self.adapt_obs_buf = torch.empty((self.num_envs, 0), device=self.device)
        if self.cfg.env.observe_joint_pos:
            self.adapt_obs_buf = self.dof_pos.clone() * self.obs_scales.dof_vel

        if self.cfg.env.observe_joint_vel:
            self.adapt_obs_buf = torch.cat((self.adapt_obs_buf,
                                            self.dof_vel * self.obs_scales.dof_vel), dim=-1)
        if self.cfg.env.all_foot_forces:
            self.adapt_obs_buf = torch.cat((self.adapt_obs_buf,
                                            grf_estimated_obs), dim=-1)
        if self.cfg.env.only_z_foot_forces:
            self.adapt_obs_buf = torch.cat((self.adapt_obs_buf,
                                            grf_estimated_obs[:, [2, 5, 8, 11]]), dim=-1)
        if self.cfg.env.observe_commands:
            self.adapt_obs_buf = torch.cat((self.adapt_obs_buf,
                                            self.commands[:, :3] * self.commands_scale), dim=-1)
        if self.cfg.env.observe_prev_action:
            self.adapt_obs_buf = torch.cat((self.adapt_obs_buf,
                                            self.actions), dim=-1)

        # add perceptive inputs if not blind
        heights = torch.clip(self.root_states[self.robot_indices, 2].unsqueeze(1) - 0.5 - self.measured_heights,
                             -1, 1.) * self.obs_scales.height_measurements

        if self.cfg.env.train_for_loads and self.cfg.env.add_balls:
            payload_scale, payload_shift = get_scale_shift([1.0, 0.0])
        else:
            payload_scale, payload_shift = 1.0, 0.0

        self.privileged_obs_buf = torch.cat((self.obs_buf,
                                             self.base_lin_vel * self.obs_scales.lin_vel), dim=-1)

        if self.cfg.env.predict_base_height:
            base_height = self._get_base_heights()
            self.privileged_obs_buf = torch.cat((self.privileged_obs_buf,
                                                 base_height.unsqueeze(1)), dim=-1)

        if self.cfg.env.predict_mass:
            self.privileged_obs_buf = torch.cat((self.privileged_obs_buf,
                                                 payload_scale * (self.default_body_mass +
                                                                  self.payloads.view(self.num_envs, -1) +
                                                                  self.total_payload.view(self.num_envs,
                                                                                          -1) - payload_shift)),
                                                dim=-1)
        if self.cfg.env.predict_com:
            self.privileged_obs_buf = torch.cat((self.privileged_obs_buf,
                                                 com_scale * (self.com_displacements - com_shift)), dim=-1)
        if self.cfg.env.priv_obs_all_contact_forces:
            self.privileged_obs_buf = torch.cat((self.privileged_obs_buf,
                                                 (self.contact_forces[:, :, :].view(self.num_envs,
                                                                                    -1) - contact_forces_shift) * contact_forces_scale,
                                                 ), dim=-1)

        if self.cfg.env.priv_obs_just_foot_forces:
            self.privileged_obs_buf = torch.cat((self.privileged_obs_buf,
                                                 (self.contact_forces[:, self.feet_indices, :].view(self.num_envs,
                                                                                                    -1) - contact_forces_shift) * contact_forces_scale,
                                                 ), dim=-1)

        self.privileged_obs_buf = torch.cat((self.privileged_obs_buf, self.disturbance[:, 0, :],
                                             heights), dim=-1)

        # add noise if needed
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

        if torch.any(torch.isnan(self.obs_buf)):
            print('Nan in observation')

    def create_sim(self):
        """ Creates simulation, terrain and environments
        """
        self.up_axis_idx = 2  # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine,
                                       self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type == 'plane':
            self._create_ground_plane()
        elif mesh_type == 'heightfield':
            self._create_heightfield()
        elif mesh_type == 'trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    #  ------------- Callbacks --------------
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment
        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id
        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        for s in range(len(props)):
            props[s].friction = self.friction_coeffs[env_id, 0]
        return props

    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF
        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id
        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id == 0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device,
                                              requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards_policy.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards_policy.soft_dof_pos_limit
        return props

    def _randomize_ball_props(self, env_ids, cfg, reset=False):
        for env_id in env_ids:
            if reset:
                mass = np.random.uniform() * 1.0 # 0.5
            else:
                min, max = 0.5, 2.0  # 2.5  # 3.0
                mass = np.random.uniform() * (max - min) + min
            self.ball_masses[env_id, :] = mass

    def refresh_ball_props(self, env_ids, cfg):
        for env_id in env_ids:
            env_handle = self.envs[env_id]
            for i in range(self.num_balls):
                ball_handle = self.ball_handles[self.num_balls * env_id + i]
                ball_props = self.gym.get_actor_rigid_body_properties(env_handle, ball_handle)
                ball_props[0].mass = self.ball_masses[env_id, i]
                self.gym.set_actor_rigid_body_properties(env_handle, ball_handle, ball_props,
                                                         recomputeInertia=True)

    def sample_payload_mass(self):
        # Define the probabilities for each range
        group_probs = torch.tensor([0.1, 0.1, 0.80], device=self.device)

        # Define the means and standard deviations for the groups
        means = torch.tensor([2.0, 6.0, 10.0], device=self.device)  # Approximate centers of [0, 4], [4, 8], [8, 12]
        std_devs = torch.tensor([1.0, 1.0, 1.0], device=self.device)  # Standard deviations for each group

        # Sample group indices based on the probabilities
        group_indices = torch.multinomial(group_probs, self.num_envs, replacement=True)

        # Sample from the Gaussian distribution for each group
        self.payloads = torch.normal(means[group_indices], std_devs[group_indices])
        self.payloads = torch.clamp(self.payloads, min=0.0, max=12.0)
        self.payloads = torch.reshape(self.payloads, shape=(-1, 1))


    def _randomize_rigid_body_props(self, env_ids, cfg, reset=False):
        if cfg.domain_rand.randomize_base_mass:
            self.payloads = torch_rand_float(self.cfg.domain_rand.added_mass_range[0],
                                             self.cfg.domain_rand.added_mass_range[1],
                                             (self.num_envs, 1), device=self.device)
            self.sample_payload_mass()

        if cfg.env.train_for_loads:
            self._update_weight_curriculum(env_ids, reset)

        if cfg.domain_rand.randomize_com_displacement:
            if reset:
                min_com_displacement, max_com_displacement = cfg.domain_rand.com_displacement_range
            else:
                min_com_displacement, max_com_displacement = -0.1, 0.1
            self.com_displacements[env_ids, :] = torch.rand(len(env_ids), 3, dtype=torch.float, device=self.device,
                                                            requires_grad=False) * (
                                                         max_com_displacement - min_com_displacement) + min_com_displacement
        if cfg.domain_rand.randomize_friction:
            min_friction, max_friction = cfg.domain_rand.friction_range
            self.friction_coeffs[env_ids, :] = torch.rand(len(env_ids), 1, dtype=torch.float, device=self.device,
                                                          requires_grad=False) * (
                                                       max_friction - min_friction) + min_friction

    def _randomize_dof_props(self, env_ids, cfg):
        if cfg.domain_rand.randomize_motor_strength:
            min_strength, max_strength = cfg.domain_rand.motor_strength_range
            self.motor_strengths[env_ids, :] = torch.rand(len(env_ids), dtype=torch.float, device=self.device,
                                                          requires_grad=False).unsqueeze(1) * (
                                                       max_strength - min_strength) + min_strength
        if cfg.domain_rand.randomize_Kp_factor:
            min_Kp_factor, max_Kp_factor = cfg.domain_rand.Kp_factor_range
            self.Kp_factors[env_ids, :] = torch.rand(len(env_ids), dtype=torch.float, device=self.device,
                                                     requires_grad=False).unsqueeze(1) * (
                                                  max_Kp_factor - min_Kp_factor) + min_Kp_factor
        if cfg.domain_rand.randomize_Kd_factor:
            min_Kd_factor, max_Kd_factor = cfg.domain_rand.Kd_factor_range
            self.Kd_factors[env_ids, :] = torch.rand(len(env_ids), dtype=torch.float, device=self.device,
                                                     requires_grad=False).unsqueeze(1) * (
                                                  max_Kd_factor - min_Kd_factor) + min_Kd_factor

    def refresh_actor_rigid_shape_props(self, env_ids, cfg):
        for env_id in env_ids:
            rigid_shape_props = self.gym.get_actor_rigid_shape_properties(self.envs[env_id], 0)

            for i in range(self.num_dof):
                rigid_shape_props[i].friction = self.friction_coeffs[env_id, 0]
                # rigid_shape_props[i].restitution = self.restitutions[env_id, 0]

            self.gym.set_actor_rigid_shape_properties(self.envs[env_id], 0, rigid_shape_props)

    def update_com_displacements(self):
        base_pos = self.root_states[self.robot_indices, :3]
        com_displacements = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device,
                                        requires_grad=False)
        self.total_payload = torch.zeros(self.num_envs, dtype=torch.float, device=self.device,
                                         requires_grad=False)
        for i in range(self.num_balls):
            ball_pos = self.root_states[self.robot_indices + i, :3]
            relative_ball_pos = ball_pos - base_pos
            ball_masses = self.ball_masses[:, i]
            com_displacements += relative_ball_pos * ball_masses.unsqueeze(1) * (
                    torch.abs(relative_ball_pos[:, 2].unsqueeze(1)) < 0.2)
            self.total_payload += ball_masses * (torch.abs(relative_ball_pos[:, 2]) < 0.2)

        com_displacements /= (self.total_payload.unsqueeze(1) + self.default_body_mass)
        self.com_displacements[:] = com_displacements[:]

    def refresh_rigid_body_props(self, env_ids, cfg):
        for env_id in env_ids:
            props = self.gym.get_actor_rigid_body_properties(self.envs[env_id],
                                                             self.actor_handles[env_id])
            # props[0].flags = False
            props[0].mass = self.default_body_mass + self.payloads[env_id]
            # print(self.default_body_mass + self.payloads[env_id])
            props[0].com = gymapi.Vec3(self.com_displacements[env_id, 0], self.com_displacements[env_id, 1],
                                       self.com_displacements[env_id, 2])
            # props[0].filter = 0
            self.gym.set_actor_rigid_body_properties(self.envs[env_id], self.actor_handles[env_id],
                                                     props, recomputeInertia=True)


    def _process_rigid_body_props(self, props, env_id):
        self.default_body_mass = props[0].mass
        props[0].mass = self.default_body_mass + self.payloads[env_id]
        props[0].com = gymapi.Vec3(self.com_displacements[env_id, 0], self.com_displacements[env_id, 1],
                                   self.com_displacements[env_id, 2])
        return props

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        sample_interval = int(self.cfg.commands.resampling_time / self.dt)
        env_ids = (self.episode_length_buf % sample_interval == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)

        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.5 * wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()
        if self.cfg.domain_rand.disturbance and (
                self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
            self._disturbance_robots()

        # randomize dof properties
        rand_interval = int(self.cfg.domain_rand.rand_interval_s / self.dt)
        rand_env_ids = (self.episode_length_buf % rand_interval == 0).nonzero(as_tuple=False).flatten()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        common_indices = torch.isin(rand_env_ids, env_ids)
        rand_env_ids = rand_env_ids[~common_indices]
        # intersection = rand_env_ids[torch.isin(rand_env_ids, env_ids)]

        self._randomize_dof_props(rand_env_ids, self.cfg)
        self.refresh_actor_rigid_shape_props(rand_env_ids, self.cfg)

        if self.cfg.env.train_for_loads:
            if self.cfg.env.add_balls:
                self._randomize_ball_props(rand_env_ids, self.cfg, reset=False)
                self.refresh_ball_props(rand_env_ids, self.cfg)
            else:
                self._randomize_rigid_body_props(rand_env_ids, self.cfg, reset=False)
                self.refresh_rigid_body_props(rand_env_ids, self.cfg)

        if self.cfg.env.add_disturbance:
            disturbance_interval = int(self.cfg.domain_rand.disturbance_interval / self.dt)
            no_disturbance_env_ids = (self.disturbance_in_progress == False).nonzero(as_tuple=False).flatten()
            self.disturbance[no_disturbance_env_ids, :, :] = 0.0
            disturbance_env_ids = ((self.episode_length_buf+1) % disturbance_interval == 0 &
                                   (self.disturbance_in_progress == False)).nonzero(as_tuple=False).flatten()
            self._update_disturbance_curriculum(disturbance_env_ids)
            self._disturbance_robots()
            disturbance_duration = int(self.cfg.domain_rand.disturbance_duration / self.dt)
            self.disturbance_in_progress &= (self.disturbance_length_buf < disturbance_duration) # & (self.disturbance_length_buf > 0)
            self.disturbance_length_buf[self.disturbance_length_buf > disturbance_duration] = 0
            self.disturbance_length_buf[self.disturbance_in_progress == False] = 0

    def _resample_commands(self, env_ids):
        """ Randomly select commands of some environments
        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0],
                                                     self.command_ranges["lin_vel_x"][1], (len(env_ids), 1),
                                                     device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0],
                                                     self.command_ranges["lin_vel_y"][1], (len(env_ids), 1),
                                                     device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0],
                                                         self.command_ranges["heading"][1], (len(env_ids), 1),
                                                         device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0],
                                                         self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1),
                                                         device=self.device).squeeze(1)

        # set small commands to zero
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller,
            or directly as scaled torques. [NOTE]: torques must have the same dimension as the
            number of DOFs, even if some DOFs are not actuated.
        Args:
            actions (torch.Tensor): Actions
        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        # pd controller
        actions_scaled = actions * self.cfg.control.action_scale
        self.joint_pos_target = self.default_dof_pos + actions_scaled
        control_type = self.cfg.control.control_type
        if control_type == "P":
            torques = self.p_gains * (
                        actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains * self.dof_vel  ## !!check the action later. Might be incorrect!!
        elif control_type == "V":
            torques = self.p_gains * (actions_scaled - self.dof_vel) - self.d_gains * (
                        self.dof_vel - self.last_dof_vel) / self.sim_params.dt
        elif control_type == "T":
            torques = actions_scaled
        elif control_type == "actuator_net":
            self.joint_pos_err = self.dof_pos - self.joint_pos_target
            self.joint_vel = self.dof_vel
            torques = self.actuator_network(self.joint_pos_err, self.joint_pos_err_last, self.joint_pos_err_last_last,
                                            self.joint_vel, self.joint_vel_last, self.joint_vel_last_last)
            self.joint_pos_err_last_last = torch.clone(self.joint_pos_err_last)
            self.joint_pos_err_last = torch.clone(self.joint_pos_err)
            self.joint_vel_last_last = torch.clone(self.joint_vel_last)
            self.joint_vel_last = torch.clone(self.joint_vel)
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof),
                                                                        device=self.device)
        self.dof_vel[env_ids] = 0.

        if self.cfg.env.add_balls:
            env_ids_int32 = (self.num_balls + 1) * env_ids.to(dtype=torch.int32)
        else:
            env_ids_int32 = env_ids.to(dtype=torch.int32)

        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        env_ids_original = env_ids.clone()
        if self.cfg.env.add_balls:
            env_ids = (self.num_balls + 1) * env_ids

        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids_original]
            self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2),
                                                              device=self.device)  # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids_original]

        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6),
                                                           device=self.device)  # [7:10]: lin vel, [10:13]: ang vel
        env_ids_int32 = env_ids.to(dtype=torch.int32)

        if self.cfg.env.add_balls:
            for i in range(1, self.num_balls + 1):
                self.root_states[env_ids + i] = self.root_states[env_ids]
                self.root_states[env_ids + i, :3] = (self.root_states[env_ids, :3] +
                                                     self.ball_offsets[i])
                self.root_states[env_ids + i, 7:13] = 0
                env_ids_int32 = torch.cat([env_ids_int32, env_ids + i])
            env_ids_int32 = env_ids_int32.to(dtype=torch.int32)

        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity.
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[self.robot_indices, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2),
                                                                     device=self.device)  # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _disturbance_robots_og(self):
        """ Random add disturbance force to the robots.
        """
        disturbance = torch_rand_float(self.cfg.domain_rand.disturbance_range[0], self.cfg.domain_rand.disturbance_range[1], (self.num_envs, 3), device=self.device)
        self.disturbance[:, 0, :] = disturbance
        self.gym.apply_rigid_body_force_tensors(self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance), space=gymapi.CoordinateSpace.LOCAL_SPACE)

    def _disturbance_robots(self):
        # positions = 0.0 * (torch.rand(self.num_envs * self.num_bodies, 3, device=self.device) * 0.4) - 0.2
        self.gym.apply_rigid_body_force_at_pos_tensors(self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance),
                                                       posTensor=gymtorch.unwrap_tensor(self.disturbance_positions.reshape(-1, 3)),
                                                       space=gymapi.CoordinateSpace.LOCAL_SPACE)

    def _update_disturbance_curriculum(self, env_ids, reset=False):
        if self.cfg.env.add_balls:
            env_ids_int32 = (self.num_balls + 1) * env_ids.to(dtype=torch.int32)
        else:
            env_ids_int32 = env_ids.to(dtype=torch.int32)

        x_lower = torch.tensor([-5, -10, -15, -20, -25], dtype=torch.int32, device=self.device,
                               requires_grad=False)
        x_upper = torch.tensor([5, 10, 15, 20, 25], dtype=torch.int32, device=self.device,
                               requires_grad=False)
        y_lower = torch.tensor([-5, -10, -15, -20, -25], dtype=torch.int32, device=self.device,
                               requires_grad=False)
        y_upper = torch.tensor([5, 10, 15, 20, 25], dtype=torch.int32, device=self.device,
                               requires_grad=False)
        z_lower = torch.tensor([-30, -50, -70, -90, -120], dtype=torch.int32, device=self.device,
                               requires_grad=False)
        z_upper = torch.tensor([-10, -20, -30, -50, -70], dtype=torch.int32, device=self.device,
                               requires_grad=False)

        max_disturbance_level = 5

        distance = torch.norm(self.root_states[env_ids_int32, :2] - self.env_origins[env_ids, :2], dim=1)
        # robots that walked far enough progress to bigger disturbances
        # move_up = distance > self.terrain.env_length * 0.5
        move_up = distance > torch.norm(self.commands[env_ids, :2],
                                           dim=1) * self.episode_length_buf[env_ids] * self.dt * 0.50
        # robots that walked less than half of their required distance experience smaller disturbances
        # move_down = (distance < torch.norm(self.commands[env_ids, :2],
        #                                    dim=1) * self.max_episode_length_s * 0.5) * ~move_up
        move_down = (distance < torch.norm(self.commands[env_ids, :2],
                                           dim=1) * self.episode_length_buf[env_ids] * self.dt * 0.3) * ~move_up
        self.disturbance_levels[env_ids] += 1 * move_up - 1 * move_down
        self.disturbance_levels[env_ids] = torch.where(self.disturbance_levels[env_ids] > max_disturbance_level-1,
                                                torch.randint_like(self.disturbance_levels[env_ids], max_disturbance_level-1),
                                                torch.clip(self.disturbance_levels[env_ids], 0))
        self.disturbance_positions[env_ids] = torch.rand(len(env_ids), self.num_bodies, 3, device=self.device) * 0.3 - 0.15

        self.disturbance[env_ids, 0, 0] = (
                    torch.rand(len(env_ids), dtype=torch.float, device=self.device, requires_grad=False) *
                    (x_upper[self.disturbance_levels[env_ids]] - x_lower[self.disturbance_levels[env_ids]]) +
                    x_lower[self.disturbance_levels[env_ids]])
        self.disturbance[env_ids, 0, 1] = (
                    torch.rand(len(env_ids), dtype=torch.float, device=self.device, requires_grad=False) *
                    (y_upper[self.disturbance_levels[env_ids]] - y_lower[self.disturbance_levels[env_ids]]) +
                    y_lower[self.disturbance_levels[env_ids]])
        self.disturbance[env_ids, 0, 2] = (
                    torch.rand(len(env_ids), dtype=torch.float, device=self.device, requires_grad=False) *
                    (z_upper[self.disturbance_levels[env_ids]] - z_lower[self.disturbance_levels[env_ids]]) +
                    z_lower[self.disturbance_levels[env_ids]])
        self.disturbance_in_progress[env_ids] = True


    def _update_weight_curriculum(self, env_ids, reset=False):
        """
        :param env_ids: ids of environments
        :return: None
        """
        if self.cfg.env.add_balls:
            env_ids_int32 = (self.num_balls + 1) * env_ids.to(dtype=torch.int32)
        else:
            env_ids_int32 = env_ids.to(dtype=torch.int32)

        if reset:
            self.mass_levels[env_ids] = torch.randint(0, self.max_init_mass_level + 1, (len(env_ids),),
                                                      device=self.device, requires_grad=False)
        else:
            distance = torch.norm(self.root_states[env_ids_int32, :2] - self.env_origins[env_ids, :2], dim=1)
            # robots that walked far enough progress to harder terrains
            # move_up = distance > self.terrain.env_length * 0.5
            move_up = distance > torch.norm(self.commands[env_ids, :2],
                                            dim=1) * self.episode_length_buf[env_ids] * self.dt * 0.5
            # robots that walked less than half of their required distance go to simpler terrains
            # move_down = (distance < torch.norm(self.commands[env_ids, :2],
            #                                    dim=1) * self.max_episode_length_s * 0.5) * ~move_up
            move_down = (distance < torch.norm(self.commands[env_ids, :2],
                                               dim=1) * self.episode_length_buf[env_ids] * self.dt * 0.3) * ~move_up
            self.mass_levels[env_ids] += 1 * move_up - 1 * move_down
            self.mass_levels[env_ids] = torch.where(self.mass_levels[env_ids] >= self.max_mass_level,
                                                    torch.randint_like(self.mass_levels[env_ids], self.max_mass_level),
                                                    torch.clip(self.mass_levels[env_ids], 0))

        self.payloads[env_ids] = (torch.rand(len(env_ids), dtype=torch.float, device=self.device, requires_grad=False) *
                                  (self.upper_mass_range[self.mass_levels[env_ids]] - self.lower_mass_range[
                                      self.mass_levels[env_ids]])
                                  + self.lower_mass_range[self.mass_levels[env_ids]])

    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.
        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return

        if self.cfg.env.add_balls:
            env_ids_int32 = (self.num_balls + 1) * env_ids.to(dtype=torch.int32)
        else:
            env_ids_int32 = env_ids.to(dtype=torch.int32)

        distance = torch.norm(self.root_states[env_ids_int32, :2] - self.env_origins[env_ids, :2], dim=1)
        # robots that walked far enough progress to harder terrains
        move_up = distance > self.terrain.env_length / 2
        # robots that walked less than half of their required distance go to simpler terrains
        move_down = (distance < torch.norm(self.commands[env_ids, :2],
                                           dim=1) * self.max_episode_length_s * 0.5) * ~move_up
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids] >= self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids],
                                                                      self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids],
                                                              0))  # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]

    def update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands
        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * \
                self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.5,
                                                          -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.5, 0.,
                                                          self.cfg.commands.max_curriculum)

    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure
        Args:
            cfg (Dict): Environment config file
        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level

        noise_vec[:3] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:18] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[18:30] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        # noise_vec[30:33] = 0.0 # commands
        # noise_vec[33:45] = 0.0  # previous actions
        noise_vec[30:42] = 0.0
        noise_vec[42:45] = 0.0
        noise_vec[45:57] = 0.0

        # if self.cfg.terrain.measure_heights:
        #     noise_vec[48:235] = noise_scales.height_measurements* noise_level * self.obs_scales.height_measurements

        return noise_vec

    # ----------------------------------------
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        dof_force = self.gym.acquire_dof_force_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        # force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        # self.gym.refresh_force_sensor_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.base_height = torch.zeros(self.num_envs, dtype=torch.float32,
                                       device=self.device, requires_grad=False)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.forces = gymtorch.wrap_tensor(dof_force)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[self.robot_indices, 3:7]
        self.rigid_body_state = gymtorch.wrap_tensor(rigid_body_state)  # [:self.num_envs * self.num_bodies, :]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1,
                                                                            3)  # [:, :17, :]  # shape: num_envs, num_bodies, xyz axis
        # self.foot_forces = gymtorch.wrap_tensor(force_sensor_tensor).view(self.num_envs, 4, 6)[:, :, :3]

        # print('foot forces shape: ', self.foot_forces.shape)
        print('Number of bodies: ', self.num_bodies)
        print('contact forces shape: ', self.contact_forces.shape)
        print('Feet indices: ', self.feet_indices)

        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.disturbance = torch.zeros(self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device,
                                       requires_grad=False)
        self.disturbance_positions = torch.zeros(self.num_envs, self.num_bodies, 3, device=self.device)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat(
            (self.num_envs, 1))
        self.com_acc = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                   requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                   requires_grad=False)
        self.slast_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                         requires_grad=False)

        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                        requires_grad=False)
        self.joint_pos_target = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device,
                                            requires_grad=False)
        self.last_joint_pos_target = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device,
                                                 requires_grad=False)
        self.last_last_joint_pos_target = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float,
                                                      device=self.device, requires_grad=False)

        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[self.robot_indices, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float,
                                    device=self.device, requires_grad=False)  # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
                                           device=self.device, requires_grad=False, )  # TODO change this
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0],
                                         dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices),
                                         dtype=torch.bool, device=self.device, requires_grad=False)
        self.prev_base_lin_vel = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device,
                                             requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat,
                                                self.root_states[self.robot_indices, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat,
                                                self.root_states[self.robot_indices, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        if not self.cfg.env.add_balls:
            self.foot_positions = self.rigid_body_state.view(self.num_envs, self.num_bodies,
                                                             13)[:, self.feet_indices, 0:3]
            self.foot_velocities = self.rigid_body_state.view(self.num_envs, self.num_bodies,
                                                              13)[:, self.feet_indices, 7:10]
            self.prev_foot_velocities = self.rigid_body_state.view(self.num_envs, self.num_bodies,
                                                                   13)[:, self.feet_indices, 7:10]
        else:
            self.foot_positions = self.rigid_body_state.view(self.num_envs, self.num_bodies + self.num_balls,
                                                             13)[:, self.feet_indices, 0:3]
            self.foot_velocities = self.rigid_body_state.view(self.num_envs, self.num_bodies + self.num_balls,
                                                              13)[:, self.feet_indices, 7:10]
            self.prev_foot_velocities = self.rigid_body_state.view(self.num_envs, self.num_bodies + self.num_balls,
                                                                   13)[:, self.feet_indices, 7:10]

        self.foot_positions_body_frame = torch.zeros(self.num_envs, 4, 3, dtype=torch.float,
                                                     device=self.device, requires_grad=False)

        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.base_height_points = self._init_base_height_points()
        self.measured_heights = 0

        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        if self.cfg.control.control_type == "actuator_net":
            actuator_path = f'{LEGGED_GYM_ROOT_DIR}/resources/actuator_nets/unitree_go1.pt'
            actuator_network = torch.jit.load(actuator_path).to(self.device)

            def eval_actuator_network(joint_pos, joint_pos_last, joint_pos_last_last, joint_vel, joint_vel_last,
                                      joint_vel_last_last):
                xs = torch.cat((joint_pos.unsqueeze(-1),
                                joint_pos_last.unsqueeze(-1),
                                joint_pos_last_last.unsqueeze(-1),
                                joint_vel.unsqueeze(-1),
                                joint_vel_last.unsqueeze(-1),
                                joint_vel_last_last.unsqueeze(-1)), dim=-1)
                torques = actuator_network(xs.view(self.num_envs * 12, 6))
                return torques.view(self.num_envs, 12)

            self.actuator_network = eval_actuator_network

            self.joint_pos_err_last_last = torch.zeros((self.num_envs, 12), device=self.device)
            self.joint_pos_err_last = torch.zeros((self.num_envs, 12), device=self.device)
            self.joint_vel_last_last = torch.zeros((self.num_envs, 12), device=self.device)
            self.joint_vel_last = torch.zeros((self.num_envs, 12), device=self.device)

    def _init_custom_buffers__(self):
        # domain randomization properties
        self.lower_mass_range = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32, device=self.device,
                                             requires_grad=False)
        self.upper_mass_range = torch.tensor([3, 5, 7, 9, 11], dtype=torch.int32, device=self.device,
                                             requires_grad=False)
        self.max_mass_level = 4
        self.max_init_mass_level = 3
        self.mass_levels = torch.randint(0, self.max_mass_level + 1, (self.num_envs,), device=self.device,
                                         requires_grad=False)
        self.max_init_disturbance_level = self.cfg.domain_rand.max_init_disturbance_level
        self.disturbance_levels = torch.randint(0, self.max_init_disturbance_level + 1, (self.num_envs,),
                                                device=self.device, requires_grad=False)
        self.disturbance_in_progress = torch.tensor([False] * self.num_envs, dtype=torch.bool, device=self.device)

        self.friction_coeffs = self.default_friction * torch.ones(self.num_envs, 4, dtype=torch.float,
                                                                  device=self.device, requires_grad=False)
        self.payloads = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.ball_masses = torch.zeros((self.num_envs, self.num_balls), dtype=torch.float,
                                       device=self.device, requires_grad=False)
        self.total_payload = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.com_displacements = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device,
                                             requires_grad=False)
        self.motor_strengths = torch.ones(self.num_envs, self.num_dof, dtype=torch.float,
                                          device=self.device, requires_grad=False)
        self.Kp_factors = torch.ones(self.num_envs, self.num_dof, dtype=torch.float, device=self.device,
                                     requires_grad=False)
        self.Kd_factors = torch.ones(self.num_envs, self.num_dof, dtype=torch.float, device=self.device,
                                     requires_grad=False)

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in self.reward_scales.keys()}

    def _prepare_adapt_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.adapt_reward_scales.keys()):
            scale = self.adapt_reward_scales[key]
            if scale == 0:
                self.adapt_reward_scales.pop(key)
            else:
                self.adapt_reward_scales[key] *= self.dt
        # prepare list of functions
        self.adapt_reward_functions = []
        self.adapt_reward_names = []
        for name, scale in self.adapt_reward_scales.items():
            if name == "termination":
                continue
            self.adapt_reward_names.append(name)
            name = '_reward_' + name
            self.adapt_reward_functions.append(getattr(self, name))

        # reward episode sums
        self.adapt_episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in self.adapt_reward_scales.keys()}

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.terrain.cfg.horizontal_scale
        hf_params.row_scale = self.terrain.cfg.horizontal_scale
        hf_params.vertical_scale = self.terrain.cfg.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows
        hf_params.transform.p.x = -self.terrain.cfg.border_size
        hf_params.transform.p.y = -self.terrain.cfg.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows,
                                                                            self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        # """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'),
                                   self.terrain.triangles.flatten(order='C'), tm_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows,
                                                                            self.terrain.tot_cols).to(self.device)

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment,
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        if self.cfg.env.add_balls:
            ball_asset_path = self.cfg.asset.ball_file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
            ball_asset_root = os.path.dirname(ball_asset_path)
            ball_asset_file = os.path.basename(ball_asset_path)
            ball_asset = self.gym.load_asset(self.sim, ball_asset_root, ball_asset_file, asset_options)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        # body_names = [name for name in body_names if "payload" not in name]
        print('Body names: ', body_names)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_idx_names = [(idx, s) for (idx, s) in enumerate(body_names) if self.cfg.asset.foot_name in s]
        feet_indices = [ele[0] for ele in feet_idx_names]
        feet_names = [ele[1] for ele in feet_idx_names]
        print('Feet (index names): ', feet_idx_names)

        # for idx in feet_indices:
        #     pose = gymapi.Transform()
        #     sensor_idx = self.gym.create_asset_force_sensor(robot_asset, idx, pose)
        #     print(sensor_idx)

        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])
        self.default_friction = rigid_shape_props_asset[1].friction
        self.num_balls = 0

        if self.cfg.env.add_balls:
            ball_pose = gymapi.Transform()
            ball_pose.r = gymapi.Quat(0, 0, 0, 1)
            offset0 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float, device=self.device)
            offset1 = torch.tensor([0.05, 0.05, 0.15], dtype=torch.float, device=self.device)
            offset2 = torch.tensor([-0.05, 0.05, 0.15], dtype=torch.float, device=self.device)
            offset3 = torch.tensor([0.05, -0.05, 0.15], dtype=torch.float, device=self.device)
            offset4 = torch.tensor([-0.05, -0.05, 0.15], dtype=torch.float, device=self.device)
            self.ball_offsets = [offset0, offset1, offset2, offset3, offset4]
            self.num_balls = 4

        self._get_env_origins()
        self._init_custom_buffers__()
        self._randomize_rigid_body_props(torch.arange(self.num_envs, device=self.device), self.cfg, reset=True)

        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.ball_handles = []
        self.envs = []
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2, 1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i,
                                                 self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            # print('No of force sensors: ', self.gym.get_actor_force_sensor_count(env_handle, actor_handle))
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            # self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

            if self.cfg.env.add_balls:
                total_mass = 0.0
                for j in range(self.num_balls):
                    mass = 0.25  # np.clip(np.random.uniform(0.0, 4.0) - 1.0, 0.1, 3.0)
                    self.ball_masses[i, j] = mass
                    ball_pose.p = gymapi.Vec3(*(pos + self.ball_offsets[j + 1]))
                    ball_handle = self.gym.create_actor(env_handle, ball_asset, ball_pose,
                                                        "ball", i, 0, 0)
                    ball_props = self.gym.get_actor_rigid_body_properties(env_handle, ball_handle)
                    ball_props[0].mass = mass
                    self.gym.set_actor_rigid_body_properties(env_handle, ball_handle, ball_props,
                                                             recomputeInertia=True)
                    self.ball_handles.append(ball_handle)
                    total_mass += mass
                self.total_payload[i] = total_mass

        # print('Total no of force sensors across all envs: ',
        #       self.gym.get_sim_force_sensor_count(self.sim))

        if self.cfg.env.add_balls:
            self.robot_indices = torch.tensor([(self.num_balls + 1) * i for i in range(self.num_envs)],
                                              dtype=torch.int32, device=self.device)
        else:
            self.robot_indices = torch.tensor([i for i in range(self.num_envs)],
                                              dtype=torch.int32, device=self.device)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0],
                                                                         feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device,
                                                     requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0],
                                                                                      self.actor_handles[0],
                                                                                      penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long,
                                                       device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0],
                                                                                        self.actor_handles[0],
                                                                                        termination_contact_names[i])

    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level + 1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device),
                                           (self.num_envs / self.cfg.terrain.num_cols), rounding_mode='floor').to(
                torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards_policy.scales)
        self.adapt_reward_scales = class_to_dict(self.cfg.rewards_adap_policy.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.cfg.domain_rand.rand_interval = np.ceil(self.cfg.domain_rand.rand_interval_s / self.dt)
        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            if self.cfg.env.add_balls:
                base_pos = (self.root_states[i * (self.num_balls + 1), :3]).cpu().numpy()
            else:
                base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]),
                                           self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)

    def _init_height_points(self):
        """ Returns points at which the height measurements are sampled (in base frame)
        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _init_base_height_points(self):
        """ Returns points at which the height measurements are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_base_height_points, 3)
        """
        y = torch.tensor([-0.2, -0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15, 0.2], device=self.device, requires_grad=False)
        x = torch.tensor([-0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_base_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw
        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.
        Raises:
            NameError: [description]
        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            env_ids_int32_original = env_ids.to(dtype=torch.int32).clone()
            if self.cfg.env.add_balls:
                env_ids_int32 = (self.num_balls + 1) * env_ids.to(dtype=torch.int32)
            else:
                env_ids_int32 = env_ids.to(dtype=torch.int32)
            points = quat_apply_yaw(self.base_quat[env_ids_int32_original].repeat(1, self.num_height_points),
                                    self.height_points[env_ids_int32_original]) + (
                     self.root_states[env_ids_int32, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points),
                                    self.height_points) + (self.root_states[self.robot_indices, :3]).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points / self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0] - 2)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px + 1, py]
        heights3 = self.height_samples[px, py + 1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    def _get_base_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw
        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.
        Raises:
            NameError: [description]
        Returns:
            [type]: [description]
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if self.cfg.env.add_balls:
            env_ids_int32 = (self.num_balls + 1) * env_ids.to(dtype=torch.int32)
        else:
            env_ids_int32 = env_ids.to(dtype=torch.int32)
        env_ids_int32_original = env_ids.to(dtype=torch.int32).clone()

        if self.cfg.terrain.mesh_type == 'plane':
            return self.root_states[env_ids_int32, 2].clone()
            # return self.root_states[:, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids is not None:
            points = quat_apply_yaw(self.base_quat[env_ids_int32_original].repeat(1, self.num_base_height_points),
                                    self.base_height_points[env_ids_int32_original]) + (
                         self.root_states[env_ids_int32, :3]).unsqueeze(1)
            # points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_base_height_points),
            #                         self.base_height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_base_height_points),
                                    self.base_height_points) + (self.root_states[self.robot_indices, :3]).unsqueeze(1)
            # points = quat_apply_yaw(self.base_quat.repeat(1, self.num_base_height_points), self.base_height_points) + (
            #     self.root_states[:, :3]).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points / self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0] - 2)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px + 1, py]
        heights3 = self.height_samples[px, py + 1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        base_height = heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        base_height = torch.mean(self.root_states[env_ids_int32, 2].unsqueeze(1) - base_height, dim=1)

        return base_height

    # ------------ reward functions----------------
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        # print('base vel_z: ', self.base_lin_vel[:, 2])
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        # Penalize non-flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        # Penalize base height away from target
        # base_height = torch.mean(self.root_states[self.robot_indices, 2].unsqueeze(1) - self.measured_heights, dim=1)
        base_height = self._get_base_heights()
        self.base_height = base_height.clone()
        # print('base height, penalty: ', base_height, torch.square(base_height - self.cfg.rewards_policy.base_height_target))
        return torch.square(base_height - self.cfg.rewards_policy.base_height_target)

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_joint_power(self):
        return torch.sum((torch.abs(self.dof_vel) * torch.abs(self.torques)), dim=1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1. * (torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1),
                         dim=1)

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.)  # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        # print(out_of_limits)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum(
            (torch.abs(self.dof_vel) - self.dof_vel_limits * self.cfg.rewards_policy.soft_dof_vel_limit).clip(min=0., max=1.),
            dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum(
            (torch.abs(self.torques) - self.torque_limits * self.cfg.rewards_policy.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error / self.cfg.rewards_policy.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / self.cfg.rewards_policy.tracking_sigma)

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact,
                                dim=1)  # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime

    def _reward_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) > \
                         5 * torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)

    def _reward_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (
                torch.norm(self.commands[:, :2], dim=1) < 0.1)

    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1)
                          - self.cfg.rewards_policy.max_contact_force).clip(min=0.), dim=1)

    def _reward_smoothness(self):
        diff = torch.square(self.joint_pos_target[:, :self.num_dof] - 2 * self.last_joint_pos_target[:,
                                                                          :self.num_dof] + self.last_last_joint_pos_target[
                                                                                           :, :self.num_dof])
        diff = diff * (self.last_actions[:, :self.num_dof] != 0)  # ignore first step
        diff = diff * (self.slast_actions[:, :self.num_dof] != 0)  # ignore second step
        return torch.sum(diff, dim=1)

    def _reward_power_distribution(self):
        power = self.torques * self.dof_vel
        return torch.var(torch.abs(power), dim=1)

    def _reward_wide_stance(self):
        fl_fr_y_distance = torch.abs(self.foot_positions_body_frame[:, 0, 1] -
                                     self.foot_positions_body_frame[:, 1, 1])
        bl_br_y_distance = torch.abs(self.foot_positions_body_frame[:, 2, 1] -
                                     self.foot_positions_body_frame[:, 3, 1])
        scale = -1.0 * torch.maximum(1 - torch.abs(self.commands[:, 1]) / 0.2,
                                     0.0 * self.commands[:, 2])
        target = 0.28
        return torch.square(2 * target - fl_fr_y_distance - bl_br_y_distance) * scale


    def _reward_SRB(self):
        GRFs = torch.sum(self.contact_forces.view(self.num_envs, -1, 3)
                         [:, self.feet_indices, :], dim=1)
        self.com_acc[self.com_acc[:, 2] < 1e-1] = 9.8
        mass_estimated = GRFs[:, 2] / self.com_acc[:, 2]
        mass_actual = self.default_body_mass + self.payloads
        error = torch.abs(mass_actual - mass_estimated)
        return 1.0 / (1.0 + torch.exp(error))

    def _reward_balance(self):
        grfs = self.contact_forces[:, self.feet_indices, :].view(self.num_envs, 4, 3)
        contacts = self.contact_forces[:, self.feet_indices, 2] > 1.
        vertical_grfs = grfs[:, :, 2]
        stance_grfs = vertical_grfs * contacts
        # Compute the number of stance legs per environment (avoid division by zero)
        stance_counts = contacts.sum(dim=1, keepdim=True).clamp(min=1)
        # Calculate mean vertical GRF for stance legs (batch x 1)
        mean_grfs = stance_grfs.sum(dim=1, keepdim=True) / stance_counts
        # Penalize deviations from the mean (batch x 4)
        grf_deviation = (stance_grfs - mean_grfs) ** 2
        # Sum the penalties across stance legs for each batch (batch,)
        balance_penalty = grf_deviation.sum(dim=1)
        return 1.0 / (1.0 + torch.exp(balance_penalty * 1e-3))

    def _reward_grfs(self):
        base_height = self._get_base_heights()
        height_error = self.cfg.rewards_policy.base_height_target - base_height
        grfs = self.contact_forces[:, self.feet_indices, :].view(self.num_envs, 4, 3)
        contacts = self.contact_forces[:, self.feet_indices, 2] > 1.
        vertical_grfs = grfs[:, :, 2]
        stance_grfs = vertical_grfs * contacts
        # Calculate mean vertical GRF for stance legs (batch x 1)
        total_grfs = stance_grfs.sum(dim=1, keepdim=False)
        if self.cfg.env.train_for_loads:
            if not self.cfg.env.add_balls:
                try:
                    target_grfs = (12 + self.payloads[:, 0]) * 9.8 + height_error * 20
                except:
                    target_grfs = (12 + self.payloads[:]) * 9.8 + height_error * 20
            else:
                target_grfs = (12 + torch.sum(self.ball_masses, dim=-1)) * 9.8 + height_error * 20
        else:
            target_grfs = 12 * 9.8 + height_error * 20

        if self.cfg.env.add_disturbance:
            target_grfs = 12 * 9.8 - self.disturbance[:, 0, 2] + height_error * 20

        return 0.75 * (torch.abs(height_error) < 0.02) + 0.50 * (height_error >= 0.04) * (
                    target_grfs - torch.abs(total_grfs) < 0)

    def _reward_feet_clearance(self):
        feet_height = (self.foot_positions[:, :, 2]).view(self.num_envs, -1)
        feet_height_des = torch.max(torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights,
                                               -1, 1.) * self.obs_scales.height_measurements)
        feet_velocities_x = (self.foot_velocities[:, :, :1]).view(self.num_envs, -1)
        feet_velocities_y = (self.foot_velocities[:, :, 1:2]).view(self.num_envs, -1)
        feet_clearance = feet_height_des - feet_height
        return (torch.sum(torch.square(feet_clearance) * feet_velocities_x, dim=-1) +
                torch.sum(torch.square(feet_clearance) * feet_velocities_y, dim=-1))

    # This reward is copied from HimLoco
    def _reward_foot_clearance(self):
        cur_footpos_translated = self.foot_positions - self.root_states[self.robot_indices, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.foot_velocities - self.root_states[self.robot_indices, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        self.foot_positions_body_frame[:] = footpos_in_body_frame[:]
        clearance_height_target = self.cfg.rewards_policy.clearance_height_target
        height_error = torch.square(footpos_in_body_frame[:, :, 2] -
                                    clearance_height_target).view(self.num_envs, -1)
        foot_lateral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]),
                                                dim=2)).view(self.num_envs, -1)
        return torch.sum(height_error * foot_lateral_vel, dim=1)

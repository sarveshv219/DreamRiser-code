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

from legged_gym import LEGGED_GYM_ROOT_DIR
import os

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger

import numpy as np
import torch
from tqdm import tqdm
import random
from datagen import Datagen
import time
import json

# headless = True
headless = False

terrain = "trimesh"

# command = "x"
# command = "y"
# command = "w"
# command = "0"
command = "xyw"


def play(args, x_vel=1.0, y_vel=0.0, yaw_vel=0.0,headless=False):
    print(f"ROBOT:{args.task}")
    # save_json_pth = f"/media/sarvesh/leg_gyms/HIMLoco-Barrier/legged_gym/datasets/{args.task}/{terrain}_0.5hsr_0.2abd/max/{command}"
    save_json_pth = f"/media/manan-arora/{args.task}/{terrain}_0.5_hsr4/{command}"
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    args.headless = headless
    if headless:
        args.sim_device = "cuda:1"
        args.rl_device = "cuda:1"
    else:
        args.sim_device = "cuda:0"
        args.rl_device = "cuda:0"

    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 3000)
    if command == "0":
        env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)
    env_cfg.terrain.num_rows = 10
    env_cfg.terrain.num_cols = 8
    env_cfg.terrain.curriculum = True
    env_cfg.terrain.max_init_terrain_level = 9
    env_cfg.noise.add_noise = True
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = True  # False
    env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.randomize_payload_mass = True
    env_cfg.domain_rand.payload_mass_range = [2.0, 3.0]
    env_cfg.domain_rand.randomize_com_displacement = True
    env_cfg.commands.heading_command = False
    env_cfg.domain_rand.disturbance_range = [-50.0, 50.0]
    env_cfg.domain_rand.disturbance_interval = 50
    env_cfg.domain_rand.push_interval_s = 5
    env_cfg.domain_rand.max_push_vel_xy = .5
    env_cfg.domain_rand.delay = False
    resample_step = 201
    env_cfg.env.episode_length_s = 5.0
    # terrain types: [smooth slope, rough slope, stair up, stair down, discrete]
    # env_cfg.terrain.terrain_proportions = [0.15, 0.15, 0.3, 0.3, 0.0, 0.0, 0.1]
    print(f"Terrain: {terrain}")
    print(f"Command: {command}")
    env_cfg.terrain.mesh_type = terrain
    env_cfg.terrain.difficulty_scale = 0.8
    env_cfg.terrain.slope_scale = 1.
    env_cfg.commands.resample = False
    # prepare environment
    x_vel_robots = []
    y_vel_robots = []
    yaw_vel_robots = []
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)

    x_vel_range = np.linspace(-1., 1., 9)
    # x_vel_range = np.delete(x_vel_range, 4)
    y_vel_range = np.linspace(-0.6, 0.6, 7)
    # y_vels_range = np.delete(y_vels_range, 3)
    w_vel_range = np.linspace(-1., 1., 9)
    # w_range = np.delete(w_range, 4)
    obs, obs_hist = env.get_observations()
    print("OBS SHAPE:", obs.shape)
    x_vel_cmd, y_vel_cmd, yaw_vel_cmd = 0., 0., 0.

    for j in tqdm(range(env_cfg.env.num_envs)):

        # val = random.choice(choose)
        if command == "x":
            val = 1
        elif command == "y":
            val = 2
        elif command == "w":
            val = 3
        elif command == "xyw":
            val = 4
        elif command == "0":
            val = 5

        if val == 1:
            (x_vel_cmd, y_vel_cmd, yaw_vel_cmd) = (random.choice(x_vel_range), 0., 0.)

        elif val == 2:
            (x_vel_cmd, y_vel_cmd, yaw_vel_cmd) = (0., random.choice(y_vel_range), 0.)

        elif val == 3:
            (x_vel_cmd, y_vel_cmd, yaw_vel_cmd) = (0., 0., random.choice(w_vel_range))
            # (x_vel_cmd, y_vel_cmd, yaw_vel_cmd) = (random.choice(x_vel_range), 0., random.choice(w_range))
        
        elif val == 4:
            (x_vel_cmd, y_vel_cmd, yaw_vel_cmd) = (random.choice(x_vel_range), random.choice(y_vel_range), random.choice(w_vel_range))
        
        elif val == 5:
            (x_vel_cmd, y_vel_cmd, yaw_vel_cmd) = (0., 0., 0.)
           
        # (x_vel_cmd, y_vel_cmd, yaw_vel_cmd) = (random.choice(x_vel_range), random.choice(y_vels_range), random.choice(w_range))
        x_vel_robots.append(x_vel_cmd)
        y_vel_robots.append(y_vel_cmd)
        yaw_vel_robots.append(yaw_vel_cmd)

    x_vel_robots = torch.tensor(x_vel_robots).to(env.device)
    y_vel_robots = torch.tensor(y_vel_robots).to(env.device)
    yaw_vel_robots = torch.tensor(yaw_vel_robots).to(env.device)
    
    # x_signs = torch.sign(x_vel_robots)
    # y_signs = torch.sign(y_vel_robots)
    # w_signs = torch.sign(yaw_vel_robots)

    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)


    # export policy as a jit module (used to run it from C++)
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)

    logger = Logger(env.dt)
    robot_index = 30 # which robot is used for logging
    joint_index = 0 # which joint is used for logging
    stop_state_log = 3000 # number of steps before plotting states
    stop_rew_log = env.max_episode_length + 1 # number of steps before print average episode rewards
    camera_position = np.array(env_cfg.viewer.pos, dtype=np.float64)
    camera_vel = np.array([1., 1., 0.])
    camera_direction = np.array(env_cfg.viewer.lookat) - np.array(env_cfg.viewer.pos)
    img_idx = 0
    all_data = []
    all_rob_ep_data = [[] for i in range(env_cfg.env.num_envs)]
    dones = torch.zeros(env_cfg.env.num_envs, dtype=torch.bool)
    priv_obs = torch.zeros(env_cfg.env.num_envs, env_cfg.env.num_privileged_obs)

    for i in range(int(env.max_episode_length)):
        # print(int(env.max_episode_length))
        print(f"Number of Steps: {i}/{int(env.max_episode_length)}")
        # if i % resample_step == 0 and i != 0:
        #     x_vals = torch.tensor([np.abs(random.choice(x_vel_range)) for _ in range(env_cfg.env.num_envs)]).to(env.device)
        #     y_vals = torch.tensor([np.abs(random.choice(y_vel_range)) for _ in range(env_cfg.env.num_envs)]).to(env.device)
        #     w_vals = torch.tensor([np.abs(random.choice(w_vel_range)) for _ in range(env_cfg.env.num_envs)]).to(env.device)

        #     x_vel_robots = x_signs * x_vals
        #     y_vel_robots = y_signs * y_vals
        #     yaw_vel_robots = w_signs * w_vals

        env.commands[:, 0] = x_vel_robots
        env.commands[:, 1] = y_vel_robots
        env.commands[:, 2] = yaw_vel_robots
        print(f"vel_x: {env.commands[0, 0]}, vel_y: {env.commands[0, 1]}, vel_yaw: {env.commands[0, 2]}")

        # observation data
        # import pdb;pdb.set_trace()
        obs_his = torch.reshape(torch.cat((obs_hist.clone(), obs.clone()), dim=-1), (env_cfg.env.num_envs, 6, 45))
        obs_his = obs_his.flip(dims=[1])
        prev_prev_joint_angle_act = obs_his[:, -3, 33:45]
        prev_joint_angle_act = obs_his[:, -2, 33:45]
        body_ang_vel = obs_his[:, -2, 0:3]
        dof_vel = obs_his[:, -2, 21:33]
        dof_pos = obs_his[:, -2, 9:21]
        grav_vec_history = obs_his[:, -2, 3:6]
        foot_contact = env.contact_forces[:, env.feet_indices].reshape(env_cfg.env.num_envs, 12)
        disturbance = priv_obs[:, 50:53]
        
        # print(f"GRF:{foot_contact[0, :]}")

        # commands data
        vels = obs_his[:, -1, 6:9]

        if args.task == "minicheetah":
          vels[:, :2] *= -1
          print("Reversed Vel")


        actions_target = obs_his[:, -1, 33:45]
        data_all_robots_per_step = []

        t1 = time.time()
        if i > 0:
            for j in range(env_cfg.env.num_envs):
                data_dict = {
                    "commands": {
                        "velocity_commands": vels[j].cpu().numpy().tolist()
                    },
                    "observations": {
                        "dof_pos": dof_pos[j].cpu().numpy().tolist(),
                        "dof_vel": dof_vel[j].cpu().numpy().tolist(),
                        "gravity_vec": grav_vec_history[j].cpu().numpy().tolist(),
                        "body_angular_vel": body_ang_vel[j].cpu().numpy().tolist(),
                        "prev_joint_angle_action": prev_joint_angle_act[j].cpu().numpy().tolist(),
                        "prev_prev_joint_angle_action": prev_prev_joint_angle_act[j].cpu().numpy().tolist(),
                        "foot_contact": foot_contact[j].cpu().numpy().tolist()
                        # "disturbance": disturbance[j].cpu().numpy().tolist()
                    },
                    "actions": {
                        "joint_angle_target": actions_target[j].cpu().numpy().tolist(),
                    },
                }
                
                all_rob_ep_data[j].append(data_dict)


                # data_all_robots_per_step.append(data_dict)
        t2 = time.time()
        print(f"Time taken to process data: {t2 - t1}")

        # all_data.extend(data_all_robots_per_step)

        actions = policy(obs.detach(), obs_hist.detach())
        obs, priv_obs, _, obs_hist, rew, dones, infos = env.step(actions.detach())

        reset_indices = check_dones(dones=dones)
        for ind in reset_indices:
            data = all_rob_ep_data[ind]
            save_data(ind, i, data, args.task, terrain, command, save_json_pth)
            all_rob_ep_data[ind] = []
        

        # print(dones)
        # print(obs.shape)
        # print(f"Post Step vel_x: {obs[200, 0] / 2}, vel_y: {obs[200, 1] / 2}, vel_yaw: {obs[200, 2] / 0.25}")

    # dg.write_into_json_base(all_data)

    
def save_data(ind, k, data, robot, terrain, com, path):
    epi_name = f"step_{k}_{robot}_{ind}_{terrain}_{com}.json"
    pth_name = os.path.join(path, epi_name)
    with open(pth_name, 'w') as f:
        json.dump(data, f, indent=4)
    
    return

def check_dones(dones):
    true_indices = torch.nonzero(dones, as_tuple=True)[0]

    return true_indices


if __name__ == '__main__':
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    MOVE_CAMERA = False
    args = get_args()
    play(args, x_vel=1.0, y_vel=0., yaw_vel=0., headless=headless)

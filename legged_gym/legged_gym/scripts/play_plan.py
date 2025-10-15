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
# Tell XLA to use Triton GEMM, this improves steps/sec by ~30% on some GPUs
xla_flags = os.environ.get('XLA_FLAGS', '')
xla_flags += ' --xla_gpu_triton_gemm_any=True'
# xla_flags += ' --xla_gpu_force_compilation_parallelism=1'
os.environ['XLA_FLAGS'] = xla_flags

# Mem fraction
# os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.2'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
# os.environ['CUDA_VISIBLE_DEVICES']="1"
# os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger
from isaacgym.torch_utils import get_euler_xyz

import numpy as np
import torch
import pickle

import time

# Metrics:
# 1. # of successful trials on stairs + distance covered + Contact forces (bangs)
# 2. velocity tracking errors (RMS) on Flat + Slope + Rough terrain
# 3. Dyna Model thinks vs what it does

# Ablations:
# 1. Internal models comparison HIMLoco vs TDMPC (Planning) vs Ours (Latent) vs Ours (Full State) vs Ours (Planning) 
# 2. Effect of Horizon

# Gait Improvements (Hardware):
# [x] Walking height increase
# [x] Train with more noise
# [ ] Freq of inference / Repeat action in hardware with LCM at 200Hz
# [ ] CBF in reward (also in planning)

# Future Idea
# [ ] Diffusion gives full state trajectory, and Inverse Dynamics LNN gives control
# # # - Can somehow does latent state planning and diffuser gives full state trajectory


def play(args, x_vel=1.0, y_vel=0.0, yaw_vel=0.0):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    env_cfg.terrain.num_rows = 3
    env_cfg.terrain.num_cols = 1
    env_cfg.terrain.curriculum = True
    env_cfg.terrain.max_init_terrain_level = 9
    env_cfg.noise.add_noise = True #False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.randomize_payload_mass = False
    env_cfg.commands.heading_command = False
    # env_cfg.terrain.terrain_proportions = [0,0,1,0,0]

    env_cfg.terrain.terrain_proportions = [0.0,0.0,1.0,0.0,0.0]
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.selected = True
    terrain_name = 'slope'
    if terrain_name == 'plane':
        env_cfg.terrain.terrain_kwargs = {'type':'terrain_utils.sloped_terrain','slope':0.0}
    elif terrain_name == 'stair':
        env_cfg.terrain.terrain_kwargs = {'type':'terrain_utils.pyramid_stairs_terrain','step_width': 0.30,'step_height':-0.15, 'platform_size':3.0}
    elif terrain_name == 'slope':
        env_cfg.terrain.terrain_kwargs = {'type':'terrain_utils.pyramid_sloped_terrain', 'slope': 0.1, 'platform_size':3.}


    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    env.commands[:, 0] = x_vel
    env.commands[:, 1] = y_vel
    env.commands[:, 2] = yaw_vel

    obs = env.get_observations()
    # priv_obs = env.get_privileged_observations()
                      
    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    # policy_priv = ppo_runner.get_priv_policy(device=env.device)


    import jax
    from legged_gym.utils.helpers import JaxMPC, t2j, j2t
    
    jax_mpc = JaxMPC(ppo_runner.alg.actor_critic)
    rng_main = jax.random.PRNGKey(0)
    prev_mean = jax.random.normal(rng_main, (env_cfg.env.num_envs, jax_mpc.horizon, 12))

    # export policy as a jit module (used to run it from C++)
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)

        import dill as dill_pickle

        # Save the jax class
        with open(os.path.join(path, 'jax_mpc.pkl'), 'wb') as file:
            dill_pickle.dump(jax_mpc, file)
        
        # Save ppo ac
        torch.save(ppo_runner.alg.actor_critic, os.path.join(path, 'ppo_ac.pt'))

        if args.rl_model == 'plan':        
            # Set export
            if args.sim_device == 'cpu':
                # policy = torch.jit.load(os.path.join(args.load_run, 'exported', 'policy_cpu.pt'))
                # policy_expert = torch.jit.load(os.path.join(path, 'policy_model_cpu.pt'))
                # policy = torch.jit.load(os.path.join(path, 'policy_model_plan_cpu.pt'))
                policy = torch.jit.load(os.path.join(path, 'policy_model_cpu.pt'))
            else:
                # policy = torch.jit.load(os.path.join(args.load_run, 'exported','policy_cuda.pt'))
                # policy_expert = torch.jit.load(os.path.join(path, 'policy_model_cuda.pt'))
                # policy = torch.jit.load(os.path.join(path, 'policy_model_plan_cuda.pt'))
                policy = torch.jit.load(os.path.join(path, 'policy_model_cuda.pt'))

        if args.rl_model == 'him':
            # Set export
            policy = torch.jit.load(os.path.join(path, 'policy.pt'))

        # Load the jax class
        with open(os.path.join(path, 'jax_mpc.pkl'), 'rb') as file:
            jax_mpc = dill_pickle.load(file)


    # plot_logger = Logger(env.dt)
    data_logger = Logger(env.dt)
    robot_index = 0 # which robot is used for logging
    joint_index = 1 # which joint is used for logging
    stop_state_log = env.max_episode_length # number of steps before plotting states
    stop_rew_log = env.max_episode_length + 1 # number of steps before print average episode rewards
    camera_position = np.array(env_cfg.viewer.pos, dtype=np.float64)
    camera_vel = np.array([1., 1., 0.])
    camera_direction = np.array(env_cfg.viewer.lookat) - np.array(env_cfg.viewer.pos)
    img_idx = 0


    for i in range(10*int(env.max_episode_length)):
        env.commands[:, 0] = x_vel
        env.commands[:, 1] = y_vel
        env.commands[:, 2] = yaw_vel

        rpy = get_euler_xyz(env.base_quat)
        true_cmd = env.commands[:, :3] * env.commands_scale
        
        if PLAN:
            rng_main, rng = jax.random.split(rng_main) 
            output = jax_mpc.plan(rng, prev_mean, t2j(obs), t2j(true_cmd))
            actions, prev_mean = j2t(output[0]), output[1]

            obs, priv_obs, rews, dones, infos, _, _ = env.step(actions[..., 3:].detach())

            # Update cmd
            obs[..., :3] = actions[..., :3]
        else:
            actions_pi = j2t(jax.jit(jax_mpc.pi)(t2j(obs[..., :jax_mpc.state_dim])))

            obs, priv_obs, rews, dones, infos, _, _ = env.step(actions_pi.detach())

        #exit()

        if FOLLOW_ROBOT:
            camera_position = env.root_states[robot_index, :3].cpu().numpy() + np.array([0.5, -1.5, 1.0])
            env_cfg.viewer.lookat = env.root_states[robot_index, :3].cpu().numpy()
            env.set_camera(camera_position, env_cfg.viewer.lookat)
        
        if (RECORD_FRAMES) and (i < stop_state_log):
            if i % 2:
                path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', f'frames_isplan_{int(PLAN)}')
                if not os.path.exists(path):
                    os.makedirs(path)
                filename = os.path.join(path, f"{img_idx}.png")
                env.gym.write_viewer_image_to_file(env.viewer, filename)
                img_idx += 1 
        
        if MOVE_CAMERA:
            camera_position += camera_vel * env.dt
            env.set_camera(camera_position, camera_position + camera_direction)

        if (i < stop_state_log):
            if PLAN:
                data_logger.log_states(
                    {
                        'joint_pos': env.dof_pos[robot_index, :].cpu().numpy(),
                        'roll': rpy[0][robot_index].cpu().numpy(),
                        'pitch': rpy[1][robot_index].cpu().numpy(),
                        'yaw': rpy[2][robot_index].cpu().numpy(),

                        'cmd_tgt': true_cmd[robot_index].cpu().numpy(),
                        'cmd_opt': actions[robot_index, :3].cpu().numpy(),

                        'actions_opt': actions[robot_index, 3:].cpu().numpy(),
                    }
                )
            else:
                data_logger.log_states(
                    {
                        'joint_pos': env.dof_pos[robot_index, :].cpu().numpy(),
                        'roll': rpy[0][robot_index].cpu().numpy(),
                        'pitch': rpy[1][robot_index].cpu().numpy(),
                        'yaw': rpy[2][robot_index].cpu().numpy(),

                        'cmd_tgt': true_cmd[robot_index].cpu().numpy(),
                        'cmd_pi': true_cmd[robot_index].cpu().numpy(),

                        'actions_pi': actions_pi[robot_index].cpu().numpy(),
                    }
                )

            # plot_logger.log_states(
            #     {
            #         'plan': PLAN,

            #         'joint_pos': env.dof_pos[robot_index, :].cpu().numpy(),
            #         'roll': rpy[0][robot_index],
            #         'pitch': rpy[1][robot_index],
            #         'yaw': rpy[2][robot_index],

            #         'cmd_tgt': true_cmd[robot_index].cpu().numpy(),
            #         'cmd_opt': actions[robot_index, :3].cpu().numpy() if PLAN else None,
            #         'cmd_pi': true_cmd[robot_index].cpu().numpy(),

            #         'actions_pi': actions_pi[robot_index].cpu().numpy(),
            #         'actions_opt': actions[robot_index, 3:].cpu().numpy() if PLAN else None,


            #         # 'dof_pos_target': actions[robot_index, joint_index].item() * env.cfg.control.action_scale + env.default_dof_pos[robot_index, joint_index].item(),
            #         # 'dof_pos': env.dof_pos[robot_index, joint_index].item(),
            #         # 'dof_vel': env.dof_vel[robot_index, joint_index].item(),
            #         # 'dof_torque': env.torques[robot_index, joint_index].item(),
            #         # 'command_x': env.commands[robot_index, 0].item(),
            #         # 'command_y': env.commands[robot_index, 1].item(),
            #         # 'command_yaw': env.commands[robot_index, 2].item(),
            #         # 'base_vel_x': env.base_lin_vel[robot_index, 0].item(),
            #         # 'base_vel_y': env.base_lin_vel[robot_index, 1].item(),
            #         # 'base_vel_z': env.base_lin_vel[robot_index, 2].item(),
            #         # 'base_vel_yaw': env.base_ang_vel[robot_index, 2].item(),
            #         # 'contact_forces_z': env.contact_forces[robot_index, env.feet_indices, 2].cpu().numpy()
            #     }
            # )
            # data_logger.log_states(
            #     {
            #         'command_x': env.commands[:, 0].cpu().numpy(),
            #         'command_y': env.commands[:, 1].cpu().numpy(),
            #         'command_yaw': env.commands[:, 2].cpu().numpy(),
            #         'base_vel_x': env.base_lin_vel[:, 0].cpu().numpy(),
            #         'base_vel_y': env.base_lin_vel[:, 1].cpu().numpy(),
            #         'base_vel_z': env.base_lin_vel[:, 2].cpu().numpy(),
            #         'base_vel_yaw': env.base_ang_vel[:, 2].cpu().numpy(),
            #         'contact_forces': env.contact_forces[:, env.penalised_contact_indices, :].cpu().numpy(),
            #         'dones': dones.cpu().numpy(),
            #         'distance': torch.norm(env.root_states[:, :2] - env.env_origins[:, :2], dim=1).cpu().numpy()
            #     }
            # )

        elif (i==stop_state_log) or (dones[robot_index]):
            # plot_logger.plot_states()

            # plot_logger.plot_constraints()

            save_log = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, str(train_cfg.runner.load_run), 'performance')
            if(os.path.exists(save_log)):
                with open(save_log+'/'+'performance'+terrain_name+f'_isplan{int(PLAN)}'+'.pkl','wb') as file:
                    pickle.dump(data_logger.state_log,file)
            else:
                os.makedirs(save_log)
                with open(save_log+'/'+'performance'+terrain_name+f'_isplan{int(PLAN)}'+'.pkl','wb') as file:
                    pickle.dump(data_logger.state_log, file)

        # if  0 < i < stop_rew_log:
        #     if infos["episode"]:
        #         num_episodes = torch.sum(env.reset_buf).item()
        #         if num_episodes>0:
        #             plot_logger.log_rewards(infos["episode"], num_episodes)
        # elif i==stop_rew_log:
        #     plot_logger.print_rewards()

if __name__ == '__main__':
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    print('MAKE FOLDER IF RECORDING!')
    MOVE_CAMERA = False
    FOLLOW_ROBOT = True #True
    PLAN = False
    args = get_args()
    play(args, x_vel=0.5, y_vel=0.0, yaw_vel=0.0)

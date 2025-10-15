import pickle
import matplotlib.pyplot as plt
import numpy.linalg as alg 
import numpy as np

# Set all font size
fsize = 15 # 11 15
plt.rcParams.update({'font.size': fsize})
plt.rcParams.update({'axes.titlesize': fsize})
plt.rcParams.update({'axes.labelsize': fsize})
plt.rcParams.update({'xtick.labelsize': fsize})
plt.rcParams.update({'ytick.labelsize': fsize})
plt.rcParams.update({'legend.fontsize': fsize})
plt.rcParams.update({'figure.titlesize': fsize})

# Set Times New Roman font
plt.rcParams['font.family'] = 'Times New Roman'
# Set all font to bold
# plt.rcParams['axes.labelweight'] = 'bold'
# plt.rcParams['axes.titleweight'] = 'bold'
# plt.rcParams['font.weight'] = 'bold'

# Set fig size
# plt.rcParams['figure.figsize'] = [9, 4.5] # [4.5, 4.5]

plt.rcParams['figure.dpi']= 300

plan_path = '/home/stoch-lab/aditya-shirwatkar/HIMLoco_plan/legged_gym/logs/rough_go1/Jul12_16-46-03_/performance/performanceplane_isplan1.pkl'
plan_log = pickle.load(open(plan_path,'rb'))

policy_path = '/home/stoch-lab/aditya-shirwatkar/HIMLoco_plan/legged_gym/logs/rough_go1/Jul12_16-46-03_/performance/performanceplane_isplan0.pkl' # '/home/stoch-lab/aditya-shirwatkar/logs_piploco/logs/rough_go1/Jul12_16-46-03_/performance/performanceplane_isplan0.pkl'
policy_log = pickle.load(open(policy_path,'rb'))

dt = 0.02
T = 500

for key, value in plan_log.items():
    time = np.linspace(0, len(value)*dt, len(value))
    break

def plot_joint_pos():
    # nb_rows = 3
    # nb_cols = 4

    nb_rows = 2
    nb_cols = 2

    fig, axs = plt.subplots(nb_rows, nb_cols)

    # Title
    fig.suptitle('Joint Positions [rad]')
    # plot all joint positions
    # joint_pos = (N, 12)

    # default_joint_pos = np.array(
    #     [0.1, # FL Hip
    #     0.8, # FL Thigh
    #     -1.5, # FL Calf

    #     -0.1, # FR Hip
    #     0.8, # FR Thigh
    #     -1.5, # FR Calf

    #     0.1, # RL Hip
    #     1, # RL Thigh
    #     -1.5, # RL Calf

    #     -0.1, # RR Hip
    #     1, # RR Thigh
    #     -1.5] # RR Calf
    # )

    reduction_factor = 0.99
    min_joint_pos = reduction_factor * np.array(
        [-0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696],
    )

    max_joint_pos = reduction_factor * np.array(
        [0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916],
    )

    # for leg_index, leg_name in enumerate(["FL", "FR", "RL", "RR"]):
    #     for joint_index, joint_name in enumerate(["Hip", "Thigh", "Calf"]):
    #         a = axs[joint_index, leg_index]
    #         a.plot(time[:T], np.array(plan_log["joint_pos"])[:T, leg_index*3+joint_index],
    #                 label='planning', color='tab:green')
    #         a.plot(time[:T], np.array(policy_log["joint_pos"])[:T, leg_index*3+joint_index],
    #                 label='no planning', color='tab:red')
    #         a.plot(time[:T], np.ones_like(time[:T])*max_joint_pos[leg_index*3+joint_index],
    #                 label='constraint bounds', linestyle='--', color='black')
    #         a.plot(time[:T], np.ones_like(time[:T])*min_joint_pos[leg_index*3+joint_index],
    #                 linestyle='--', color='black')
    #         # a.plot(time, np.ones_like(time)*default_joint_pos[leg_index*3+joint_index],
    #         #         linestyle='--', color='black', label='nominal')
    #         a.set(xlabel='time [s]', ylabel=f'{leg_name} {joint_name}')


    for index, name in enumerate(["FL Hip", "FL Calf", "FR Calf", "RL Calf"]):
            if name == "FL Hip":
                leg_index = 0
                joint_index = 0
                axes_index = (0, 0)
            elif name == "FL Calf":
                leg_index = 0
                joint_index = 2
                axes_index = (0, 1)
            elif name == "FR Calf":
                leg_index = 1
                joint_index = 2
                axes_index = (1, 0)
            elif name == "RL Calf":
                leg_index = 2
                joint_index = 2
                axes_index = (1, 1)    

            a = axs[axes_index]

            # Set border
            a.spines['top'].set_linewidth(0.5)
            a.spines['right'].set_linewidth(0.5)
            a.spines['bottom'].set_linewidth(0.5)
            a.spines['left'].set_linewidth(0.5)

            a.plot(time[:T], np.array(plan_log["joint_pos"])[:T, leg_index*3+joint_index],
                    label='planning', color='tab:green', linewidth=1)
            a.plot(time[:T], np.array(policy_log["joint_pos"])[:T, leg_index*3+joint_index],
                    label='no planning', color='tab:red', linewidth=1)
            a.plot(time[:T], np.ones_like(time[:T])*max_joint_pos[leg_index*3+joint_index],
                    label='bounds', linestyle='--', color='black', linewidth=1)
            a.plot(time[:T], np.ones_like(time[:T])*min_joint_pos[leg_index*3+joint_index],
                    linestyle='--', color='black', linewidth=1)
            
            a.set(ylabel=f'{name}')

            a.set_xticks(np.arange(0, 11, 3))

            a.grid(linestyle='--', linewidth=0.5)

    axs[1, 1].set(xlabel='Time [s]')
    axs[1, 0].set(xlabel='Time [s]')

    axs[0,0].set_yticks(np.arange(-1, 3, 2))
    axs[0,1].set_yticks(np.arange(-3, 1, 2))
    axs[1,0].set_yticks(np.arange(-3, 1, 2))
    axs[1,1].set_yticks(np.arange(-3, 1, 2))

    # Set legand location
    # axs[0, 1].legend(loc='upper right')
    
    handles, labels = plt.gca().get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3)

    plt.show()


def plot_commands():
    nb_rows = 1
    nb_cols = 3
    fig, axs = plt.subplots(nb_rows, nb_cols)
    # Title
    fig.suptitle('Commands')

    # plot cmds

    # plot base vel x
    a = axs[0]

    # Set border
    a.spines['top'].set_linewidth(0.5)
    a.spines['right'].set_linewidth(0.5)
    a.spines['bottom'].set_linewidth(0.5)
    a.spines['left'].set_linewidth(0.5)

    a.plot(time[:T], np.array(plan_log["cmd_tgt"])[:T, 0], label='target', linestyle='--', color='black', linewidth=1)
    a.plot(time[:T], np.array(plan_log["cmd_opt"])[:T, 0], label='optimized', color='tab:orange', linewidth=1)
    a.set(xlabel='Time [s]', ylabel='[m/s]', title='$v_x$')
    a.set_yticks(np.arange(0, 2.25, 0.5))
    a.set_xticks(np.arange(0, 11, 3))
    a.grid(linestyle='--', linewidth=0.5)

    # plot base vel y
    a = axs[1]

    # Set border
    a.spines['top'].set_linewidth(0.5)
    a.spines['right'].set_linewidth(0.5)
    a.spines['bottom'].set_linewidth(0.5)
    a.spines['left'].set_linewidth(0.5)

    a.plot(time[:T], np.array(plan_log["cmd_tgt"])[:T, 1], label='target', linestyle='--', color='black', linewidth=1)
    a.plot(time[:T], np.array(plan_log["cmd_opt"])[:T, 1], label='optimized', color='tab:orange', linewidth=1)
    a.set(xlabel='Time [s]', ylabel='[m/s]', title='$v_y$')
    a.set_yticks(np.arange(0, 2.25, 0.5))
    a.set_xticks(np.arange(0, 11, 3))
    a.grid(linestyle='--', linewidth=0.5)

    # plot base vel yaw
    a = axs[2]

    # Set border
    a.spines['top'].set_linewidth(0.5)
    a.spines['right'].set_linewidth(0.5)
    a.spines['bottom'].set_linewidth(0.5)
    a.spines['left'].set_linewidth(0.5)

    a.plot(time[:T], np.array(plan_log["cmd_tgt"])[:T, 2], label='target', linestyle='--', color='black', linewidth=1)
    a.plot(time[:T], np.array(plan_log["cmd_opt"])[:T, 2], label='optimized', color='tab:orange', linewidth=1)
    a.set(xlabel='Time [s]', ylabel='[rad/s]', title='$\omega_z$')
    a.set_yticks(np.arange(0, 0.6, 0.2))
    a.set_xticks(np.arange(0, 11, 3))
    a.grid(linestyle='--', linewidth=0.5)

    # Set legand location right
    axs[2].legend(loc='lower right')

def plot_rp():
    nb_rows = 2
    nb_cols = 1
    fig, axs = plt.subplots(nb_rows, nb_cols)
    # Title
    # fig.suptitle('Robot Orientation')


    # Wrap angles
    plan_log["roll"] = (np.mod(np.array(plan_log["roll"]).reshape(-1, 1) + np.pi, 2*np.pi) - np.pi)*180/np.pi
    plan_log["pitch"] = (np.mod(np.array(plan_log["pitch"]).reshape(-1, 1) + np.pi, 2*np.pi) - np.pi)*180/np.pi

    policy_log["roll"] = (np.mod(np.array(policy_log["roll"]).reshape(-1, 1) + np.pi, 2*np.pi) - np.pi)*180/np.pi
    policy_log["pitch"] = (np.mod(np.array(policy_log["pitch"]).reshape(-1, 1) + np.pi, 2*np.pi) - np.pi)*180/np.pi


    # plot roll
    a = axs[0]

    # Set border
    a.spines['top'].set_linewidth(0.5)
    a.spines['right'].set_linewidth(0.5)
    a.spines['bottom'].set_linewidth(0.5)
    a.spines['left'].set_linewidth(0.5)

    a.plot(time[:T], np.array(plan_log["roll"])[:T, 0], label='planning', color='tab:green', linewidth=1.5)
    a.plot(time[:T], np.array(policy_log["roll"])[:T, 0], label='no planning', color='tab:red', linewidth=1.5)
    a.set(ylabel='Roll [deg]')
    a.set_yticks(np.arange(-15, 31, 15))
    # a.set_xticks(np.arange(0, 10, 1))
    a.grid(linestyle='--', linewidth=0.5)

    # plot pitch
    a = axs[1]

    # Set border
    a.spines['top'].set_linewidth(0.5)
    a.spines['right'].set_linewidth(0.5)
    a.spines['bottom'].set_linewidth(0.5)
    a.spines['left'].set_linewidth(0.5)

    a.plot(time[:T], np.array(plan_log["pitch"])[:T, 0], label='planning', color='tab:green', linewidth=1.5)
    a.plot(time[:T], np.array(policy_log["pitch"])[:T, 0], label='no planning', color='tab:red', linewidth=1.5)
    a.set(xlabel='Time [s]', ylabel='Pitch [deg]')
    a.set_yticks(np.arange(-15, 31, 15))
    # a.set_xticks(np.arange(0, 10, 1))
    a.grid(linestyle='--', linewidth=0.5)

    # Set legand location right
    axs[0].legend(loc='lower right')


def plot_actions():
    nb_rows = 3
    nb_cols = 4
    fig, axs = plt.subplots(nb_rows, nb_cols)

    # Title
    fig.suptitle('Actions')
    # plot all actions

    for leg_index, leg_name in enumerate(["FL", "FR", "RL", "RR"]):
        for joint_index, joint_name in enumerate(["Hip", "Thigh", "Calf"]):
            a = axs[joint_index, leg_index]
            a.plot(time[:T], np.array(plan_log["actions_opt"])[:T, leg_index*3+joint_index],
                    label='planning', color='tab:green')
            a.plot(time[:T], np.array(policy_log["actions_pi"])[:T, leg_index*3+joint_index],
                    label='no planning', color='tab:red')
            a.set(xlabel='time [s]', ylabel=f'{leg_name} {joint_name}')

    # Set legand location middle right
    axs[1, 3].legend(loc='center right')


plot_joint_pos()
# plot_commands()
# plot_rp()
# plot_actions()




plt.show()

import pickle
import matplotlib.pyplot as plt
import numpy.linalg as alg 
import numpy as np

file1_path = '/home/stoch-lab/aditya-shirwatkar/HIMLoco/legged_gym/logs/more_noise_height_go1/Jun27_17-59-07_exp10/performance/'

file2_path = '/home/stoch-lab/aditya-shirwatkar/HIMLoco/legged_gym/logs/more_noise_height_go1/Jun23_21-08-37_/performance/'
# file2_path = '/home/stoch-lab/aditya-shirwatkar/HIMLoco/legged_gym/logs/rough_go1/Jun19_16-38-22_/performance/'
# file2_path = '/home/stoch-lab/aditya-shirwatkar/HIMLoco/legged_gym/logs/rough_go1/Jun17_16-25-54_/performance/'

def preprocess_dones(dict1):
    dict1['dones'] = np.roll(dict1['dones'], -1, axis=0)

    for i in range(dict1['dones'].shape[1]):
        flag = 1
        for j in range(dict1['dones'].shape[0]):
             dict1['dones'][j][i] = dict1['dones'][j][i] * flag
             if(dict1['dones'][j][i]==1):
               flag = 0                  



for terrain in ['plane', 'stair']:

    file1 = open(file1_path+'performance'+terrain+'.pkl','rb')
    file2 = open(file2_path+'performance'+terrain+'.pkl','rb')

    dict1 = pickle.load(file1)
    dict2 = pickle.load(file2)
    

    for key in dict1.keys():
        # print(np.array(dict1[key]).shape)
        dict1[key] = np.array(dict1[key])
        # print(key)
        # print(dict1[key].shape)
    for key in dict2.keys():
        dict2[key] = np.array(dict2[key])
    


    print("Terrain ::", terrain)

    print("X-Velocity Comparison:")
    print(alg.norm(dict1['base_vel_x'] - dict1['command_x'], axis=0).mean())
    print(alg.norm(dict2['base_vel_x'] - dict2['command_x'], axis=0).mean())

    print("Y-Velocity Comparison:")
    print(alg.norm(dict1['base_vel_y'] - dict1['command_y'], axis=0).mean())
    print(alg.norm(dict2['base_vel_y'] - dict2['command_y'], axis=0).mean())

    print("Yaw Comparison:")
    print(alg.norm(dict1['base_vel_yaw'] - dict1['command_yaw'], axis=0).mean())
    print(alg.norm(dict2['base_vel_yaw'] - dict2['command_yaw'], axis=0).mean())

    print("Contact force Comparision:")

    print(alg.norm(dict1['contact_forces'],axis=-1).sum(axis=-1).sum(axis=0).mean(axis=-1))
    print(alg.norm(dict2['contact_forces'],axis=-1).sum(axis=-1).sum(axis=0).mean(axis=-1))

    print("Reset Comparison:")
    print(dict1['dones'].sum(axis=0).mean())
    print(dict2['dones'].sum(axis=0).mean())

    print("Distance Comparision:")    
    # print(dict1['dones'])
    preprocess_dones(dict1)
    preprocess_dones(dict2)

    print((dict1['distance']*dict1['dones']).sum())
    print((dict2['distance']*dict2['dones']).sum())

    
    print("\n\n")
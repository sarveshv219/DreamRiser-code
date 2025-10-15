import json

import torch
import os
import numpy as np

# folder_pth = r'/media/sarvesh/leg_gyms/HIMLoco-Barrier/legged_gym/datasets/stoch3'
# folder_pth = r'/media/sarvesh/leg_gyms/HIMLoco-Barrier/legged_gym/datasets/aliengo'
folder_pth = r'/media/manan-arora/leg_gyms/HIMLoco-Barrier/legged_gym/datasets/a1'
# folder_pth = r'/media/sarvesh/leg_gyms/HIMLoco-Barrier/legged_gym/datasets/minicheetah'

fn = "2.json"

class Datagen(object):
    def __init__(self):
        return

    def write_into_json_base(self, data):
        json_data = {
            "robot_agnostic_data": data,
        }
        file_pth = os.path.join(folder_pth, fn)
        with open(file_pth, 'w') as f:
            json.dump(json_data, fp=f, indent=4)

    def record_plots(self, data, name, terrain_type="slopes"):
        fn = os.path.join(plots_folder, terrain_type, name)
        with open(fn, 'w', encoding='utf-8') as file:
            json.dump(data, file, indent=4)

        return










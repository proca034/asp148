import json, os
import random
import numpy as np
from tqdm import tqdm

def get_instance(fp):
    for json_file_name in os.listdir(fp):
        with open(os.path.join(fp, json_file_name)) as json_file:
            json_data = json.load(json_file)['data']
            for (subtitle, landmarks) in json_data.items():
                return landmarks

def extract_random(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)
        items = list(data['data'].items())
        subtitle, landmarks = random.choice(items)
        print(f'subtitle: {subtitle}')
        
        while input("Accept? ").lower() != "y":
            subtitle, landmarks = random.choice(items)
            print(f'subtitle: {subtitle}')

    with open(file_path, "w") as f:
        json.dump({"data": {subtitle: landmarks}}, f, indent=4)

vlab_fp = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\vlab_landmarks"
vscode_fp = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\landmarks"

for json_file_name in tqdm(os.listdir(vlab_fp)):
    if json_file_name not in os.listdir(vscode_fp):
        with open(os.path.join(vlab_fp, json_file_name)) as json_file:
            json_data = json.load(json_file)['data']
            for (subtitle, landmarks) in json_data.items():
                landmarks = np.array(landmarks)
                if landmarks.shape != (0,):
                    json_data[subtitle] = np.squeeze(landmarks, axis=1).tolist()
        with open(os.path.join(vscode_fp, json_file_name), "w+") as json_file:
            json.dump(json_data, json_file, indent=4)
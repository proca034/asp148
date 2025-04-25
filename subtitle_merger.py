import json, webvtt, os
from datetime import datetime
from tqdm import tqdm

def get_subtitle_data(file_name):
    sign_aligned = 'D:\\bobsl_aligned_subtitles\\v1.4\\manual_annotations\\signing_aligned_subtitles'
    audio_aligned = 'D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned'

    file_name = file_name.replace(".json", ".vtt")
    dir_path = sign_aligned if file_name in os.listdir(sign_aligned) else audio_aligned

    return [[sub.text, sub.start, sub.end] for sub in webvtt.read(os.path.join(dir_path, file_name))]


def time_difference(timestamp1, timestamp2):
    if isinstance(timestamp1, float):
        return timestamp2 - timestamp1
    time_format = "%H:%M:%S.%f"
    return abs((datetime.strptime(timestamp2, time_format) - datetime.strptime(timestamp1, time_format)).total_seconds())

def merge_subtitles(dir):
    # Merge subtitles with similar timestamps

    for json_file_name in tqdm(os.listdir(dir)):
        with open(os.path.join(dir, json_file_name), "r") as json_file:
            subtitles = json.load(json_file)
            merged_subs = {}
            keys = list(subtitles.keys())
            i = 0
            
            while i+1 < len(keys):
                current_key = keys[i]
                current_data = subtitles[current_key]
                next_key = keys[i + 1]
                next_data = subtitles[next_key]

                # input(f"""Comparing: subtitles['{current_key}']: ("timestamps": {current_data["timestamps"]})
                    #   subtitles['{next_key}']: ("timestamps": {next_data["timestamps"]})""")
                
                # Check whether the time difference in timestamps is low enough to merge (<= 1s)
                # and ensure that we don't capture unsigned subtitles
                while "[NOT-SIGNED]" not in current_key and "[NOT-SIGNED]" not in next_key and time_difference(current_data["timestamps"][1], next_data["timestamps"][0]) <= 1:
                    # input("All conditions met, merging!")
                    current_key += " " + next_key
                    current_data["timestamps"][1] = next_data["timestamps"][1]
                    current_data["landmarks"].extend(next_data["landmarks"])

                    # input(f'current_key: "{current_key}", timestamps: {current_data["timestamps"]}')

                    del keys[i + 1]
                    del subtitles[next_key]

                    try:
                        next_key = keys[i + 1]
                        next_data = subtitles[next_key]
                    except IndexError as e:
                        next_key = "[NOT-SIGNED]"
                
                merged_subs[current_key] = current_data
                i += 1
            
        with open("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\merged_aligned_timestamps\\"+json_file_name, "w") as json_save_file:
            json.dump(merged_subs, json_save_file, indent=4)

def merge_aligned_subtitles(files):
    # Merge subtitles with similar timestamps

    subtitle_dir = "D:\\bobsl_v1_4_auto_signing_aligned_subtitles_auto_sat_aligned\\bobsl\\v1.4\\automatic_annotations\\signing_aligned_subtitles\\auto_sat_aligned"

    for json_file_name in tqdm(files):
        # print(f'Merging {json_file_name}')
        with open(json_file_name, "r") as json_file:
            captions = json.load(json_file)['data']
            fname = json_file_name.split("\\")[-1]
            if os.path.exists("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\merged_aligned_timestamps_new\\"+fname):
                pass
                
            if isinstance(captions, dict):
                pass
                # merged_subs = []
                # keys = list(captions.keys())
                # i = 0
                
                # while i+1 < len(keys):
                #     current_key = keys[i]
                #     current_data = captions[current_key]
                #     next_key = keys[i + 1]
                #     next_data = captions[next_key]

                #     # input(f"""Comparing: captions['{current_key}']: ("timestamps": {current_data["timestamps"]})
                #         #   captions['{next_key}']: ("timestamps": {next_data["timestamps"]})""")
                    
                #     # Check whether the time difference in timestamps is low enough to merge (<= 1s)
                #     # and ensure that we don't capture unsigned captions
                #     while "[NOT-SIGNED]" not in current_key and "[NOT-SIGNED]" not in next_key and time_difference(current_sub[1], next_data["timestamps"][0]) <= 1:
                #         # input("All conditions met, merging!")
                #         current_key += " " + next_key
                #         current_data["timestamps"][1] = next_data["timestamps"][1]
                #         current_data["landmarks"].extend(next_data["landmarks"])

                #         # input(f'current_key: "{current_key}", timestamps: {current_data["timestamps"]}')

                #         del keys[i + 1]
                #         del captions[next_key]

                #         try:
                #             next_key = keys[i + 1]
                #             next_data = captions[next_key]
                #         except IndexError as e:
                #             next_key = "[NOT-SIGNED]"
                    
                #     merged_subs.append({
                #         'subtitle': current_key,
                #         'timestamps': current_data['timestamps'],
                #         'landmarks': current_data['landmarks']
                #     })
                #     i += 1
            else:
                # captions = captions['data']
                merged_subs = []
                i = 0
                
                while i+1 < len(captions):
                    current_caption = captions[i]
                    next_caption = captions[i+1]
                    
                    while "[NOT-SIGNED]" not in current_caption['subtitle'] and "[NOT-SIGNED]" not in next_caption['subtitle'] and time_difference(current_caption["timestamps"][1], next_caption["timestamps"][0]) <= 1:
                        current_caption['subtitle'] += " " + next_caption['subtitle']
                        current_caption["timestamps"][1] = next_caption["timestamps"][1]
                        current_caption["landmarks"].extend(next_caption["landmarks"])

                        del captions[i + 1]
                        try:
                            next_caption = captions[i + 1]
                        except IndexError as e:
                            next_caption['subtitle'] = "[NOT-SIGNED]"
                    
                    merged_subs.append(current_caption)
                    i += 1
            
        with open("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\merged_aligned_timestamps_new\\"+fname, "w") as json_save_file:
            json.dump(merged_subs, json_save_file, indent=4)


def add_timestamps(dir):
    for json_file_name in tqdm(os.listdir(dir)):
        # input(f'PROCESSING {json_file_name}')
        new_json = {}
        subtitle_data = get_subtitle_data(json_file_name)
        with open(os.path.join(dir, json_file_name)) as json_file:
            json_data = json.load(json_file)
            delta = 0
            for (i, (subtitle, landmarks)) in tqdm(enumerate(json_data['data'].items())):
                while subtitle_data[i+delta][0] != subtitle:
                    # input(f'MISMATCH! {subtitle_data[i+delta][0]} != {subtitle}')
                    delta += 1
                # else:
                    # print(f'Updating JSON! timestamps: {subtitle_data[i+delta][1]}-{subtitle_data[i+delta][2]}')
                new_json[subtitle] = {
                    'timestamps':[subtitle_data[i+delta][1], subtitle_data[i+delta][2]],
                    'landmarks': landmarks
                    }
            with open(os.path.join("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\updated_aligned_landmarks", json_file_name), "w") as f:
                json.dump(new_json, f, indent=4)

import csv
with open('data/training_files.csv') as csv_file:
    r = csv.reader(csv_file)
    training_files = [row[0] for row in r if len(row) > 0]

merge_aligned_subtitles(training_files)
# add_timestamps("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\aligned_landmarks")
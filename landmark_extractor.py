import mediapipe as mp
import cv2
import os
import json, re, csv
import numpy as np

import time
import keyboard

from tqdm import tqdm

from preprocessing.process_landmarks import handle_landmarks

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Helper function to parse VTT timestamp to seconds
def vtt_time_to_seconds(vtt_time):
    """Convert VTT time format (HH:MM:SS.MS) to seconds"""
    time_parts = re.match(r"(\d+):(\d+):(\d+)\.(\d+)", vtt_time)
    if time_parts:
        hours, minutes, seconds, milliseconds = map(int, time_parts.groups())
        total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000
        return total_seconds
    return 0

def parse_vtt(vtt_file_path):
    """Parse the VTT subtitle file to extract timestamps and text"""
    subtitles = []
    with open(vtt_file_path, 'r') as vtt_file:
        content = vtt_file.read()
        # Regular expression to match subtitle block format
        pattern = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3}) --> (\d{2}:\d{2}:\d{2}\.\d{3})\s*(.*?)\s*(?=\n\d|\Z)", re.DOTALL)
        for match in pattern.finditer(content):
            start_time = vtt_time_to_seconds(match.group(1))
            end_time = vtt_time_to_seconds(match.group(2))
            text = match.group(3).replace("\n", " ")  # Combine multi-line subtitle text
            subtitles.append((start_time, end_time, text))
    return subtitles

video_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"
subtitle_path = "D:\\bobsl_v1_4_auto_signing_aligned_subtitles_auto_sat_aligned\\bobsl\\v1.4\\automatic_annotations\\signing_aligned_subtitles\\auto_sat_aligned"
step = 1

with open(os.path.join('data', 'data_split.csv'), "r") as csv_file:
    reader = csv.reader(csv_file)
    next(reader)    
    training_files = [row[0] for row in reader]

print(training_files[30:200])

# with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
#     for video_file in training_files[::-1]:
#         video_file = video_file.replace(".vtt", ".mp4")
#         print(f'Processing {video_file}')

#         json_file_name = video_file.replace(".mp4", ".json")
#         if json_file_name in os.listdir('data/aligned_landmarks') or json_file_name in os.listdir('data/old_aligned_landmarks'):
#             continue

#         input_sequence = []
#         cap = cv2.VideoCapture(os.path.join(video_path, video_file))

#         subtitle_file = os.path.join(subtitle_path, video_file.replace(".mp4", ".vtt"))
#         if not os.path.exists(subtitle_file):
#             print(f"No subtitles found at {subtitle_file}. Skipping video.")
#             continue
#         subtitles = parse_vtt(subtitle_file)
        
#         video_data = {"data": []}

#         if not cap.isOpened():
#             print("Error: Could not open video file.")
#             continue
        
#         frame_rate = cap.get(cv2.CAP_PROP_FPS)
#         frame_start = 0
#         frame_end = 0
#         input_sequence = []

#         for subtitle_start, subtitle_end, subtitle_text in tqdm(subtitles):
#             frame_start = int(subtitle_start * frame_rate)
#             frame_end = int(subtitle_end * frame_rate)

#             input_sequence = []
            
#             # Loop through frames to get landmarks within the subtitle's time window
#             cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
#             while cap.isOpened():
#                 if keyboard.is_pressed('ctrl + alt + p'):
#                     input("Processing paused, press ENTER to resume processing")

#                 frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
#                 if frame_number > frame_end:
#                     break

#                 ret, frame = cap.read()
#                 if not ret:
#                     break

#                 image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#                 results = holistic.process(image)
#                 landmark_vector = handle_landmarks(results)

#                 input_sequence.append(landmark_vector.numpy()[0])
#                 # input_sequence.append(landmark_vector)
            
#             video_data["data"].append({
#                 "subtitle": subtitle_text,
#                 "timestamps": [subtitle_start, subtitle_end],
#                 "landmarks": input_sequence
#             })
        
#         cap.release()

#         landmarks_file = f'D:/Backup data/aligned_landmarks/{json_file_name}'
#         os.makedirs(os.path.dirname(landmarks_file), exist_ok=True)
#         with open(landmarks_file, "w") as json_file:
#             json.dump(video_data, json_file, indent=4, default=lambda x: x.tolist() if hasattr(x, "tolist") else x)



# 40 processed so far
import os
import mediapipe as mp
from tqdm import tqdm
import webvtt
import json
import cv2
import re
from tqdm import tqdm

from preprocessing.process_landmarks import handle_landmarks

def time_to_seconds(time_str):
    time_parts = re.match(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})", time_str)
    if time_parts:
        hours, minutes, seconds, milliseconds = map(int, time_parts.groups())
        total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000
        return total_seconds
    else:
        raise ValueError(f"Invalid time format: {time_str}")

def extract_gap(video_path, start, end):
    start = time_to_seconds(start)
    end = time_to_seconds(end)

    cap = cv2.VideoCapture(video_path)
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    frame_start = 0
    frame_end = 0
    input_sequence = []

    frame_start = int(start * frame_rate)
    frame_end = int(end * frame_rate)

    input_sequence = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    while cap.isOpened():
        frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if frame_number > frame_end:
            break

        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        landmark_vector = handle_landmarks(results)

        input_sequence.append(landmark_vector.numpy()[0])
    cap.release()

    return input_sequence

landmark_path = "data\\landmarks"
subtitle_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
missing_landmark_path = "data\\missing_landmarks"
video_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"

with open("D:\\processed_vlab_files.csv", "r") as csv_file:
    vlab_files = {file.strip() for file in csv_file}

with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    landmark_files = os.listdir(landmark_path)
    i = 0
    for json_file in landmark_files:
        if json_file not in vlab_files:
            if json_file not in os.listdir('data\\missing_landmarks'):
                video_file = os.path.join(video_path, json_file.replace(".json", ".mp4"))
                landmark_data = {"data": {}}
                previous_sub = type('sub', (), {'end': '00:00:00.000'})
                
                for sub in tqdm(webvtt.read(os.path.join(subtitle_path, json_file.replace(".json", ".vtt")))):
                    if sub.start != previous_sub.end:
                        landmark_data["data"][previous_sub.end + ' - ' + sub.start] = extract_gap(video_file, previous_sub.end, sub.start)
                    previous_sub = sub
                with open(os.path.join(missing_landmark_path, json_file), "w") as json_file:
                    json.dump(landmark_data, json_file, indent=4, default=lambda x: x.tolist() if hasattr(x, "tolist") else x)
            i += 1
            print(f'{i}/{len(landmark_files)-len(vlab_files)} files processed!')
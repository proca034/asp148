import mediapipe as mp
import cv2
import os
import json, re, csv
import numpy as np
import webvtt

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

def time_to_frame(time):
    return int(vtt_time_to_seconds(time) * frame_rate)

video_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"
# subtitle_path = "D:\\bobsl\\v1.4\\manual_annotations\\signing_aligned_subtitles"
subtitle_path = "D:\\bobsl_v1_4_auto_signing_aligned_subtitles_auto_sat_aligned\\bobsl\\v1.4\\automatic_annotations\\signing_aligned_subtitles\\auto_sat_aligned"
step = 1
i = len(os.listdir('data/aligned_landmarks'))
# aligned_subtitles = os.listdir("D:\\bobsl\\v1.4\\manual_annotations\\signing_aligned_subtitles")
aligned_subtitles = os.listdir(subtitle_path)

with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    for subtitle_file in aligned_subtitles:
        video_file = subtitle_file.replace(".vtt", ".mp4")
        if video_file not in os.listdir("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\missing_landmarks"):
            print(f'Processing {video_file}')

            input_sequence = []
            cap = cv2.VideoCapture(os.path.join(video_path, video_file))

            subtitles = webvtt.read(os.path.join(subtitle_path, subtitle_file))
            
            video_data = {"data": {}}

            if not cap.isOpened():
                print("Error: Could not open video file.")
                continue
            
            frame_rate = cap.get(cv2.CAP_PROP_FPS)
            frame_start = 0
            frame_end = 0
            input_sequence = []

            for sub in tqdm(subtitles):
                [frame_start, frame_end] = list(map(time_to_frame, [sub.start, sub.end]))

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
                
                video_data["data"][sub.text] = input_sequence
            
            cap.release()

            landmarks_file = f'data/new_aligned_landmarks/{video_file.replace('.mp4', '.json')}'
            # TODO: these should not rly by seperate, but for ease they are
            os.makedirs(os.path.dirname(landmarks_file), exist_ok=True)
            with open(landmarks_file, "w") as json_file:
                json.dump(video_data, json_file, indent=4, default=lambda x: x.tolist() if hasattr(x, "tolist") else x)
        i += 1
        print(f'Processed {i}/{len(aligned_subtitles)} files')
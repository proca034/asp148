import os
import mediapipe as mp
from tqdm import tqdm
import webvtt
import json
import cv2
import re
from tqdm import tqdm
from datetime import datetime
from itertools import chain
import math
import numpy as np

from preprocessing.process_landmarks import handle_landmarks

def time_to_seconds(time_str):
    time_parts = re.match(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})", time_str)
    if time_parts:
        hours, minutes, seconds, milliseconds = map(int, time_parts.groups())
        total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000
        return total_seconds
    else:
        raise ValueError(f"Invalid time format: {time_str}")

def extract_gap(holistic, video_path, start, end):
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

        input_sequence.append(landmark_vector.tolist())
    cap.release()

    return input_sequence

def get_video_metadata(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}.")
        return None, None

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    duration = frames / fps

    cap.release()
    return frames, fps, duration

def reformat_landmarks(holistic, json_file_name):
    # Some subtitles may have been lost when the landmarks were saved in a dictionary
    # This function adds the missing subtitles and their landmarks to the json file

    landmark_dir = "data\\landmarks"
    subtitles_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
    video_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"
    fixed_path = "data\\fixed_misaligned_landmarks"

    subtitles = webvtt.read(os.path.join(subtitles_path, json_file_name.replace(".json", ".vtt")))
    landmark_file = list(json.load(open(os.path.join(landmark_dir, json_file_name)))["data"].items())

    updated_landmarks = []
    delta = 0

    for i in range(len(subtitles)):
        sub = subtitles[i]
        if (i-delta) >= len(landmark_file) or landmark_file[i-delta][0] != sub.text:
            updated_landmarks.append({
                'subtitle': sub.text,
                'timestamps': [sub.start, sub.end],
                'landmarks': extract_gap(holistic,
                                        os.path.join(video_path, json_file_name.replace(".json", ".mp4")),
                                        sub.start,
                                        sub.end)
            })
            delta += 1
        else:
            updated_landmarks.append({
                'subtitle': sub.text,
                'timestamps': [sub.start, sub.end],
                'landmarks': landmark_file[i-delta][1]
            })
    frames, fps = get_video_metadata(os.path.join(video_path, json_file_name.replace(".json", ".mp4")))
    with open(os.path.join(fixed_path, json_file_name), "w") as json_file:
        json.dump({"data": updated_landmarks,
                    'frames': frames,
                    'fps': fps,
                    'duration': frames / fps}, json_file, indent=4)#, default=lambda x: x.tolist() if hasattr(x, "tolist") else x)

def fill_missing_landmarks(holistic, json_file):
    # Fetches the missing landmarks for the subtitles of videos that are audio-aligned
    subtitle_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
    missing_landmark_path = "data\\missing_landmarks"
    video_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"

    with open("D:\\processed_vlab_files.csv", "r") as csv_file:
        vlab_files = {file.strip() for file in csv_file}

    if json_file not in vlab_files:
        if json_file not in os.listdir('data\\missing_landmarks'):
            video_file = os.path.join(video_path, json_file.replace(".json", ".mp4"))
            landmark_data = {"data": {}}
            previous_sub = type('sub', (), {'end': '00:00:00.000'})
            
            for sub in tqdm(webvtt.read(os.path.join(subtitle_path, json_file.replace(".json", ".vtt")))):
                if sub.start != previous_sub.end:
                    landmark_data["data"][previous_sub.end + ' - ' + sub.start] = extract_gap(holistic, video_file, previous_sub.end, sub.start)
                previous_sub = sub
            with open(os.path.join(missing_landmark_path, json_file), "w") as json_file:
                json.dump(landmark_data, json_file, indent=4, default=lambda x: x.tolist() if hasattr(x, "tolist") else x)

def timestamp_to_index(timestamp, fps=25):
    time_parts = re.match(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})", timestamp)
    if time_parts:
        hours, minutes, seconds, milliseconds = map(int, time_parts.groups())
        total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000
        return int(total_seconds * fps)

def landmark_size_diff(start, end, landmarks, fps=25):
    start = timestamp_to_index(start, fps)
    end = timestamp_to_index(end, fps)
    return abs(end - start - len(landmarks))

def merge_missing_landmarks(json_file_name):
    landmark_dir = "data\\fixed_misaligned_landmarks"
    missing_landmark_dir = "data\\missing_landmarks"
    subtitles_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
    aligned_subtitles_path = "D:\\bobsl_v1_4_auto_signing_aligned_subtitles_auto_sat_aligned\\bobsl\\v1.4\\automatic_annotations\\signing_aligned_subtitles\\auto_sat_aligned"

    merged_landmark_dir = "data\\aligned_landmarks"
    all_landmark_dir = "data\\full_landmarks"

    vtt_file_name = json_file_name.replace(".json", ".vtt")
    if vtt_file_name in os.listdir(subtitles_path) and vtt_file_name in os.listdir(aligned_subtitles_path):
        #unaligned_subtitles = {s.text: s for s in webvtt.read(os.path.join(subtitles_path, vtt_file_name))}
        aligned_subtitles = webvtt.read(os.path.join(aligned_subtitles_path, vtt_file_name))

        landmark_gaps = json.load(open(os.path.join(missing_landmark_dir, json_file_name)))["data"]
        unaligned_landmarks = json.load(open(os.path.join(landmark_dir, json_file_name)))

        merged_landmarks = []
        previous_sub = type('sub', (), {'end': '00:00:00.000'})
        print("Merging missing landmarks")
        for subtitle_data in tqdm(unaligned_landmarks['data']):
            subtitle, timestamps, landmarks = subtitle_data.values()
            if previous_sub.end != timestamps[0]:
                missing_landmarks = landmark_gaps.get(previous_sub.end + ' - ' + timestamps[0])
                n = landmark_size_diff(previous_sub.end, timestamps[0], missing_landmarks, unaligned_landmarks['fps'])
                # if n > 1:
                #     print(f'a. n = {n}')
                # missing_landmarks.extend(missing_landmarks[-n:].copy())
                merged_landmarks.extend(missing_landmarks[:-n])
                # merged_landmarks.extend(missing_landmarks)

                # print(f'Expected: {timestamp_to_index(timestamps[0], unaligned_landmarks["fps"])}')
                # input(f'Actual: {len(merged_landmarks)}')
            previous_sub = type('sub', (), {
                'text': subtitle,
                'start': timestamps[0],
                'end': timestamps[1],
                'landmarks': landmarks
                })()
            n = landmark_size_diff(timestamps[0], timestamps[1], landmarks, unaligned_landmarks['fps'])
            # if n > 1:
            #     print(f'b. n = {n}')
            # landmarks.extend(landmarks[-n:].copy())
            merged_landmarks.extend(landmarks[:-n])
            # merged_landmarks.extend(landmarks)

        print(f"unaligned_landmarks['frames']: {unaligned_landmarks['frames']}")
        input(f"unaligned_landmarks['frames'] - timestamp_to_index(subtitle_data['timestamps'][1], unaligned_landmarks['fps']): {unaligned_landmarks['frames'] - timestamp_to_index(subtitle_data['timestamps'][1], unaligned_landmarks['fps'])}")

        end_frames = unaligned_landmarks['frames'] - timestamp_to_index(subtitle_data['timestamps'][1], unaligned_landmarks['fps'])
        print(f'Expected + end_frames: {timestamp_to_index(timestamps[1], unaligned_landmarks["fps"]) + end_frames}')
        input(f'Actual + end_frames: {len(merged_landmarks) + end_frames}')

        # merged_landmarks = list(chain.from_iterable(merged_landmarks)) # flatten the list

        print(f'len(merged_landmarks): {len(merged_landmarks)}')
        print(f'end_frames = {(unaligned_landmarks['duration'] * unaligned_landmarks['fps']) - timestamp_to_index(subtitle_data['timestamps'][1], unaligned_landmarks['fps'])}')
        input(f'total_frames: {unaligned_landmarks["frames"]}')

        #TODO: inefficient, fix later
        for i in range(len(merged_landmarks)):
            n = np.array(merged_landmarks[i]) 
            if n.shape == (1, 300):
                merged_landmarks[i] = n.squeeze(axis=0).tolist()

        with open(os.path.join(all_landmark_dir, json_file_name), "w") as json_file:
            json.dump({
                    "data": merged_landmarks,
                }, json_file, indent=4)

        # previous_sub = type('sub', (), {'end': '00:00:00.000'})
        # for subtitle_data in unaligned_landmarks['data']:
        #     subtitle, timestamps, landmarks = subtitle_data.values()
        #     if previous_sub.end != timestamps[0]:
        #         print(len(missing_landmarks.get(previous_sub.end + ' - ' + timestamps[0])))
        #         # print(len(subtitle_data['landmarks']))
        #         input(timestamp_to_index(subtitle_data['timestamps'][0], unaligned_landmarks['fps']) - timestamp_to_index(previous_sub.end, unaligned_landmarks['fps']))
        #     previous_sub = type('sub', (), {
        #         'text': subtitle,
        #         'start': timestamps[0],
        #         'end': timestamps[1],
        #         'landmarks': landmarks
        #         })()
        # print(f'len(merged_landmarks): {len(merged_landmarks)}')
        # print(f'total_frames: {unaligned_landmarks["frames"]}')
        # print(f'difference: {unaligned_landmarks["frames"] - len(merged_landmarks)}')
        # print(f'top missing: {unaligned_landmarks["frames"]- timestamp_to_index(subtitle_data['timestamps'][1], unaligned_landmarks['fps'])}')
        # print(f'# subtitles: {len(unaligned_landmarks['data'])}')
        # print(f'missing/subtitles = {(unaligned_landmarks["frames"] - len(merged_landmarks))/len(unaligned_landmarks["data"])}')
        # input()

        aligned_landmarks = []
        for sub in tqdm(aligned_subtitles):
            aligned_landmarks.append({
                "subtitle": sub.text,
                "timestamps": [sub.start, sub.end],
                "landmarks": merged_landmarks[timestamp_to_index(sub.start, unaligned_landmarks['fps']) : timestamp_to_index(sub.end, unaligned_landmarks['fps'])]
            })

        with open(os.path.join(merged_landmark_dir, json_file_name), "w") as json_file:
            json.dump({
                    "data": aligned_landmarks,
                    "duration": unaligned_landmarks['duration'],
                    "fps": unaligned_landmarks['fps'],
                    "frames": unaligned_landmarks['frames']
                }, json_file, indent=4)
        print("Data written to merged")
        
def add_video_metadata():
    fixed_path = "data\\fixed_misaligned_landmarks"
    video_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"

    for json_file_name in tqdm(os.listdir(fixed_path)):
        try:
            with open(os.path.join(fixed_path, json_file_name), "r") as json_file:
                data = json.load(json_file)
            
            if not data.get("fps"):
                video_file = os.path.join(video_path, json_file_name.replace(".json", ".mp4"))

                cap = cv2.VideoCapture(video_file)
                if not cap.isOpened():
                    print(f"Error: Could not open video file {video_file}.")
                    continue
                
                data["frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                data["fps"] = int(cap.get(cv2.CAP_PROP_FPS))
                data["duration"] = data["frames"] / data["fps"]

                cap.release()

                with open(os.path.join(fixed_path, json_file_name), "w") as json_file:
                    json.dump(data, json_file, indent=4)
        except Exception as e:
            print(f"Error processing {json_file_name}: {e}")
            continue


# def parse_timestamp(timestamp: str) -> float:
#     """Converts HH:MM:SS.sss timestamp to seconds."""
#     time_obj = datetime.strptime(timestamp, "%H:%M:%S.%f")
#     return time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second + time_obj.microsecond / 1e6

# def count_frames_in_range(missing_landmarks, start, end):
#     """Counts frames in the given timestamp range from missing_landmarks."""
#     start_sec, end_sec = parse_timestamp(start), parse_timestamp(end)
    
#     count = 0
#     for timestamp_range, frames in missing_landmarks.get("data", {}).items():
#         range_start, range_end = map(str.strip, timestamp_range.split("-"))
#         range_start_sec, range_end_sec = parse_timestamp(range_start), parse_timestamp(range_end)
        
#         if range_start_sec >= start_sec and range_end_sec <= end_sec:
#             count += len(frames)
    
#     return count

# def compare_landmark_frames(landmark_file):
#     """Compares expected vs actual frame counts between subtitles."""
#     missing_path = os.path.join("data", "missing_landmarks", landmark_file)
#     fixed_path = os.path.join("data", "fixed_misaligned_landmarks", landmark_file)
    
#     with open(missing_path, "r") as f:
#         missing_landmarks = json.load(f)
    
#     with open(fixed_path, "r") as f:
#         fixed_landmarks = json.load(f)
    
#     fps = fixed_landmarks.get("fps", 30)  # Default FPS to 30 if missing
    
#     results = []
#     for segment in fixed_landmarks.get("data", []):
#         start, end = segment["timestamps"]
#         expected_frames = round((parse_timestamp(end) - parse_timestamp(start)) * fps)
#         actual_frames = count_frames_in_range(missing_landmarks, start, end)
        
#         results.append({
#             "subtitle": segment["subtitle"],
#             "start": start,
#             "end": end,
#             "expected_frames": expected_frames,
#             "actual_frames": actual_frames,
#             "difference": expected_frames - actual_frames
#         })
    
#     return results

def realign_landmarks():
    base_landmark_dir = "data\\landmarks"
    filled_path = "data\\fixed_misaligned_landmarks"
    missing_landmark_dir = "data\\missing_landmarks"
    aligned_path = "data\\aligned_landmarks"

    with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for landmark_file in tqdm(os.listdir(base_landmark_dir)):
            try:
                # if landmark_file not in os.listdir(filled_path):
                #     # Ensures the landmarks (i.e. are in filled_path = data\\fixed_misaligned_landmarks)
                #     # For files that had gaps produced before reformatting, the gaps are updated
                #     print(f'data\\fixed_misaligned_landmarks\\{landmark_file} does not exist, reformatting...')
                #     reformat_landmarks(holistic, landmark_file)
                #     print(f'Reformatting completed for {landmark_file}!')
                # else:
                #     print(f'data\\fixed_misaligned_landmarks\\{landmark_file} already exists...')
                # if landmark_file not in os.listdir(missing_landmark_dir):
                #     # Fills the missing landmarks of correctly filled subtitle landmarks
                #     # (i.e. are in missing_landmark_dir = data\\missing_landmarks)
                #     print(f'data\\missing_landmarks\\{landmark_file} does not exist, filling missing landmarks...')
                #     fill_missing_landmarks(holistic, landmark_file)
                #     print(f'Filling missing landmarks completed for {landmark_file}!')
                # else:
                #     print(f'data\\missing_landmarks\\{landmark_file} already exists...')
                
                
                
                # TODO: fix this
                if os.path.exists(os.path.join(filled_path, landmark_file)) and os.path.exists(os.path.join(missing_landmark_dir, landmark_file)):                    
                    # input(f'Processing {landmark_file}...')
                    if landmark_file not in os.listdir(aligned_path):
                        # Realigns the landmarks using the missing landmarks and correctly aligned subtitles
                        # (i.e. are in aligned_path = data\\aligned_landmarks)
                        print(f'data\\aligned_landmarks\\{landmark_file} does not exist, merging missing landmarks...')
                        merge_missing_landmarks(landmark_file)
                        print(f'Merging missing landmarks completed for {landmark_file}!')
                    else:
                        print(f'data\\aligned_landmarks\\{landmark_file} already exists...')
            except Exception as e:
                print(f"Error processing {landmark_file}: {e}")
                continue

# def check_missing_landmarks():
#     missing_landmark_dir = "data\\missing_landmarks"
#     filled_path = "data\\fixed_misaligned_landmarks"

#     for json_file_name in tqdm(os.listdir(filled_path)):
#         with open(os.path.join(filled_path, json_file_name), "r") as json_file:
#             data = json.load(json_file)["data"]
#         with open(os.path.join(missing_landmark_dir, json_file_name), "r") as json_file:
#             missing_data = json.load(json_file)["data"]

#         previous_sub = type('sub', (), {'end': '00:00:00.000'})
#         for sub in data:
#             if sub['timestamps'][0] != previous_sub.end:
#                 if (previous_sub.end + ' - ' + sub['timestamps'][0]) not in missing_data.keys():
#                     print(f"Missing landmarks for {json_file_name}: {previous_sub.end} - {sub['timestamps'][0]}")
#             previous_sub = type('sub', (), {
#                 'text': sub['subtitle'],
#                 'start': sub['timestamps'][0],
#                 'end': sub['timestamps'][1],
#                 'landmarks': sub['landmarks']
#                 })()

# fill_missing_landmarks()
# merge_missing_landmarks()
# reformat_landmarks()
# add_video_metadata()
realign_landmarks()
# check_missing_landmarks()
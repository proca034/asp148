import cv2
import numpy as np
import moviepy.editor as mp
from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip
import json
import re
import random
import os

def time_to_seconds(time_str):
    match = re.match(r"(\d+):(\d+):(\d+\.\d+)", time_str)
    if match:
        h, m, s = map(float, match.groups())
        return h * 3600 + m * 60 + s
    else:
        raise ValueError(f"Invalid time format: {time_str}")

def clip_landmarks(sub, video_path, output_path, confidence_threshold=0.5):
    start_time = sub['timestamps'][0]#time_to_seconds(sub['timestamps'][0])
    end_time = sub['timestamps'][1]#time_to_seconds(sub['timestamps'][1])
    print(f"Start time: {start_time}, End time: {end_time}")
    landmarks = np.array(sub['landmarks']).reshape(-1, 75, 4)  # Reshape into (frames, 75, 4)
    temp_clip_path = "temp_clip.mp4"
    print(f"Subtitle: '{sub['subtitle']}'")
    
    # Extract the clip using ffmpeg
    ffmpeg_extract_subclip(video_path, start_time, end_time, targetname=temp_clip_path)
    
    # Open the extracted clip
    cap = cv2.VideoCapture(temp_clip_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_idx >= landmarks.shape[0]:
            break
        
        # Extract all 75 landmarks for the current frame
        frame_landmarks = landmarks[frame_idx]
        for x, y, z, conf in frame_landmarks:
            # Scale landmarks to match frame size (assuming x, y are normalized [0,1])
            x_scaled = int(x * frame_width)
            y_scaled = int(y * frame_height)
            
            # Overlay landmarks if confidence is high enough
            if conf >= confidence_threshold:
                cv2.circle(frame, (x_scaled, y_scaled), 5, (0, 255, 0), -1)  # Green dot with radius 5
                
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    
    print(f"Processed video saved to {output_path}")

def full_video(video_path, output_path, landmarks, confidence_threshold=0.5):
    """
    Overlays landmarks on the entire video.
    
    :param video_path: Path to the input video
    :param output_path: Path to save the processed video
    :param landmarks: A numpy array of shape (frames, 75, 4) containing landmark positions and confidence scores
    :param confidence_threshold: Minimum confidence to overlay a landmark
    """
    landmarks = np.array(landmarks)
    # input(f'landmarks.shape: {landmarks.shape}')

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_idx >= landmarks.shape[0]:
            break
        
        # Extract all 75 landmarks for the current frame
        frame_landmarks = landmarks[frame_idx].reshape(75, 4)
        for x, y, z, conf in frame_landmarks:
            # Scale landmarks to match frame size (assuming x, y are normalized [0,1])
            x_scaled = int(x * frame_width)
            y_scaled = int(y * frame_height)
            
            # Overlay landmarks if confidence is high enough
            if conf >= confidence_threshold:
                cv2.circle(frame, (x_scaled, y_scaled), 5, (0, 255, 0), -1)  # Green dot with radius 5
                
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    
    print(f"Processed video saved to {output_path}")

# aligned_dir = "data/aligned_landmarks"
# file = "6288413230700153981.json"#random.choice(os.listdir(aligned_dir))
# with open(os.path.join(aligned_dir, file)) as f:
#     data = json.load(f)["data"]

# d = random.choice(data)#[:10])
# print(d['timestamps'])
# clip_landmarks(d, "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4\\"+file.replace(".json", ".mp4"), "data\\FINAL_TEST.mp4")


def clip(file_path, timestamps):
    """
    Extracts a segment from a video between start_time and end_time.

    :param file_path: Path to the input video file
    :param start_time: Start timestamp in 'HH:MM:SS.sss' format
    :param end_time: End timestamp in 'HH:MM:SS.sss' format
    :param output_path: Path to save the extracted video
    """
    def timestamp_to_seconds(t):
        h, m, s = t.split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)
    def get_output_path(file_path):
        base, ext = os.path.splitext(file_path)
        return f"{base}_extracted{ext}"

    start, end = list(map(timestamp_to_seconds, timestamps))

    with mp.VideoFileClip(file_path) as clip:
        new_clip = clip.subclip(start, end)
        new_clip.write_videofile(get_output_path(file_path), codec='libx264')

# clip("D:\\Commanding hands reference videos\\50 Easy Signs for Beginners in British Sign Language (BSL).mp4",
    #  ["00:00:21.440", "00:00:26.400"])

# with open('data/full_landmarks/5160709867081845390.json') as f:
#     landmarks = json.load(f)["data"]

# full_video("D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4\\5160709867081845390.mp4", "data\\FINAL_TEST.mp4", landmarks, confidence_threshold=0.5)

with open('data\\aligned_landmarks\\6033968630666861125.json') as f:
    data = json.load(f)["data"]

clip_landmarks(data[3],
               'D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4\\6033968630666861125.mp4',
               'data/output_video.mp4')

#sub, video_path, output_path, confidence_threshold=0.5
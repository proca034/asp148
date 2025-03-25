import concurrent.futures
import queue
import threading
import os
import csv
import re
import mediapipe as mp
import cv2
from tqdm import tqdm
import json
import keyboard
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

from preprocessing.process_landmarks import handle_landmarks

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
video_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"
subtitle_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"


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

def process_video(video_file, holistic, step=1):
    subtitle_file = os.path.join(subtitle_path, video_file)
    if not os.path.exists(subtitle_file):
        print(f"No subtitles found at {subtitle_file}. Skipping video.")
        return
    subtitles = parse_vtt(subtitle_file)
    
    video_file = video_file.replace(".vtt", ".mp4")
    print(f'Processing {video_file}', flush=True)

    if video_file.replace(".mp4", ".json") in os.listdir('data/landmarks'):
        return
    
    input_sequence = []
    cap = cv2.VideoCapture(os.path.join(video_path, video_file))
    
    video_data = {"data": {}}

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return
    
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    frame_start = 0
    frame_end = 0

    for subtitle_start, subtitle_end, subtitle_text in tqdm(subtitles):
        frame_start = int(subtitle_start * frame_rate)
        frame_end = int(subtitle_end * frame_rate)

        input_sequence = []
        
        # Loop through frames to get landmarks within the subtitle's time window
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
        
        video_data["data"][subtitle_text] = input_sequence
    
    cap.release()

    landmarks_file = f'data/landmarks/{video_file.replace('.mp4', '.json')}'
    os.makedirs(os.path.dirname(landmarks_file), exist_ok=True)
    with open(landmarks_file, "w") as json_file:
        json.dump(video_data, json_file, indent=4, default=lambda x: x.tolist() if hasattr(x, "tolist") else x)


def process_video_worker(queue, stop_event):
    print("Worker started!", flush=True)
    while True:
        try:
            video_file = queue.get(timeout=10)
            print(f"Got video file: {video_file}", flush=True)  # Debug print
        except queue.Empty:
            print("Queue is empty, exiting worker...", flush=True)  # Debug print
            break
        
        if stop_event.is_set():
            print(f"Stopping worker after current file: {video_file}", flush=True)
            break

        print(f"Processing {video_file}", flush=True)  # This should print
        
        # Initialize Holistic in the worker process
        with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            process_video(video_file, holistic)

        queue.task_done()

        if stop_event.is_set():
            print(f"Worker exiting after processing: {video_file}", flush=True)
            break


def monitor_keyboard(stop_event):
    print("Press 'Ctrl + Shift + Q' to stop processing...")
    while True:
        if keyboard.is_pressed('ctrl+shift+q'):  # Ctrl + Shift + Q
            print("Escape key pressed. Stopping workers...")
            stop_event.set()  # Set the stop event to signal workers to stop
            break  # Exit the loop


def main():
    with open(os.path.join('data', 'data_split.csv'), "r") as csv_file:
        reader = csv.reader(csv_file)
        next(reader)
        training_files = [row[0] for row in reader]

    stop_event = threading.Event()

    # Using multiprocessing.Queue for inter-process communication
    file_queue = multiprocessing.Queue()

    for video_file in training_files[::-1]:
        file_queue.put(video_file)
        print(f"Queued {video_file}")

    # Keyboard listener in a separate thread
    keyboard_thread = threading.Thread(target=monitor_keyboard, args=(stop_event,))
    keyboard_thread.daemon = True  # Make the thread exit when the main program exits
    keyboard_thread.start()

    # Number of processes based on CPU count
    num_workers = os.cpu_count()

    # Event to signal when all processes are done
    done_event = multiprocessing.Event()

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(process_video_worker, file_queue, stop_event)
            for _ in range(num_workers)
        ]

        print(f"Active processes after starting workers: {multiprocessing.active_children()}", flush=True)

        # Monitoring whether the task queue is empty
        while not file_queue.empty():
            pass  # Wait for all tasks to be processed

        print("All tasks have been processed, setting stop event.")
        stop_event.set()

        # Make sure all worker processes finish
        for future in futures:
            future.result()  # Block until all workers are finished

        print("All workers have finished processing.")

if __name__ == "__main__":
    main()
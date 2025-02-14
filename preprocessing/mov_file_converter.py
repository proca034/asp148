from moviepy.editor import VideoFileClip
import os
import pympi

def ms_to_timestamp(ms):
    hours = (ms // 3600000) % 24
    minutes = (ms // 60000) % 60
    seconds = (ms // 1000) % 60
    ms = ms % 1000
    return f"{hours:02}:{minutes:02}:{seconds:02}.{ms:03}"

def standardise_format(file_path, mp4_output_path, subtitle_file_path):
    # Converts the .eaf file to .vtt
    eaf_file_path = file_path.replace(".mov", ".eaf")
    if not os.path.exists(eaf_file_path):
        print(f"Skipping {file_path} as no corresponding .eaf file found.")
        return
    eaf_file = pympi.Elan.Eaf(eaf_file_path)
    annotations = eaf_file.get_annotation_data_for_tier('Free Translation')
    with open(os.path.join(subtitle_file_path, os.path.basename(file_path).replace(".mov", ".vtt")), "w") as file:
        file.write("WEBVTT\n\n")
        for n, (start_time, end_time, content) in enumerate(annotations):
            file.write(f"{ms_to_timestamp(start_time)} --> {ms_to_timestamp(end_time)}\n")
            file.write(f"{content}\n\n")

    # Convert the .mov file to .mp4
    video_clip = VideoFileClip(file_path)    
    video_clip.write_videofile(
        os.path.join(mp4_output_path, os.path.basename(file_path).replace(".mov", ".mp4")),
        codec='libx264',
        audio_codec='aac',
        ffmpeg_params=['-preset', 'fast', '-crf', '23', '-threads', '4']
    )
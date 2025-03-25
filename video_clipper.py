from moviepy.editor import VideoFileClip

def extract_subvideo(file_path, start_time, end_time, output_file_path):
    video = VideoFileClip(file_path)
    
    start_seconds = convert_to_seconds(start_time)
    end_seconds = convert_to_seconds(end_time)
    
    subclip = video.subclip(start_seconds, end_seconds)
    
    subclip.write_videofile(output_file_path, codec="libx264", audio_codec="aac")
    
    video.close()
    subclip.close()

def convert_to_seconds(time_str):
    hours, minutes, seconds = map(float, time_str.split(":"))
    return hours * 3600 + minutes * 60 + seconds

# Example usage:
file_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4\\5085344787448740525.mp4"
start_time, end_time = '00:00:27.472 00:00:31.992'.split()
output_file_path = "data\\output_video.mp4"

#00:00:51.842 00:00:53.392 see the drop box

extract_subvideo(file_path, start_time, end_time, output_file_path)
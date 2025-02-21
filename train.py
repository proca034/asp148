import os
import csv
import webvtt
import mediapipe as mp
import pandas as pd

from preprocessing.mov_file_converter import standardise_format
from video_pose_estimator import process_video
import subtitle_frequency_extractor
from preprocessing.language_normaliser import TextNormaliser
from preprocessing.subtitleTokenizer import Tokenizer
from BSLTranslator import BSLEncoder, BSLDecoder


vocab_size = 1000
embed_dim = 512 # TODO: hyperparameter to be refined

USL_corpus = "D:\\UCL corpus"
mp4_file_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4"
subtitle_file_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"

# ensure all video files are in .mp4 format and all subtitles are in .vtt format
for file in os.listdir(USL_corpus):
    if file.endswith(".mov"):
        if file.replace(".mov", ".mp4") not in os.listdir(mp4_file_path) or file.replace(".mov", ".vtt") not in os.listdir(subtitle_file_path):
            print(f'Normalising {file}...')
            
            # delete existing mp4 and subtitle files
            mp4_file = os.path.join(mp4_file_path, file.replace(".mov", ".mp4"))
            if os.path.exists(mp4_file):
                os.remove(mp4_file)
            subtitle_file = os.path.join(subtitle_file_path, file.replace(".mov", ".vtt"))
            if os.path.exists(subtitle_file):
                os.remove(subtitle_file)
            
            # (re)converts the .mov and .eaf files to .mp4 and .vtt 
            standardise_format(os.path.join(USL_corpus, file),
                               mp4_file_path,
                               subtitle_file_path)

normaliser = TextNormaliser()

if not os.path.exists(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv")):
    subtitle_frequency_extractor.get_limited_vocab(n=vocab_size)

with open(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv"), "r") as vocab_file:
    vocabulary = [line.replace("\n", "").split(",")[0] for line in vocab_file.readlines()]
    tokenizer = Tokenizer(vocabulary)

encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=0.001)
decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=vocab_size, dropout=0.1, lr=0.01)

# Loads the landmarking model
with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    data_split = os.path.join(os.getcwd(), "data", "data_split.csv")
    if not os.path.exists(data_split):
        subtitle_frequency_extractor.extract_data_split()
    
    data_split = pd.read_csv(os.path.join(os.getcwd(), "data\\data_split.csv"))
    training_data_set = data_split.iloc[1:, 0].tolist()
    test_data_set = [value for value in data_split.iloc[1:, 2].tolist() if pd.notna(value)]

    # If previous learning is detected, skip to the first unprocessed video
    if os.path.exists(os.path.join(os.getcwd(), "data\\most_recent_video.txt")) and encoder.loaded_weights and decoder.loaded_weights:
        with open(os.path.join(os.getcwd(), "data\\most_recent_video.txt"), "r") as file:
            last_video = file.read()
            last_video_index = training_data_set.index(last_video)
            training_data_set = training_data_set[last_video_index:]

    # Processes the sections of each video which have subtitles containing only the reduced vocab
    for subtitle_file in training_data_set:
        for sub in webvtt.read(os.path.join(subtitle_file_path, subtitle_file)):
            subtitle = normaliser.normalize_text(sub.text, lower=True, stop_words=False, lemmetize=False)
            if all([word in vocabulary for word in subtitle.split(" ")]):
                # if input(f'subtitle: {subtitle} ') != "":
                process_video(os.path.join(mp4_file_path, subtitle_file.split(".")[0] + ".mp4"),
                                [sub.start, sub.end],
                                subtitle,
                                encoder,
                                decoder,
                                holistic,
                                tokenizer)
                # Save the most recent video processed to a text file
                # with open(os.path.join(os.getcwd(), "data\\most_recent_video.txt"), "w") as file:
                #     file.write(subtitle_file.split(".")[0] + ".mp4")
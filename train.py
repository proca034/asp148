import re
import os, shutil
import csv
# import webvtt
# import mediapipe as mp
# import pandas as pd
import json
import torch
import random
import itertools
from datetime import datetime
from tqdm import tqdm

from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt

# from preprocessing.mov_file_converter import standardise_format
# from video_pose_estimator import process_video
import subtitle_frequency_extractor
from preprocessing.language_normaliser import TextNormaliser
from preprocessing.subtitleTokenizer import Tokenizer
from BSLTranslator import BSLEncoder, BSLDecoder, StackedBSLEncoder, StackedBSLDecoder
from trainer import train, SaLSA_train

vocab_size = 1000
embed_dim = 512 # TODO: hyperparameter to be refined

def train_from_video():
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
        vocabulary = {line.strip().split(",")[0] for line in vocab_file}
        tokenizer = Tokenizer(vocabulary)

    encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=0.001)
    decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=0.01)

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

        processed_videos = 0
        # Processes the sections of each video which have subtitles containing only the reduced vocab
        for subtitle_file in training_data_set:
            for sub in webvtt.read(os.path.join(subtitle_file_path, subtitle_file)):
                subtitle = normaliser.normalise_text(sub.text, lower=True, stop_words=False, lemmetize=False)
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
            processed_videos += 1
            print(f'{processed_videos}/{len(training_data_set)} videos processed')
            encoder.save_weights()
            decoder.save_weights()

def train_from_aligned_landmarks(lower=False, stop_words=False, lemmetize=False):
    print(f'lower: {lower}, stop_words: {stop_words}, lemmetize: {lemmetize}')
    landmark_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\landmarks"
    # aligned_landmark_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\merged_aligned_timestamps"
    aligned_landmark_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\aligned_landmarks"
    old_aligned_landmark_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\old_aligned_landmarks"
    aligned_landmark_dir_b = "D:\\Backup data\\aligned_landmarks"


    # if not os.path.exists(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv")):
    #     subtitle_frequency_extractor.get_limited_vocab(n=vocab_size)

    with open(os.path.join(os.getcwd(), "D:\\Backup data\\subtitle_count.csv"), "r") as vocab_file:#_restricted.csv"), "r") as vocab_file:
        vocabulary = [line.strip().split(",")[0] for line in vocab_file]
        tokenizer = Tokenizer(vocabulary)
    
    normaliser = TextNormaliser()
    encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=0.001)
    decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=0.001)
    # encoder = StackedBSLEncoder(embed_dim, num_heads=8, num_layers=6, dropout=0.1, lr=0.001)
    # decoder = StackedBSLDecoder(embed_dim, num_heads=8, num_layers=6, vocab_size=len(vocabulary), dropout=0.1, lr=0.001)

    # training_files = os.listdir(landmark_dir)
    # training_files = os.listdir(aligned_landmark_dir)
    # t1 = [os.path.join(aligned_landmark_dir, file) for file in os.listdir(aligned_landmark_dir)]
    # t2 = [os.path.join(old_aligned_landmark_dir, file) for file in os.listdir(old_aligned_landmark_dir)]
    # t3 = [os.path.join(aligned_landmark_dir_b, file) for file in os.listdir(aligned_landmark_dir_b)]
    # total_files = t1+t2+t3
    # training_files = total_files.copy()
    # random.shuffle(training_files)
    # test_files = training_files[int(len(training_files)*0.8):]
    # training_files = training_files[:int(len(training_files)*0.8)]

    # with open("data\\training_files.csv", "r") as csv_file:
    #     reader = csv.reader(csv_file)
    #     training_files = [row[0] for row in reader if len(row) > 0]
    with open("D:\\Backup data\\trained_files.csv", "r") as csv_file:
        reader = csv.reader(csv_file)
        trained_files = [row[0] for row in reader if len(row) > 0]
    # print(f'training_files[0]: {training_files[0]}')
    # print(f'trained_files[0]: {trained_files[0]}')
    # input(f'training_files[0] in trained_files: {training_files[0] in trained_files}')


    # with open("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\training_files.csv", "w") as csv_file:
    #     writer = csv.writer(csv_file)
    #     writer.writerows([[f] for f in training_files])
    # with open("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\test_files.csv", "w") as csv_file:
    #     writer = csv.writer(csv_file)
    #     writer.writerows([[f] for f in test_files])
    merged_aligned_timestamps = 'D:\\Backup data\\merged_aligned_timestamps_new'
    training_files = [os.path.join(merged_aligned_timestamps, file) for file in os.listdir(merged_aligned_timestamps)]

    i = 0
    trained_subtitles = 0
    failed_json_loads = 0
    losses = []

    json_file_name = "5085344787448740525.json" #training_files[0]
    # for json_file_name in tqdm(training_files):
    # for n in tqdm(range(100)):
    for json_file_name in tqdm(os.listdir(merged_aligned_timestamps)):
        i += 1
        if json_file_name in trained_files:
            continue
        # print(f'Training on {json_file_name} ({i}/{len(training_files)})')
        with open(merged_aligned_timestamps + '\\' + json_file_name) as json_file:
            # try:
                subtitles = json.load(json_file)#['data']
                video_losses = []
                if 'old_aligned_landmarks' in json_file_name:
                    for (sub, landmarks) in subtitles.items():
                        subtitle = normaliser.normalise_text(sub, lower=lower, stop_words=stop_words, lemmetise=lemmetize)
                        if not bool(re.search(r"\[?\s*NOT[-\s]*SIGNED\s*\]?", subtitle)):# and all(word in vocabulary for word in subtitle.split()):
                            # video_losses.append(train(subtitle,
                            #                 list(map(torch.tensor, landmarks)),
                            #                 encoder,
                            #                 decoder,
                            #                 tokenizer))
                            video_losses.append(SaLSA_train(subtitle,
                                            list(map(torch.tensor, landmarks)),
                                            encoder,
                                            decoder,
                                            tokenizer))
                            trained_subtitles += 1
                        
                else:
                    for sub in subtitles:
                        subtitle = normaliser.normalise_text(sub['subtitle'], lower=lower, stop_words=stop_words, lemmetise=lemmetize)
                        if not bool(re.search(r"\[?\s*NOT[-\s]*SIGNED\s*\]?", subtitle)):# and all(word in vocabulary for word in subtitle.split()):
                            video_losses.append(SaLSA_train(subtitle,#train(subtitle,
                                            list(map(torch.tensor, sub["landmarks"])),
                                            encoder,
                                            decoder,
                                            tokenizer))
                            trained_subtitles += 1
                # print(f'{trained_subtitles} subtitles trained on')
            # except Exception as e:
            #     print(f'Training error: {e}')
            #     # print(f'subtitle: {normaliser.normalise_text(sub['subtitle'], lower=lower, stop_words=stop_words, lemmetise=lemmetize)}')
            #     failed_json_loads += 1
            #     continue
        losses.append((sum(video_losses) / len(video_losses)).detach().cpu().item())
        plot_training_loss(losses, 'data\\pre_norm_salsa_new_mask_training_loss.png')
        encoder.save_weights()
        decoder.save_weights()


        with open("D:\\Backup data\\trained_files.csv", mode='a', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([json_file_name])
        # except Exception as e:
        #     print(e)
        #     failed_json_loads += 1
    print(f'{failed_json_loads} files failed to load json data')

    file_paths = ['model/encoder_weights.pth', 'model/decoder_weights.pth']
    target_dir = 'D:\\Backup weights\\' + datetime.now().strftime('%Y%m%d') + "_".join([str(lower), str(stop_words), str(lemmetize)])
    os.makedirs(target_dir, exist_ok=True)
    for file_path in file_paths:
        file_name = os.path.basename(file_path)
        destination = os.path.join(target_dir, file_name)
        shutil.move(file_path, destination)

def train_from_merged_aligned_landmarks(lr, lower=False, stop_words=False, lemmetize=False):
    print(f'lower: {lower}, stop_words: {stop_words}, lemmetize: {lemmetize}')
    print(f'lr: {lr}')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'device: {device}')

    # if not os.path.exists(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv")):
    #     subtitle_frequency_extractor.get_limited_vocab(n=vocab_size)

    with open(os.path.join(os.getcwd(), "D:\\Backup data\\subtitle_count.csv"), "r") as vocab_file:#_restricted.csv"), "r") as vocab_file:
        vocabulary = [line.strip().split(",")[0] for line in vocab_file]
        tokenizer = Tokenizer(vocabulary)
    
    normaliser = TextNormaliser()
    # encoder = StackedBSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=lr, pad_token_index=tokenizer.pad_token_index).to(device)
    # decoder = StackedBSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=lr).to(device)
    encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=lr, pad_token_index=tokenizer.pad_token_index).to(device)
    decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=lr).to(device)
    
    with open("D:\\Backup data\\trained_files.csv", "r") as csv_file:
        reader = csv.reader(csv_file)
        trained_files = [row[0] for row in reader if len(row) > 0]

    merged_aligned_timestamps = 'D:\\Backup data\\merged_aligned_timestamps_new'

    i = 0
    trained_subtitles = 0
    failed_json_loads = 0
    losses = []

    json_file_name = "5085344787448740525.json"
    # for n in tqdm(range(100)):
    for json_file_name in tqdm(os.listdir(merged_aligned_timestamps)):
        i += 1
        if json_file_name in trained_files:
            continue
        # print(f'Training on {json_file_name} ({i}/{len(training_files)})')
        with open(merged_aligned_timestamps + '\\' + json_file_name) as json_file:
            subtitles = json.load(json_file)  # ['data']
            video_losses = []

            if 'old_aligned_landmarks' in json_file_name:
                for (sub, landmarks) in subtitles.items():
                    subtitle = normaliser.normalise_text(sub, lower=lower, stop_words=stop_words, lemmetize=lemmetize)
                    if not bool(re.search(r"\[?\s*NOT[-\s]*SIGNED\s*\]?", subtitle)):
                        video_losses.append(train(subtitle, landmarks, encoder, decoder, tokenizer))
                        trained_subtitles += 1
            else:
                for sub in subtitles:
                    subtitle = normaliser.normalise_text(sub['subtitle'], lower=lower, stop_words=stop_words, lemmetise=lemmetize)
                    if not bool(re.search(r"\[?\s*NOT[-\s]*SIGNED\s*\]?", subtitle)):
                        video_losses.append(train(subtitle,
                                                        list(map(torch.tensor, sub["landmarks"])),
                                                        encoder,
                                                        decoder,
                                                        tokenizer))
                        trained_subtitles += 1

            losses.append((sum(video_losses) / len(video_losses)).detach().cpu().item())
            plot_training_loss(losses, f'data\\final_test_lr_{lr}.png')#pre_norm_salsa_new_mask_batch_training_loss.png')
            encoder.save_weights()
            decoder.save_weights()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            with open("D:\\Backup data\\trained_files.csv", mode='a', newline='') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([json_file_name])
        # except Exception as e:
        #     print(e)
        #     failed_json_loads += 1
    print(f'{failed_json_loads} files failed to load json data')

    file_paths = ['model/encoder_weights.pth', 'model/decoder_weights.pth']
    target_dir = 'D:\\Backup weights\\' + datetime.now().strftime('%Y%m%d') + "_".join([str(lower), str(stop_words), str(lemmetize)]) + "_lr_" + str(lr)
    os.makedirs(target_dir, exist_ok=True)
    for file_path in file_paths:
        file_name = os.path.basename(file_path)
        destination = os.path.join(target_dir, file_name)
        shutil.move(file_path, destination)
    return losses

def SaLSA_train_from_merged_aligned_landmarks(lower=False, stop_words=False, lemmetize=False):
    print(f'lower: {lower}, stop_words: {stop_words}, lemmetize: {lemmetize}')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'device: {device}')

    with open(os.path.join(os.getcwd(), "D:\\Backup data\\subtitle_count.csv"), "r") as vocab_file:#_restricted.csv"), "r") as vocab_file:
        vocabulary = [line.strip().split(",")[0] for line in vocab_file]
        tokenizer = Tokenizer(vocabulary)
    
    normaliser = TextNormaliser()
    encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=1e-5, pad_token_index=tokenizer.pad_token_index).to(device)
    decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=1e-5).to(device)
    
    with open("D:\\Backup data\\trained_files.csv", "r") as csv_file:
        reader = csv.reader(csv_file)
        trained_files = [row[0] for row in reader if len(row) > 0]

    merged_aligned_timestamps = 'D:\\Backup data\\merged_aligned_timestamps_new'

    i = 0
    trained_subtitles = 0
    failed_json_loads = 0
    losses = []

    json_file_name = "5085344787448740525.json"
    # for n in tqdm(range(100)):
    for json_file_name in tqdm(os.listdir(merged_aligned_timestamps)):
        i += 1
        if json_file_name in trained_files:
            continue
        # print(f'Training on {json_file_name} ({i}/{len(training_files)})')
        with open(merged_aligned_timestamps + '\\' + json_file_name) as json_file:
            subtitles = json.load(json_file)  # ['data']
            video_losses = []

            if 'old_aligned_landmarks' in json_file_name:
                for (sub, landmarks) in subtitles.items():
                    subtitle = normaliser.normalise_text(sub, lower=lower, stop_words=stop_words, lemmetize=lemmetize)
                    if not bool(re.search(r"\[?\s*NOT[-\s]*SIGNED\s*\]?", subtitle)):
                        video_losses.append(SaLSA_train(subtitle, landmarks, encoder, decoder, tokenizer))
                        trained_subtitles += 1
            else:
                for sub in subtitles:
                    subtitle = normaliser.normalise_text(sub['subtitle'], lower=lower, stop_words=stop_words, lemmetise=lemmetize)
                    if not bool(re.search(r"\[?\s*NOT[-\s]*SIGNED\s*\]?", subtitle)):
                        video_losses.append(SaLSA_train(subtitle,
                                                        list(map(torch.tensor, sub["landmarks"])),
                                                        encoder,
                                                        decoder,
                                                        tokenizer))
                        trained_subtitles += 1

            losses.append((sum(video_losses) / len(video_losses)).detach().cpu().item())
            plot_training_loss(losses, f'data\\SaLSA_loss.png')#f'data\\stacked_loss_lr_{lr}.png')#pre_norm_salsa_new_mask_batch_training_loss.png')
            encoder.save_weights()
            decoder.save_weights()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            with open("D:\\Backup data\\trained_files.csv", mode='a', newline='') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([json_file_name])
        # except Exception as e:
        #     print(e)
        #     failed_json_loads += 1
    print(f'{failed_json_loads} files failed to load json data')

    file_paths = ['model/encoder_weights.pth', 'model/decoder_weights.pth']
    target_dir = 'D:\\Backup weights\\' + datetime.now().strftime('%Y%m%d') + "_".join([str(lower), str(stop_words), str(lemmetize)]) + "_lr_" + str(lr)
    os.makedirs(target_dir, exist_ok=True)
    for file_path in file_paths:
        file_name = os.path.basename(file_path)
        destination = os.path.join(target_dir, file_name)
        shutil.move(file_path, destination)
    return losses

def plot_training_loss(losses, save_path="data\\training_loss.png"):
    plt.clf()
    plt.plot(losses, label='Training Loss', color='blue')
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training Loss vs Step")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)

def train_from_unfilled_landmarks():
    landmark_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\landmarks"
    filled_landmark_dir = ""
    subtitles_path = ""
    aligned_subtitles_path = ""

    if not os.path.exists(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv")):
        subtitle_frequency_extractor.get_limited_vocab(n=vocab_size)

    with open(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv"), "r") as vocab_file:
        vocabulary = {line.strip().split(",")[0] for line in vocab_file}
        tokenizer = Tokenizer(vocabulary)
    
    normaliser = TextNormaliser()
    encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=0.001)
    decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=0.01)

    training_files = os.listdir(landmark_dir)
    i = 0
    trained_subtitles = 0
    failed_json_loads = 0
    losses = []

    for json_file_name in training_files:
        vtt_file_name = json_file_name.replace(".json", ".vtt")
        if vtt_file_name in os.listdir(subtitles_path) and vtt_file_name in os.listdir(aligned_subtitles_path):
            unaligned_subtitles = webvtt.read(os.path.join(subtitles_path, vtt_file_name))
            aligned_subtitles = webvtt.read(os.path.join(aligned_subtitles_path, vtt_file_name))

            





            i += 1
            print(f'Training on {json_file_name} ({i}/{len(training_files)})')
            try:
                with open(os.path.join(landmark_dir, json_file_name)) as json_file:
                # with open(os.path.join(aligned_landmark_dir, json_file_name)) as json_file:
                    video_data = json.load(json_file)
                    subtitles = video_data.keys()
                    video_losses = []
                    for key in subtitles:
                        subtitle = normaliser.normalise_text(key, lower=True, stop_words=False, lemmetize=False)
                        if "[NOT-SIGNED]" not in subtitle and all(word in vocabulary for word in subtitle.split()):
                            video_losses.append(train(subtitle,
                                            list(map(torch.tensor, video_data[key]["landmarks"])),
                                            encoder,
                                            decoder,
                                            tokenizer))
                            trained_subtitles += 1
                losses.append(sum(video_losses))
                encoder.save_weights()
                decoder.save_weights()

                with open("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\trained_files.csv", mode='a', newline='') as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerow([json_file_name])
            except Exception as e:
                print(e)
                failed_json_loads += 1
    print(f'{len(failed_json_loads)} files failed to load json data')
    # print(f'{trained_subtitles} subtitles trained on (expected {33282 - (len(failed_json_loads)*341)})')

    xpoints = np.array(losses)
    ypoints = np.array(range(len(losses)))
    plt.plot(xpoints, ypoints)
    plt.xlabel("File processed")
    plt.ylabel("Loss")
    plt.show()



from layered_BSLTranslator import BSLLayeredEncoder, BSLLayeredDecoder

def batch_train(lower, stop_words, lemmetize):
    with open(os.path.join(os.getcwd(), "D:\\Backup data\\subtitle_count.csv"), "r") as vocab_file:#_restricted.csv"), "r") as vocab_file:
        vocabulary = [line.strip().split(",")[0] for line in vocab_file]
        tokenizer = Tokenizer(vocabulary)
    
    normaliser = TextNormaliser()
    encoder = BSLLayeredEncoder(embed_dim, num_heads=8, num_layers=6, dropout=0.1, lr=0.001)
    decoder = BSLLayeredDecoder(embed_dim, num_heads=8, num_layers=6, vocab_size=len(vocabulary), dropout=0.1, lr=0.001)

    encoder.train()
    decoder.train()

    batch_size = 32
    i = 0
    trained_subtitles = 0
    failed_json_loads = 0
    losses = []

    merged_aligned_timestamps = 'D:\\Backup data\\merged_aligned_timestamps_new'

    for json_file_name in tqdm(os.listdir(merged_aligned_timestamps)):
        i += 1
        # if json_file_name in trained_files:
        #     continue
        # print(f'Training on {json_file_name} ({i}/{len(training_files)})')
        with open(merged_aligned_timestamps + '\\' + json_file_name) as json_file:
            try:
                subtitles = json.load(json_file)
                video_losses = []

                landmarks = []
                captions = []

                for entry in subtitles:
                    if "landmarks" in entry and "subtitle" in entry:
                        landmarks.append(torch.tensor(entry["landmarks"], dtype=torch.float32))  # (seq_len, 300)                        
                        caption = normaliser.normalise_text(entry["subtitle"], lower=False, stop_words=False, lemmetise=False)
                        caption = tokenizer.pad(caption)
                        captions.append(tokenizer.tokenize_subtitles(caption))

                max_landmark_len = max([landmark.size(0) for landmark in landmarks])
                print(f'max_landmark_len: {max_landmark_len}')
                padded_landmarks = [F.pad(landmark, (0, 0, 0, max_landmark_len - landmark.size(0))) for landmark in landmarks]
                landmarks = torch.stack(padded_landmarks)
                input(f'padded_landmarks.shape: {landmarks.shape}')

                max_caption_len = max([len(caption) for caption in captions])
                print(f'max_caption_len: {max_caption_len}')
                padded_captions = [caption + [tokenizer.token_to_id[tokenizer.pad_token]] * (max_caption_len - len(caption)) for caption in captions]
                padded_captions = torch.tensor(padded_captions)
                input(f'padded_captions.shape: {padded_captions.shape}')

                dataset = TensorDataset(landmarks, padded_captions)
                dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

                for batch_idx, (landmarks_batch, captions_batch) in enumerate(dataloader):
                    encoder.zero_grad()
                    decoder.zero_grad()

                    # Create a padding mask for landmarks (where landmarks are padded to max length)
                    src_key_padding_mask = (landmarks_batch.sum(dim=-1) == 0)  # Mask padding (assuming padded parts are zero)

                    # Pass landmarks through encoder
                    encoder_outputs = encoder(landmarks_batch, src_key_padding_mask)

                    input(f'encoder_outputs.shape: {encoder_outputs.shape}')

                    # Shift captions for teacher forcing
                    tgt_input = captions_batch[:, :-1]  # Input for decoder
                    tgt_output = captions_batch[:, 1:]  # Target output for decoder

                    # Create padding mask for the captions
                    tgt_key_padding_mask = (tgt_input == tokenizer.pad_token)

                    # Pass through decoder
                    logits = decoder(tgt_input, encoder_outputs, tgt_key_padding_mask=tgt_key_padding_mask)
                    input(f'decoder_output.shape: {logits.shape}')

                    # Calculate loss
                    loss = decoder.criterion(logits.view(-1, logits.size(-1)), tgt_output.contiguous().view(-1))
                    input(f'loss: {loss}')
                    video_losses.append(loss)

                    # Backpropagate and update weights
                    loss.backward()
                    encoder.optimiser.step()
                    decoder.optimiser.step()

                losses.append((sum(video_losses) / len(video_losses)).detach().cpu().item())
                plot_training_loss(losses)
                encoder.save_weights()
                decoder.save_weights()

            except Exception as e:
                print(f'Training error: {e}')
                # print(f'subtitle: {normaliser.normalise_text(sub['subtitle'], lower=lower, stop_words=stop_words, lemmetise=lemmetize)}')
                failed_json_loads += 1
                continue
        losses.append((sum(video_losses) / len(video_losses)).detach().cpu().item())
        plot_training_loss(losses)
        encoder.save_weights()
        decoder.save_weights()


        with open("D:\\Backup data\\trained_files.csv", mode='a', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([json_file_name])
        # except Exception as e:
        #     print(e)
        #     failed_json_loads += 1
    print(f'{failed_json_loads} files failed to load json data')

    file_paths = ['model/encoder_weights.pth', 'model/decoder_weights.pth']
    target_dir = 'D:\\Backup weights\\' + datetime.now().strftime('%Y%m%d') + "_".join([str(lower), str(stop_words), str(lemmetize)])
    os.makedirs(target_dir, exist_ok=True)
    for file_path in file_paths:
        file_name = os.path.basename(file_path)
        destination = os.path.join(target_dir, file_name)
        shutil.move(file_path, destination)


# train_from_video()
# train_from_aligned_landmarks(False, False, False)

def smooth_losses(losses, window_size=5):
    return np.convolve(losses, np.ones(window_size)/window_size, mode='valid')

def find_trough_index(losses, window_size=5):
    smoothed = smooth_losses(losses, window_size)
    return np.argmin(smoothed)

def tune_learning_rate(
    base_lr=1e-4,
    train_fn=None,
    lr_range=(1e-5, 1e-2),
    steps=10,
    smoothing_window=20
):
    assert train_fn is not None, "You must provide a training function"
    
    lrs = np.logspace(np.log10(lr_range[0]), np.log10(lr_range[1]), steps)
    best_lr = base_lr
    lowest_trough = float('inf')

    for lr in lrs:
        print(f"Trying lr={lr:.2e}")
        losses = train_fn(lr, False, False, False)
        trough_idx = find_trough_index(losses, smoothing_window)
        trough_val = smooth_losses(losses, smoothing_window)[trough_idx]
        print(f" -> Trough loss: {trough_val:.4f} at index {trough_idx}")
        
        if trough_val < lowest_trough:
            lowest_trough = trough_val
            best_lr = lr
    
    print(f"\nBest learning rate based on lowest trough: {best_lr:.2e}")
    return best_lr

# best_lr = tune_learning_rate(
#     base_lr=1e-4,
#     train_fn=train_from_merged_aligned_landmarks,
#     lr_range=(1e-5, 1e-3),
#     steps=5
# )
train_from_merged_aligned_landmarks(lr=3.16e-04)
# SaLSA_train_from_merged_aligned_landmarks()

# combinations = itertools.product([False, True], repeat=3)
# for combo in combinations:
#     train_from_aligned_landmarks(*combo)
# train_from_unfilled_landmarks()

# batch_train(False, False, False)
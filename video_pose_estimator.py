from preprocessing.process_landmarks import handle_landmarks
from preprocessing.language_normaliser import TextNormaliser

import cv2
import torch
import numpy as np
import torch.nn.functional as F

import pprint

def to_ms(timestamp):
    if not isinstance(timestamp, str):
        return timestamp
    h, m, s = timestamp.split(":")
    return int((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)

def process_video(file_path, timestamps, subtitles, encoder, decoder, holistic, tokenizer, step=1):
    '''
        Processes video, extracts landmarks, and trains the model.

        file_path: path to the video
        timestamps: [start_time, end_time] in milliseconds
        subtitles: translation of the video as a string
        encoder: Transformer encoder model
        decoder: Transformer decoder model
        holistic: Mediapipe Holistic model for landmark extraction
        tokenizer: Tokenizer for converting subtitles to token vectors
        step: Process every nth frame (default 1 = every frame)
    '''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subtitles = tokenizer.pad(subtitles) # Adds start and end tokens

    target_tensor = torch.tensor(tokenizer.tokenize_subtitles(subtitles), dtype=torch.long).unsqueeze(0).to(device)

    cap = cv2.VideoCapture(file_path)
    start_time, end_time = list(map(to_ms, timestamps))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    input_sequence = []

    while cap.isOpened():
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step == 0:
            ret, frame = cap.read()
            if not ret or cap.get(cv2.CAP_PROP_POS_MSEC) > end_time:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            landmark_vector = handle_landmarks(results)

            input_sequence.append(landmark_vector)

    cap.release()

    if len(input_sequence) == 0:
        print("Error: No landmarks extracted from video.")
        return

    input_tensor = torch.stack(input_sequence, dim=0).squeeze(1).to(device)  # Shape: (seq_len, 300)

    encoder_outputs = encoder(input_tensor)

    batch_size, target_length = target_tensor.shape
    loss = 0
    decoder_input = torch.tensor([[tokenizer.token_to_id[tokenizer.start_token]]], dtype=torch.long).to(device)

    encoder.optimiser.zero_grad()
    decoder.optimiser.zero_grad()

    for i in range(target_length - 1):
        decoder_output = decoder(decoder_input, encoder_outputs)

        loss += decoder.criterion(decoder_output.squeeze(1), target_tensor[:, i + 1])

        decoder_input = target_tensor[:, i + 1].unsqueeze(1)
            
        # if torch.rand(1).item() < 0.5:
        #     print("Option a!!!")
        #     print(target_tensor[:, i + 1])
        #     decoder_input = target_tensor[:, i + 1].unsqueeze(1)
        #     input(f'decoder_input: {decoder_input}')
        # else:
        #     print("Option b!!!")
        #     print(decoder_output.argmax(dim=-1))
        #     decoder_input = decoder_output.argmax(dim=-1).unsqueeze(1)
        #     input(f'decoder_input: {decoder_input}')

    loss.backward()
    encoder.optimiser.step()
    decoder.optimiser.step()



def predict(file_path, encoder, decoder, holistic, tokenizer, k=10, timestamps=[0, 0], step=1, max_length=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cap = cv2.VideoCapture(file_path)
    start_time, end_time = list(map(to_ms, timestamps))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    input_sequence = []

    while cap.isOpened():
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step == 0:
            ret, frame = cap.read()
            if not ret or cap.get(cv2.CAP_PROP_POS_MSEC) > end_time:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            landmark_vector = handle_landmarks(results)

            input_sequence.append(landmark_vector)

    cap.release()

    if len(input_sequence) == 0:
        print("Error: No landmarks extracted from video.")
        return

    input_tensor = torch.stack(input_sequence, dim=0).squeeze(1).to(device)  # Shape: (frames, 300)

    encoder_outputs = encoder(input_tensor)

    decoder_input = torch.tensor([tokenizer.token_to_id[tokenizer.start_token]], dtype=torch.long).to(device)

    predicted_subtitle = [tokenizer.token_to_id[tokenizer.start_token]]

    for _ in range(max_length):
        # input(f'decoder_input: {decoder_input}')
        decoder_output = decoder(decoder_input, encoder_outputs)[-1, :]

        # input(f'decoder_output.shape: {decoder_output.shape}')

        predicted = torch.argmax(decoder_output, dim=-1)

        # input(f'predicted: {predicted}')

        if predicted.item() == tokenizer.end_token_index:
            break
        predicted_subtitle.append(predicted.item())
        # input(f'predicted_subtitle: {predicted_subtitle}')
        decoder_input = torch.tensor(predicted_subtitle, dtype=torch.long).to(device)
        # input(f'End of loop: decoder_input: {decoder_input}')

    return tokenizer.detokenize_subtitles(predicted_subtitle)

# from preprocessing.subtitleTokenizer import Tokenizer
# from BSLTranslator import BSLEncoder, BSLDecoder

# import os
# import mediapipe as mp
# import webvtt

# embed_dim = 512

# with open(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv"), "r") as vocab_file:
#     vocabulary = {line.strip().split(",")[0] for line in vocab_file}
#     print(f'V = {len(vocabulary)}')
#     tokenizer = Tokenizer(vocabulary)
    
# encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=0.001)
# decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=0.01)
# normaliser = TextNormaliser()

# file_path = "D:\\bobsl_v1_4_videos_mp4\\bobsl\\v1.4\\original_data\\videos\\mp4\\6176002769648859850.mp4"
# # subtitle_file = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned\\6176002769648859850.vtt"
# subtitle_file = "D:\\bobsl_aligned_subtitles\\v1.4\\manual_annotations\\signing_aligned_subtitles\\5085344787448740525.vtt"
# subtitle = webvtt.read(subtitle_file)[4]

# # for sub in webvtt.read(subtitle_file):
# #     sub.text = normaliser.normalise_text(sub.text, lower=True, stop_words=False, lemmetise=False)
# #     print(f'{sub.text}: {[word in vocabulary for word in sub.text.split()]}')
# #     # if all(word in vocabulary for word in sub.text.split()):
# #     if input(sub.text + " ").lower() != "":
# #         subtitle = sub
# #         break
# #     # else:
# #     #     input(f'Skipping {sub.text}')

# # input(f'predicting: {subtitle}')

# with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
#     prediction = predict(file_path,
#                          encoder,
#                          decoder,
#                          holistic,
#                          tokenizer,
#                          timestamps=[subtitle.start, subtitle.end])
#     print(f'Prediction: "{prediction}"')
#     print(f'Actual subtitle: {subtitle.text}')

# import os
# import json
# from preprocessing.language_normaliser import TextNormaliser

# def valid(subtitle):
#     subtitle = normaliser.normalise_text(subtitle, lower=True, stop_words=False, lemmetise=False)
#     return set(subtitle.split()).issubset(vocabulary)  # Faster set lookup

# # Define paths
# json_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\landmarks"
# subs = 0
# normaliser = TextNormaliser()

# # Load vocabulary efficiently
# with open(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv"), "r") as vocab_file:
#     vocabulary = {line.strip().split(",")[0] for line in vocab_file}  # Direct iteration (no readlines())

# json_list = os.listdir(json_dir)

# for i, json_file in enumerate(json_list, 1):
#     print(f'{i}/{len(json_list)} files processed')
#     try:
#         with open(os.path.join(json_dir, json_file)) as f:
#             d = json.load(f)
#             subs += sum(valid(sub) for sub in d)
#     except Exception as e:
#         print(f"Error processing {json_file}: {e}")

# print(f"{subs} subtitles are ready to be processed")
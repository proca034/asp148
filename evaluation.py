import os
import webvtt
import torch
import cv2
from preprocessing.process_landmarks import handle_landmarks
import torch.nn.functional as F
import mediapipe as mp

from preprocessing.subtitleTokenizer import Tokenizer
from BSLTranslator import BSLEncoder, BSLDecoder
from preprocessing.language_normaliser import TextNormaliser

import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score

def to_ms(timestamp):
    if not isinstance(timestamp, str):
        return timestamp
    h, m, s = timestamp.split(":")
    return int((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)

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

    input_tensor = torch.stack(input_sequence, dim=0).squeeze(1).to(device)
    encoder_outputs = encoder(input_tensor)

    decoder_input = torch.tensor([tokenizer.token_to_id[tokenizer.start_token]], dtype=torch.long).to(device)

    predicted_subtitle = [tokenizer.token_to_id[tokenizer.start_token]]

    for _ in range(max_length):
        decoder_output = decoder(decoder_input, encoder_outputs)[-1, :]

        top_k_probs, top_k_indices = torch.topk(decoder_output, k, dim=-1)
        top_k_probs = F.softmax(top_k_probs, dim=-1)
        sampled_index = torch.multinomial(top_k_probs, 1)
        predicted = top_k_indices[sampled_index]

        if predicted.item() == tokenizer.end_token_index:
            break
        predicted_subtitle.append(predicted.item())
        decoder_input = torch.tensor(predicted_subtitle, dtype=torch.long).to(device)

    return tokenizer.detokenize_subtitles(predicted_subtitle)

def predict_from_landmarks(landmarks, encoder, decoder, tokenizer, max_length=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_tensor = torch.stack(landmarks, dim=0).squeeze(1).to(device)
    start = time.time()
    encoder_outputs = encoder(input_tensor)
    encode_time = time.time() - start

    decoder_input = torch.tensor([tokenizer.token_to_id[tokenizer.start_token]], dtype=torch.long).to(device)

    predicted_subtitle = [tokenizer.token_to_id[tokenizer.start_token]]

    start = time.time()
    for _ in range(max_length):
        decoder_output = decoder(decoder_input, encoder_outputs)[-1, :]

        predicted = torch.argmax(decoder_output, dim=-1)

        if predicted.item() == tokenizer.end_token_index:
            break
        predicted_subtitle.append(predicted.item())
        decoder_input = torch.tensor(predicted_subtitle, dtype=torch.long).to(device)

    return tokenizer.detokenize_subtitles(predicted_subtitle), encode_time, (time.time() - start)

def efficiency(time, signs, mu=0.4347):
    return 1 - ((time / signs) / mu)





import csv, json, time
from tqdm import tqdm
import ast 

embed_dim = 512 

METEOR_score = 0
efficiency_scores = 0
avg_encode = 0
avg_decode = 0
i = 0

with open("data/test_files.csv", "r") as csv_file:
    reader = csv.reader(csv_file)
    test_dataset = next(reader)


with open("data/subtitle_count.csv", "r") as vocab_file:
    vocabulary = {line.strip().split(",")[0] for line in vocab_file}
    tokenizer = Tokenizer(vocabulary)
    
encoder = BSLEncoder(embed_dim, num_heads=8, dropout=0.1, lr=0.001)
decoder = BSLDecoder(embed_dim, num_heads=8, vocab_size=len(vocabulary), dropout=0.1, lr=0.01)
normaliser = TextNormaliser()

nltk.download('wordnet')
nltk.download('omw-1.4')

for test_file in tqdm(test_dataset):
    #test_file = ast.literal_eval(test_dataset[0])[0]
    json_data = json.load(open(test_file, "r"))["data"]
    if type(json_data) == dict:
        json_data = [{"subtitle": subtitle, "landmarks": landmarks} for (subtitle, landmarks) in json_data.items()]

    for sub in json_data:
        reference = [word_tokenize(sub["subtitle"])]
        landmarks = list(map(torch.tensor, sub["landmarks"]))
        prediction, encode_time, decode_time = predict_from_landmarks(landmarks,
                                                                    encoder,
                                                                    decoder,
                                                                    tokenizer,
                                                                    max_length=50)
        
        METEOR = meteor_score(reference, word_tokenize(prediction))
        e = efficiency(encode_time+decode_time, len(reference), 0.4347)
        
        print(f'reference: {reference}, prediction: {prediction}')
        input(f'METEOR: {METEOR}, efficiency: {e}, encode_time: {encode_time}, decode_time: {decode_time}')

        
        avg_pred_len = len(prediction.split())
        METEOR_score += METEOR
        efficiency_scores += e
        avg_encode += encode_time
        avg_decode += decode_time
        i += 1
    print(f'METEOR: {METEOR/i}, efficiency: {efficiency_scores/i}, avg_encode: {avg_encode/i}, avg_decode: {avg_decode/i}')
        

# with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
#     for vtt_file in []: # TODO: find this - should pre-extracted be used???
#         mp4_file = vtt_file.replace(".vtt", ".mp4")
#         for sub in webvtt.read(vtt_file):
#             start_time = sub.start
#             end_time = sub.end
#             reference = [word_tokenize(sub.text)]
            
#             prediction = predict(os.path.join(video_path, mp4_file),
#                                 encoder,
#                                 decoder,
#                                 holistic,
#                                 tokenizer,
#                                 k=10,
#                                 timestamps=[0, 0],
#                                 step=1,
#                                 max_length=50)
            
#             METEOR_score += meteor_score(reference, word_tokenize(prediction))
#             efficiency_scores += efficiency((), len(sub.text.split()), 0.4347)
#             i += 1

print(f'METEOR score: {METEOR_score / i}')
print(f'Efficiency score: {efficiency_scores / i}')
print(f'Average encoding time: {avg_encode / i}')
print(f'Average decoding time: {avg_decode / i}')
print(f'Average prediction length: {avg_pred_len / i}')
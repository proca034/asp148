import torch.nn as nn
import torch
import os
import json
import re
import csv
import time
from tqdm import tqdm
import matplotlib.pyplot as plt

import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score

from preprocessing.language_normaliser import TextNormaliser
from preprocessing.subtitleTokenizer import Tokenizer

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        pe = self.pe[:, :x.size(1), :].to(x.device)
        return x + pe

class LandmarkToText(nn.Module):
    def __init__(self, input_dim, d_model, vocab_size, nhead=4, num_layers=2, max_seq_len=100):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)

        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_layers,
                                          num_decoder_layers=num_layers,
                                          batch_first=False)

        self.out_proj = nn.Linear(d_model, vocab_size)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, landmarks, tgt_tokens):
        encoder_input = self.input_proj(landmarks).unsqueeze(1)  # (src_len, 1, d_model)
        tgt_embed = self.embedding(tgt_tokens).unsqueeze(1)  # (tgt_len, 1, d_model)
        tgt_embed = self.pos_encoder(tgt_embed)

        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tokens.size(0)).to(tgt_tokens.device)

        output = self.transformer(encoder_input, tgt_embed, tgt_mask=tgt_mask)  # (tgt_len, 1, d_model)
        return self.out_proj(output)  # (tgt_len, 1, vocab_size)

def efficiency(time, signs, mu=0.4347):
    return 1 - ((time / signs) / mu)

def plot_training_loss(losses, save_path="data\\training_loss_shelf.png"):
    plt.clf()
    plt.plot(losses, label='Training Loss', color='blue')
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training Loss vs Step")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)


def train(model, normaliser, tokenizer):
    model.train()
    
    merged_aligned_timestamps = 'D:\\Backup data\\merged_aligned_timestamps_new' #'data\\merged_aligned_timestamps_new'

    failed_json_loads = 0
    losses = []

    with open('D:\\Backup data\\trained_files.csv', 'r') as csv_file:
        reader = csv.reader(csv_file)
        trained_files = [file[0] for file in reader if len(file) > 0]

    # json_file_name = os.listdir(merged_aligned_timestamps)[0]
    # input(f'json_file_name: {json_file_name}')

    # for i in tqdm(range(100)):
    for json_file_name in tqdm(os.listdir(merged_aligned_timestamps)):
        # if json_file_name in trained_files:
        #     continue
        total_loss = 0
        with open(os.path.join(merged_aligned_timestamps, json_file_name)) as json_file:
            try:
                subtitles = json.load(json_file)
                for sub in subtitles:
                    subtitle = normaliser.normalise_text(sub['subtitle'], lower=False, stop_words=False, lemmetise=False)
                    if not bool(re.search(r"\[?\s*NOT[-\s]*SIGNED\s*\]?", subtitle)):
                        subtitle = tokenizer.pad(subtitle)
                        target_text_tokens = torch.tensor(tokenizer.tokenize_subtitles(subtitle))

                        src = torch.tensor(sub['landmarks'])
                        if src.dim() == 3:
                            src = src.squeeze(1)

                        tgt_input = target_text_tokens[:-1]
                        tgt_output = target_text_tokens[1:]

                        logits = model(src, tgt_input)  # (tgt_len, 1, vocab_size)
                        logits = logits.squeeze(1)  # (tgt_len, vocab_size)

                        loss = model.loss_fn(logits, tgt_output)
                        loss.backward()
                        model.optimizer.step()
                        model.optimizer.zero_grad()

                        total_loss += loss.item()
            except Exception as e:
                print(f'Training error: {e}')
                failed_json_loads += 1
                continue
        losses.append(total_loss / max(1, len(subtitles)))
        torch.save(model.state_dict(), "model\\landmark_to_text.pt")

        with open("C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\trained_files.csv", mode='a', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([json_file_name])

    print(f'{failed_json_loads} files failed to load json data')
    plot_training_loss(losses)

def test(model, tokenizer, max_len=100):
    model.eval()

    with open('D:\\Backup data\\test_files.csv', 'r') as csv_file:
        reader = csv.reader(csv_file)
        test_files = [file[0] for file in reader if len(file) > 0]
    
    for json_file_name in tqdm(test_files):
        subtitles = json.load(open(json_file_name, 'r'))
        if not isinstance(subtitles, list):
            subtitles = subtitles['data']

        for sub in subtitles:
            src = torch.tensor(sub['landmarks'], dtype=torch.float32)
            if src.dim() == 3:
                src = src.squeeze(1)
            src = model.input_proj(src).unsqueeze(1)
            
            start_time = time.time()
            generated = [tokenizer.token_to_id[tokenizer.start_token]]
            for _ in range(max_len):
                tgt = torch.tensor(generated, dtype=torch.long).unsqueeze(1)
                tgt_embed = model.embedding(tgt)
                tgt_embed = model.pos_encoder(tgt_embed)

                tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(0))

                out = model.transformer(src, tgt_embed, tgt_mask=tgt_mask)
                logits = model.out_proj(out)
                next_token = logits[-1, 0].argmax().item()

                generated.append(next_token)
                if next_token == tokenizer.token_to_id[tokenizer.end_token]:
                    break
            end_time = time.time()

            prediction = tokenizer.detokenize_subtitles(generated)
            reference = [word_tokenize(sub["subtitle"])]

            METEOR = meteor_score(reference, word_tokenize(prediction))
            e = efficiency(end_time-start_time, len(reference), 0.4347)

            print(f'subtitle: "{sub['subtitle']}", prediction: "{prediction}"')
            input(f'METEOR: {METEOR}, efficiency: {e}')

with open(os.path.join(os.getcwd(), "data\\subtitle_count.csv"), "r") as vocab_file:
    vocabulary = [line.strip().split(",")[0] for line in vocab_file]
    tokenizer = Tokenizer(vocabulary)

model = LandmarkToText(input_dim=300, d_model=256, vocab_size=len(vocabulary)+4)
model.optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

normaliser = TextNormaliser()

nltk.download('wordnet')
nltk.download('omw-1.4')

if os.path.exists("model\\landmark_to_text.pt"):
    model.load_state_dict(torch.load("model\\landmark_to_text.pt"))

train(model, normaliser, tokenizer)
# test(model, tokenizer, max_len=50)
import torch
import torch.nn as nn
import os
import cv2
import math
from preprocessing.process_landmarks import handle_landmarks

from salsa.SaLSA import SaLSA

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        # TODO: max_len=5000 means max of 5000 frames = max video length of 2.5 minutes (assuming 30fps)
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        x = x + self.pe[:x.size(1)].unsqueeze(0)
        return self.dropout(x)
    
class BSLEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, device, dropout=0.1):
        super().__init__()
        self.device = device

        self.MHSelfAttention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src, src_norm):
        self_attn_output, self_attn_output_weights = self.MHSelfAttention(
            src_norm.to(self.device),
            src_norm.to(self.device),
            src_norm.to(self.device)
        )
        self_attn_output = src + self.dropout(self_attn_output)
        self_attn_output_norm = self.norm(self_attn_output)

        feedforward_output = self.feedforward(self_attn_output_norm)
        feedforward_output_norm = self_attn_output + self.dropout(feedforward_output)

        return feedforward_output, feedforward_output_norm

class StackedBSLEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, num_layers=6, dropout=0.1, lr=0.001, pad_token_index=0):
        '''
            Transformer Encoder for sequences of 300x1 vectors.

            The input is expected to be a batch of sequences of shape (batch_size, seq_len, 300, 1).
            It is projected to (seq_len, batch_size, embed_dim) before passing through the transformer layers.
        '''

        super(StackedBSLEncoder, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.embed = nn.Linear(300, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.norm1 = nn.LayerNorm(embed_dim)

        self.layers = nn.ModuleList([
            BSLEncoderLayer(embed_dim, num_heads, self.device, dropout) for _ in range(num_layers)
        ])

        self.weight_path = "model/encoder_weights.pth"
        self.optimiser = torch.optim.AdamW(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=pad_token_index)

        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            print("Existing encoder weights loaded")
        else:
            self.initialise_weights()
            print("New encoder weights initialised")

    def initialise_weights(self):
        '''
            initialise weights using Xavier uniform distribution.
        '''
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
        

    def forward(self, landmark_tensor):
        '''
            Generates the encoding of the landmark data
        
            Input: tensor of (batch_size, frames, 300) landmarks
            Output: tensor of (batch_size, seq_len, embed_dim)
        '''
        embedding = self.embed(landmark_tensor.to(self.device))

        positional_encoding = self.positional_encoding(embedding)
        positional_encoding_norm = self.norm1(positional_encoding)

        out = positional_encoding
        out_norm = positional_encoding_norm

        for layer in self.layers:
            out, out_norm = layer(
                out,
                out_norm
                )
            
        return out_norm
    
    def save_weights(self):
        '''
            Saves learned weights to a file.
        '''
        try:
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            torch.save(self.state_dict(), self.weight_path)
        except Exception as e:
            print(e)

class BSLDecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, device, dropout=0.1):
        super().__init__()
        self.device = device

        self.masked_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.encoded_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, tgt_norm, encoder_outputs, tgt_mask=None):
        masked_mha_output, masked_mha_weights = self.masked_multihead_attn(
            tgt_norm.to(self.device),
            tgt_norm.to(self.device),
            tgt_norm.to(self.device),
            attn_mask=tgt_mask
        )
        masked_mha_output = tgt + self.dropout(masked_mha_output)
        masked_mha_output_norm = self.norm1(masked_mha_output)

        mha_output, mha_weights = self.encoded_multihead_attn(
            masked_mha_output_norm, encoder_outputs, encoder_outputs
        )
        mha_output = masked_mha_output + self.dropout(mha_output)
        mha_output_norm = self.norm2(mha_output)

        feedforward_output = self.feedforward(mha_output_norm)
        feedforward_output = mha_output + self.dropout(feedforward_output)
        feedforward_output_norm = self.norm3(feedforward_output)
        
        return feedforward_output, feedforward_output_norm

class StackedBSLDecoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, num_layers=6, vocab_size=3450, dropout=0.1, lr=0.001):
        """
            Transformer Decoder for text sequences.
            
            Input: Sentence of token indices (batch_size, seq_len)
            Output: Probability distribution over vocab (seq_len, vocab_size)
        """

        super(StackedBSLDecoder, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.vocab_size = vocab_size + 4
        self.embedding = nn.Embedding(self.vocab_size, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.norm = nn.LayerNorm(embed_dim)

        self.layers = nn.ModuleList([
            BSLDecoderLayer(embed_dim, num_heads, self.device, dropout) for _ in range(num_layers)
        ])

        self.linear = nn.Linear(embed_dim, self.vocab_size)

        self.weight_path = "model/decoder_weights.pth"
        self.optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

        # Load weights if available
        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            print("Existing decoder weights loaded")
        else:
            self.initialise_weights()
            print("New decoder weights initialised")

    def initialise_weights(self):
        """
            Initialise weights using Xavier uniform distribution.
        """
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def generate_mask(self, dimension):
        """
            Generates a (dimension, dimension) tensor mask, where all values
            above the diagonal are 0
        """
        return torch.tril(torch.ones(dimension, dimension))
    
    def forward(self, input_tokens, encoder_outputs):
        input_tokens = input_tokens.to(self.device)
        encoder_outputs = encoder_outputs.to(self.device)

        embedding = self.embedding(input_tokens)
        positional_encoding = self.positional_encoding(embedding)
        positional_encoding_norm = self.norm(positional_encoding)

        out = positional_encoding
        out_norm = positional_encoding_norm

        mask = self.generate_mask(input_tokens.shape[1]).to(self.device)
        for layer in self.layers:
            out, out_norm = layer(out, out_norm, encoder_outputs, tgt_mask=mask)

        logits = self.linear(out_norm)

        return logits.squeeze(0)
    
    def save_weights(self):
        """
            Saves learned weights to a file.
        """
        try:
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            torch.save(self.state_dict(), self.weight_path)
        except Exception as e:
            print(e)




class BSLEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.1, lr=0.001, pad_token_index=0):
        super(BSLEncoder, self).__init__()

        self.embed = nn.Linear(300, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.MHSelfAttention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.weight_path = "model/encoder_weights.pth"
        self.loaded_weights = False
        self.optimiser = torch.optim.AdamW(self.parameters(), lr=lr)
        self.SaLSA_optimiser = SaLSA(self.parameters())
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=pad_token_index)

        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            print("Existing encoder weights loaded")
        else:
            self.initialise_weights()
            print("New encoder weights initialised")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def initialise_weights(self):
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, landmark_tensor):
        # print("landmark_tensor stats", landmark_tensor.min().item(), landmark_tensor.max().item())
        # print(f'landmark_tensor.shape: {landmark_tensor.shape}')

        embedding = self.embed(landmark_tensor.to(self.device))
        #print(f'embedding.device: {embedding.device}')
        positional_encoding = self.positional_encoding(embedding)
        positional_encoding_norm = self.norm1(positional_encoding)
        #print(f'positional_encoding.device: {positional_encoding.device}')
        #print(f'positional_encoding_norm.device: {positional_encoding_norm.device}')

        self_attn_output, self_attn_output_weights = self.MHSelfAttention(
            positional_encoding_norm.to(self.device),
            positional_encoding_norm.to(self.device),
            positional_encoding_norm.to(self.device)
        )
        self_attn_output = positional_encoding + self.dropout(self_attn_output)
        self_attn_output_norm = self.norm2(self_attn_output)
        #print(f'self_attn_output.device: {self_attn_output.device}')
        #print(f'self_attn_output_norm.device: {self_attn_output_norm.device}')

        feedforward_output = self.feedforward(self_attn_output_norm)
        feedforward_output = self_attn_output + self.dropout(feedforward_output)
        #print(f'feedforward_output.device: {feedforward_output.device}')

        return feedforward_output

    def save_weights(self):
        try:
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            torch.save(self.state_dict(), self.weight_path)
        except Exception as e:
            print(e)

class BSLDecoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, vocab_size=3450, dropout=0.1, lr=0.001):
        super(BSLDecoder, self).__init__()

        self.vocab_size = vocab_size + 4
        self.embedding = nn.Embedding(self.vocab_size, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.masked_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.encoded_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.linear = nn.Linear(embed_dim, self.vocab_size)

        self.weight_path = "model/decoder_weights.pth"
        self.loaded_weights = False
        self.optimiser = torch.optim.AdamW(self.parameters(), lr=lr)
        self.SaLSA_optimiser = SaLSA(self.parameters())
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=self.vocab_size-2)

        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            print("Existing decoder weights loaded")
        else:
            self.initialise_weights()
            print("New decoder weights initialised")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def initialise_weights(self):
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def generate_mask(self, dimension):
        return torch.triu(torch.ones(dimension, dimension, dtype=torch.bool), diagonal=1)
        # return torch.triu(torch.ones(dimension, dimension) * float('-inf'), diagonal=1)

    def forward(self, input_tokens, encoder_outputs):
        # if (input_tokens >= self.vocab_size).any():
        #     print("Invalid token in input_tokens")
        # else:
        #     print("All tokens are valid")


        input_tokens = input_tokens.to(self.device)
        #print(f'input_tokens.device: {input_tokens.device}')
        encoder_outputs = encoder_outputs.to(self.device)
        #print(f'encoder_outputs.device: {encoder_outputs.device}')

        embedding = self.embedding(input_tokens)
        #print(f'embedding.device: {embedding.device}')
        positional_encoding = self.positional_encoding(embedding)
        positional_encoding_norm = self.norm1(positional_encoding)
        #print(f'positional_encoding.device: {positional_encoding.device}')
        #print(f'positional_encoding_norm.device: {positional_encoding_norm.device}')

        mask = self.generate_mask(input_tokens.shape[1]).to(self.device)
        #print(f'mask.device: {mask.device}')
        masked_mha_output, masked_mha_weights = self.masked_multihead_attn(
            positional_encoding_norm.to(self.device),
            positional_encoding_norm.to(self.device),
            positional_encoding_norm.to(self.device),
            attn_mask=mask
        )
        masked_mha_output = positional_encoding + self.dropout(masked_mha_output)
        masked_mha_output_norm = self.norm2(masked_mha_output)
        #print(f'masked_mha_output.device: {masked_mha_output.device}')
        #print(f'masked_mha_output_norm.device: {masked_mha_output_norm.device}')

        mha_output, mha_weights = self.encoded_multihead_attn(
            masked_mha_output_norm, encoder_outputs, encoder_outputs
        )
        mha_output = masked_mha_output + self.dropout(mha_output)
        mha_output_norm = self.norm3(mha_output)
        #print(f'mha_output.device: {mha_output.device}')
        #print(f'mha_output_norm.device: {mha_output_norm.device}')

        feedforward_output = self.feedforward(mha_output_norm)
        feedforward_output = mha_output + self.dropout(feedforward_output)
        #print(f'feedforward_output.device: {feedforward_output.device}')

        logits = self.linear(feedforward_output)
        # input(f'logits.device: {logits.device}')

        return logits.squeeze(0)

    def save_weights(self):
        try:
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            torch.save(self.state_dict(), self.weight_path)
        except Exception as e:
            print(e)

import random

class BSLTransformer():
    def __init__(self, embed_dim, vocab_size, tokenizer, holistic, num_heads=8, dropout=0.1, lr=0.01):
        self.encoder = BSLEncoder(embed_dim, num_heads=num_heads, dropout=dropout, lr=lr)
        self.decoder = BSLDecoder(embed_dim, num_heads=num_heads, vocab_size=vocab_size, dropout=dropout, lr=lr)
        self.tokenizer = tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.holistic = holistic

    def translate_from_file(self, file_path, max_length=50, step=1):
        cap = cv2.VideoCapture(file_path)

        if not cap.isOpened():
            print("Error: Could not open video file.")
            return

        input_sequence = []

        while cap.isOpened():
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step == 0:
                ret, frame = cap.read()
                if not ret:
                    break

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.holistic.process(image)
                landmark_vector = handle_landmarks(results)

                input_sequence.append(landmark_vector)

        cap.release()

        if len(input_sequence) == 0:
            print("Error: No landmarks extracted from video.")
            return
        
        input_tensor = torch.stack(input_sequence, dim=0).squeeze(1).to(self.device)  # Shape: (frames, 300)

        encoder_outputs = self.encoder(input_tensor)
        decoder_input = torch.tensor([self.tokenizer.token_to_id[self.tokenizer.start_token]], dtype=torch.long).to(self.device)
        predicted_subtitle = [self.tokenizer.token_to_id[self.tokenizer.start_token]]

        for _ in range(max_length):
            decoder_output = self.decoder(decoder_input, encoder_outputs)[-1, :]
            predicted = torch.argmax(decoder_output, dim=-1)

            if predicted.item() == self.tokenizer.end_token_index:
                break
            predicted_subtitle.append(predicted.item())
            decoder_input = torch.tensor(predicted_subtitle, dtype=torch.long).to(self.device)
        # return self.tokenizer.detokenize_subtitles(predicted_subtitle)
        k = list(self.tokenizer.id_to_token.keys())
        t = [random.choice(k) for _ in range(10)]
        print(f'predicted_tokens: {t}')
        print(f'predicted_subtitle: {self.tokenizer.detokenize_subtitles(t)}')
        return self.tokenizer.detokenize_subtitles(t)
    
    def live_translation(self, video_inputs, captions, max_length=5):
        input_sequence = []
        for frame in video_inputs:
            results = self.holistic.process(frame)
            landmark_vector = handle_landmarks(results)
            input_sequence.append(landmark_vector)
        
        input_tensor = torch.stack(input_sequence, dim=0).squeeze(1).to(self.device)  # Shape: (frames, 300)

        encoder_outputs = self.encoder(input_tensor)

        predicted_subtitle = self.tokenizer.tokenize_subtitles(self.tokenizer.pad(captions))[:-1]
        decoder_input = torch.tensor(predicted_subtitle, dtype=torch.long).to(self.device)

        k = list(self.tokenizer.id_to_token.keys())

        for _ in range(max_length):
            decoder_output = self.decoder(decoder_input, encoder_outputs)[-1, :]
            #predicted = torch.argmax(decoder_output, dim=-1) # TODO: add certainty threshold
            predicted = random.choice(k)

            if predicted == self.tokenizer.end_token_index:#.item() == self.tokenizer.end_token_index:
                break

            predicted_subtitle.append(predicted)#.item())
            decoder_input = torch.tensor(predicted_subtitle, dtype=torch.long).to(self.device)

        return self.tokenizer.detokenize_subtitles(predicted_subtitle)
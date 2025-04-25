import torch
import torch.nn as nn
import os
import cv2
import math
from preprocessing.process_landmarks import handle_landmarks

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
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)
    

class BSLEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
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

    def forward(self, src, src_key_padding_mask=None):
        # Computes Multi-head self attention on positional encoding: (batch_size, frames, embed_dim) -> (batch_size, frames, embed_dim)        
        #print(f'encoder layer: raw shape: {src.shape}')
        attn_out, _ = self.MHSelfAttention(src, src, src, key_padding_mask=src_key_padding_mask)
        #print(f'encoder layer: self attn shape: {src.shape}')
        src = self.norm1(src + self.dropout(attn_out))
        #print(f'encoder layer: normalised shape: {src.shape}')

        # Comletes a feed forward on self attention output: (batch_size, frames, embed_dim) -> (batch_size, frames, embed_dim)self_attn_output, _ = self.MHSelfAttention(src, src, src, key_padding_mask=src_key_padding_mask)
        ff_out = self.feedforward(src)
        #print(f'encoder layer: feedforward shape: {src.shape}')
        src = self.norm2(src + self.dropout(ff_out))
        #print(f'encoder layer: normalised2 shape: {src.shape}')

        return src

class BSLLayeredEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, num_layers=6, dropout=0.1, lr=0.001):
        '''
            Transformer Encoder for sequences of 300x1 vectors.

            The input is expected to be a batch of sequences of shape (batch_size, seq_len, 300, 1).
            It is projected to (seq_len, batch_size, embed_dim) before passing through the transformer layers.
        '''

        super(BSLLayeredEncoder, self).__init__()

        self.embedding = nn.Linear(300, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.forward_layers = nn.ModuleList([
            BSLEncoderLayer(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout) for i in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        self.weight_path = "model/encoder_weights.pth"
        self.loaded_weights = False

        self.optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

        # Loads weights if available
        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            #print("Existing encoder weights loaded")
        else:
            self.initialise_weights()
            #print("New encoder weights initialised")

        if torch.cuda.is_available():
            self.gpu_available = True

    def initialise_weights(self):
        '''
            initialise weights using Xavier uniform distribution.
        '''
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, src, src_key_padding_mask):
        '''
            Generates the encoding of the landmark data
        
            Input: tensor of (batch_size, frames, 300) landmarks
            Output: tensor of (batch_size, seq_len, embed_dim)
        '''
        # Generates embedding of landmarks: (batch_size, frames, 300) -> (batch_size, frames, embed_dim)
        #print(f'encoder: raw shape: {src.shape}')
        src = self.embedding(src)
        #print(f'encoder: embedded shape: {src.shape}')

        # Adds positional encoding to embedding: (batch_size, frames, embed_dim) -> (batch_size, frames, embed_dim)
        # src = self.positional_encoding(src)
        # #print(f'encoder: positional encoding shape: {src.shape}')

        # Performs encoding for each layer in stack: (batch_size, frames, embed_dim) -> (batch_size, frames, embed_dim)
        for layer in self.forward_layers:
            src = layer(src, src_key_padding_mask)
        #print(f'encoder: encoded shape: {src.shape}')

        src = self.norm(src)
        #print(f'encoder: norm shape: {src.shape}')

        return src
        # return self.norm(src)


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
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()

        self.masked_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)

        self.encoded_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)
    
    def forward(self, tgt, encoding, tgt_mask=None, tgt_key_padding_mask=None, encoding_key_padding_mask=None):
        masked_mha_output, masked_mha_weights = self.masked_multihead_attn(tgt, tgt, tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
        #print(f'decoder layer: masked attn shape: {tgt.shape}')
        tgt = self.norm1(tgt + self.dropout(masked_mha_output))
        #print(f'decoder layer: norm1 shape: {tgt.shape}')

        mha_output, mha_weights = self.encoded_multihead_attn(tgt, encoding, encoding, key_padding_mask=encoding_key_padding_mask)
        #print(f'decoder layer: mha shape: {tgt.shape}')
        tgt = self.norm2(tgt + mha_output)
        #print(f'decoder layer: norm2 shape: {tgt.shape}')

        feedforward_output = self.feedforward(tgt)
        #print(f'decoder layer: feedforward shape: {tgt.shape}')
        tgt = self.norm3(tgt + feedforward_output)
        #print(f'decoder layer: norm3 shape: {tgt.shape}')

        return tgt

class BSLLayeredDecoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, num_layers=6, vocab_size=3450, dropout=0.1, lr=0.001):
        """
            Transformer Decoder for text sequences.
            
            Input: Sentence of token indices (batch_size, seq_len)
            Output: Probability distribution over vocab (seq_len, vocab_size)
        """

        super(BSLLayeredDecoder, self).__init__()

        self.vocab_size = vocab_size + 4  # Adds 4 to vocab size for start, end, pad and unknown tokens
        self.embedding = nn.Embedding(self.vocab_size, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.decoder_layers = nn.ModuleList([
            BSLDecoderLayer(embed_dim, num_heads, dropout) for i in range(num_layers)
        ])

        self.linear = nn.Linear(embed_dim, self.vocab_size)

        self.weight_path = "model/decoder_weights.pth"
        self.loaded_weights = False
        self.optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

        # Load weights if available
        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            #print("Existing decoder weights loaded")
        else:
            self.initialise_weights()
            #print("New decoder weights initialised")

        if torch.cuda.is_available():
            self.gpu_available = True

    def initialise_weights(self):
        """
            Initialise weights using Xavier uniform distribution.
        """
        for param in self.parameters():
            if param.dim() > 1:  # Apply only to weight tensors, not biases
                nn.init.xavier_uniform_(param)

    def generate_mask(self, dimension):
        """
            Generates a (dimension, dimension) tensor mask, where all values
            above the diagonal are 0
        """
        mask = torch.triu(torch.ones(dimension, dimension), diagonal=1).bool()
        return mask.masked_fill(mask, float('-inf'))

    def forward(self, tgt, encoding, tgt_mask=None, tgt_key_padding_mask=None, encoding_key_padding_mask=None):
        '''
            Inputs: Tensor of (seq_len) tokens, shifted right (e.g. ([5739, 408, ...]))
                    Tensor of (batch_size, seq_len, embed_dim) encodings, generated by encoder
            Outputs: Tensor of (batch_size, seq_len, vocab_size) logits
        ''' 
        batch_size, tgt_seq_len = tgt.size()
        
        # Embeds the tgt: (batch_size, seq_len) -> (batch_size, seq_len, embed_dim)
        #print(f'decoder: raw shape: {tgt.shape}')
        tgt = self.embedding(tgt)

        # Gets positional encoding of the embeddings: (batch_size, seq_len, embed_dim) -> (batch_size, seq_len, embed_dim)
        #print(f'decoder: embedded shape: {tgt.shape}')
        tgt = self.positional_encoding(tgt)
        #print(f'decoder: positional encoding shape: {tgt.shape}')

        if tgt_mask is None:
            seq_len = tgt.size(1)
            tgt_mask = self.generate_mask(seq_len).to(tgt.device)
        #print(f'decoder: mask shape: {tgt.shape}')

        for layer in self.decoder_layers:
            # tgt, encoding, tgt_mask=None, tgt_key_padding_mask=None, encoding_key_padding_mask=None
            tgt = layer(tgt,
                        encoding,
                        tgt_mask=tgt_mask,
                        tgt_key_padding_mask=tgt_key_padding_mask,
                        encoding_key_padding_mask=encoding_key_padding_mask
                        )
        #print(f'decoder: decoded shape: {tgt.shape}')

        # Calculates output logits: (batch_size, seq_len, embed_dim) -> (batch_size, seq_len, vocab_size)
        logits = self.linear(tgt)
        #print(f'decoder: logits shape: {tgt.shape}')

        return logits
    
    def save_weights(self):
        """
            Saves learned weights to a file.
        """
        try:
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            torch.save(self.state_dict(), self.weight_path)
        except Exception as e:
            print(e)


import random

class BSLTransformer():
    def __init__(self, embed_dim, vocab_size, tokenizer, holistic, encode_layers=6, decode_layers=6, num_heads=8, dropout=0.1, lr=0.01):
        self.encoder = BSLLayeredEncoder(embed_dim, num_heads=num_heads, num_layers=encode_layers, dropout=dropout, lr=lr)
        self.decoder = BSLLayeredDecoder(embed_dim, num_heads=num_heads, num_layers=decode_layers, vocab_size=vocab_size, dropout=dropout, lr=lr)
        self.tokenizer = tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.holistic = holistic

    def translate_from_file(self, file_path, max_length=50, step=1):
        cap = cv2.VideoCapture(file_path)

        if not cap.isOpened():
            #print("Error: Could not open video file.")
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
            #print("Error: No landmarks extracted from video.")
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
        #print(f'predicted_tokens: {t}')
        #print(f'predicted_subtitle: {self.tokenizer.detokenize_subtitles(t)}')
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
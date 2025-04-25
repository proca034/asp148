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
    
class BSLEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.1, lr=0.001):
        '''
            Transformer Encoder for sequences of 300x1 vectors.

            The input is expected to be a batch of sequences of shape (batch_size, seq_len, 300, 1).
            It is projected to (seq_len, batch_size, embed_dim) before passing through the transformer layers.
        '''

        super(BSLEncoder, self).__init__()

        self.embed = nn.Linear(300, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.MHSelfAttention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.weight_path = "model/encoder_weights.pth"
        self.loaded_weights = False

        self.optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

        # Loads weights if available
        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            print("Existing encoder weights loaded")
        else:
            self.initialise_weights()
            print("New encoder weights initialised")

        if torch.cuda.is_available():
            self.gpu_available = True

    def initialise_weights(self):
        '''
            initialise weights using Xavier uniform distribution.
        '''
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def add_and_norm(self, x, skiplayer):
        return self.norm(x + self.dropout(skiplayer))

    def forward(self, landmark_tensor):
        '''
            Generates the encoding of the landmark data
        
            Input: tensor of (frames, 300) landmarks
            Output: ???
        '''
        # Generates embedding of landmarks: (frames, 300) -> (frames, embed_dim)
        embedding = self.embed(landmark_tensor)

        # Adds positional encoding to embedding: (frames, embed_dim) -> (frames, embed_dim)
        positional_encoding = self.positional_encoding(embedding)

        # Computes Multi-head self attention on positional encoding: (frames, embed_dim) -> (frames, embed_dim)
        self_attn_output, self_attn_output_weights = self.MHSelfAttention(positional_encoding, positional_encoding, positional_encoding)
        self_attn_output = self.add_and_norm(positional_encoding, self_attn_output)

        # Comletes a feed forward on self attention output: (frames, embed_dim) -> (frames, embed_dim)
        feedforward_output = self.feedforward(self_attn_output)
        feedforward_output = self.add_and_norm(self_attn_output, feedforward_output)

        return feedforward_output

    def save_weights(self):
        '''
            Saves learned weights to a file.
        '''
        try:
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            torch.save(self.state_dict(), self.weight_path)
        except Exception as e:
            print(e)

class BSLDecoder(nn.Module):
    def __init__(self, embed_dim, num_heads=8, vocab_size=3450, dropout=0.1, lr=0.001):
        """
            Transformer Decoder for text sequences.
            
            Input: Sentence of token indices (batch_size, seq_len)
            Output: Probability distribution over vocab (seq_len, vocab_size)
        """

        super(BSLDecoder, self).__init__()

        self.vocab_size = vocab_size + 4 # Adds 4 to vocab size for start, end, pad and unknown tokens
        self.embedding = nn.Embedding(self.vocab_size, embed_dim) # Adds 3 to vocab size for start, end and pad tokens
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.masked_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)

        self.encoded_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.linear = nn.Linear(embed_dim, self.vocab_size)
        # self.softmax = nn.Softmax(dim=1)
        
        self.weight_path = "model/decoder_weights.pth"
        self.loaded_weights = False
        self.optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()
        
        # Load weights if available
        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            print("Existing decoder weights loaded")
        else:
            self.initialise_weights()
            print("New decoder weights initialised")

        if torch.cuda.is_available():
            self.gpu_available = True

    def initialise_weights(self):
        """
            initialise weights using Xavier uniform distribution.
        """
        for param in self.parameters():
            if param.dim() > 1:  # Apply only to weight tensors, not biases
                nn.init.xavier_uniform_(param)

    def add_and_norm(self, x, skiplayer):
        return self.norm(x + self.dropout(skiplayer))

    def generate_mask(self, dimension):
        """
            Generates a (dimension,dimension) tensor mask, where all values
            above the diagonal are 0
        """
        return torch.tril(torch.ones(dimension, dimension))

    def forward(self, input_tokens, encoder_outputs):
        '''
            Inputs: Tensor of (seq_len) tokens, shifted right (e.g. ([5739, 408, ...]))
                    Tensor of () encodings, generated by encoder
            Outputs: Tensor of () tokens
        ''' 
        # Embeds the input_tokens: (seq_len) -> (seq_len, embed_dim)
        embedding = self.embedding(input_tokens)

        # Gets positional encoding of the embeddings: (seq_len, embed_dim) -> (seq_len, embed_dim)
        positional_encoding = self.positional_encoding(embedding)

        # Calculates attention using a mask of positional_encoding: (seq_len, embed_dim) -> (seq_len, embed_dim)
        mask = self.generate_mask(input_tokens.shape[0])
        masked_mha_output, masked_mha_weights = self.masked_multihead_attn(positional_encoding, positional_encoding, positional_encoding, attn_mask=mask)
        masked_mha_output = self.add_and_norm(positional_encoding, masked_mha_output)

        # Calculates attention of positional_encoding using encoder outputs: (seq_len, embed_dim) -> (seq_len, embed_dim)
        mha_output, mha_weights = self.encoded_multihead_attn(masked_mha_output, encoder_outputs, encoder_outputs) # TODO: check
        mha_output = self.add_and_norm(masked_mha_output, mha_output)

        # Performs a feedforward run on mha_output: (seq_len, embed_dim) -> (seq_len, embed_dim)
        feedforward_output = self.feedforward(mha_output) # TODO: check
        feedforward_output = self.add_and_norm(mha_output, feedforward_output)

        # Calculates output probs. (seq_len, embed_dim) -> (seq_len, vocab_size)
        linear = self.linear(feedforward_output)

        return linear
    
    def save_weights(self):
        """
            Saves learned weights to a file.
        """
        # print("Decoder weights saved!")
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
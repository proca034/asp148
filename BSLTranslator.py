import torch
import torch.nn as nn
import os
import cv2
from preprocessing.process_landmarks import handle_landmarks

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].to(x.device)
    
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

        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.attn_dropout = nn.Dropout(dropout)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.feedforward_norm = nn.LayerNorm(embed_dim)
        self.feedforward_dropout = nn.Dropout(dropout)

        self.weight_path = "model/encoder_weights.pth"
        self.loaded_weights = False

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()  # TODO: Consider criterion

        # Loads weights if available
        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            print("Existing encoder weights loaded")
        else:
            self.initialize_weights()
            print("New encoder weights initialized")

        if torch.cuda.is_available():
            self.gpu_available = True

    def initialize_weights(self):
        '''
            Initialize weights using Xavier uniform distribution.
        '''
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, input_tensor, embedded=False):
        '''
            Forward pass for encoding attention and feedforward layers.

            Input Shape: (batch_size, seq_len, 300, 1)
            Output Shape: (batch_size, seq_len, embed_dim)
        '''

        if not embedded:
            input_tensor = input_tensor.squeeze(-1)
            input_tensor = self.embed(input_tensor)
        input_tensor = input_tensor.unsqueeze(0)
        input_tensor = self.positional_encoding(input_tensor) 
        
        input_tensor = input_tensor.permute(1, 0, 2)

        attn_output, _ = self.attention(input_tensor, input_tensor, input_tensor)
        attn_output = attn_output + self.attn_dropout(attn_output)
        attn_output = self.attn_norm(attn_output)

        feed_output = self.feedforward(attn_output)
        feed_output = feed_output + self.feedforward_dropout(feed_output)
        feed_output = self.feedforward_norm(feed_output)

        return feed_output.permute(1, 0, 2)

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
    def __init__(self, embed_dim, num_heads=8, vocab_size=3450, dropout=0.1, lr=0.01):
        """
            Transformer Decoder for text sequences.
            
            Input: Sentence of token indices (batch_size, seq_len)
            Output: Probability distribution over vocab (batch_size, seq_len, vocab_size)
        """

        super(BSLDecoder, self).__init__()

        self.vocab_size = vocab_size + 3
        self.embedding = nn.Embedding(self.vocab_size, embed_dim) # Adds 3 to vocab size for start, end and pad tokens
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.masked_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.masked_norm = nn.LayerNorm(embed_dim)
        self.masked_dropout = nn.Dropout(dropout)

        self.encoded_multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.encoded_multihead_norm = nn.LayerNorm(embed_dim)
        self.encoded_multihead_dropout = nn.Dropout(dropout)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.feedforward_norm = nn.LayerNorm(embed_dim)
        self.feedforward_dropout = nn.Dropout(dropout)

        self.linear = nn.Linear(embed_dim, self.vocab_size)
        self.softmax = nn.Softmax(dim=-1)
        
        self.weight_path = "model/decoder_weights.pth"
        self.loaded_weights = False
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()  # TODO: Consider criterion

        # Load weights if available
        if os.path.exists(self.weight_path):
            self.load_state_dict(torch.load(self.weight_path))
            self.loaded_weights = True
            print("Existing decoder weights loaded")
        else:
            self.initialize_weights()
            print("New decoder weights initialized")

        if torch.cuda.is_available():
            self.gpu_available = True

    def initialize_weights(self):
        """
            Initialize weights using Xavier uniform distribution.
        """
        for param in self.parameters():
            if param.dim() > 1:  # Apply only to weight tensors, not biases
                nn.init.xavier_uniform_(param)

    def generate_mask(self, seq_len, device):
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, output_tokens, encoder_outputs):
        """
            Forward pass of the decoder.

            Inputs:
            - output_tokens: (batch_size, seq_len) tokenized sentence
            - encoder_outputs: (seq_len, batch_size, embed_dim) encoded representations

            Output:
            - Logits over vocabulary: (batch_size, 1, vocab_size)
        """

        if encoder_outputs.dim() == 2:
            encoder_outputs = encoder_outputs.unsqueeze(0)

        batch_size, seq_len = output_tokens.shape

        embedding = self.embedding(output_tokens)
        embedding = self.positional_encoding(embedding)

        embedding = embedding.permute(1, 0, 2)

        causal_mask = self.generate_mask(seq_len, output_tokens.device)

        masked_attn_output, _ = self.masked_multihead_attn(embedding, embedding, embedding, attn_mask=causal_mask)
        masked_attn_output = masked_attn_output + self.masked_dropout(masked_attn_output)
        masked_attn_output = self.masked_norm(masked_attn_output)

        encoded_attn_output, _ = self.encoded_multihead_attn(masked_attn_output, encoder_outputs, encoder_outputs)
        encoded_attn_output = encoded_attn_output + self.encoded_multihead_dropout(encoded_attn_output)
        encoded_attn_output = self.encoded_multihead_norm(encoded_attn_output)

        feed_output = self.feedforward(encoded_attn_output)
        feed_output = feed_output + self.feedforward_dropout(feed_output)
        feed_output = self.feedforward_norm(feed_output)

        logits = self.linear(feed_output)
        logits = logits.permute(1, 0, 2)
        
        return logits
    
    def save_weights(self):
        """
            aves learned weights to a file.
        """
        # print("Decoder weights saved!")
        try:
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            torch.save(self.state_dict(), self.weight_path)
        except Exception as e:
            print(e)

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

        input_tensor = torch.stack(input_sequence, dim=0).squeeze(1).to(self.device)  # Shape: (seq_len, 300)

        encoder_outputs = self.encoder(input_tensor)

        decoder_input = torch.tensor([[self.tokenizer.token_to_id[self.tokenizer.start_token]]], dtype=torch.long).to(self.device)

        self.encoder.optimizer.zero_grad()
        self.decoder.optimizer.zero_grad()

        predicted_subtitle = []

        for _ in range(max_length):
            decoder_output = self.decoder(decoder_input, encoder_outputs)

            predicted = torch.argmax(decoder_output, dim=-1)
            predicted_subtitle.append(predicted.item())

            if predicted == self.tokenizer.end_token_index:
                break

            decoder_input = predicted
        
        return self.tokenizer.detokenize_subtitles(predicted_subtitle)
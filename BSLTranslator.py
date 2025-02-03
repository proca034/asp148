import os
import torch
import torch.nn as nn

class BSLEncoder(nn.Module):
    def __init__(self, input_size, hidden_size=500, num_layers=2, lr=0.001):
        """
            Initialises the Encoder

            MediaPipe Holistic has a maximum of:
            Pose landmarks: 33 landmarks
            Hand landmarks: 21 landmarks/hand
            Each data point is (x, y, z), so input size is 75x3
        """

        super(BSLEncoder, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

        self.weight_path = "model/encoder_weights.pth"
        self.loaded_weights = False

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss() # TODO: consider criterion

        # Load weights if available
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
            Initialize weights according to the Xavier uniform distribution
        '''
        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward(self, input):
        '''
            Feedforward for LSTM layers
        '''
        outputs, (hidden, cell) = self.lstm(input)
        return outputs, (hidden, cell)
    
    def save_weights(self):
        '''
            Saves learnt weights to file
        '''
        torch.save(self.state_dict(), self.weight_path)

class BSLDecoder(nn.Module):
    def __init__(self, output_size, hidden_size, num_layers=1, lr=0.001):
        """
            Initialises the Decoder

            MediaPipe Holistic has a maximum of:
            Pose landmarks: 33 landmarks
            Hand landmarks: 21 landmarks/hand
            Each data point is (x, y, z), so input size is 75x3
        """

        super(BSLDecoder, self).__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.attn = nn.Linear(hidden_size * 2, 1)  # Attention layer
        self.fc = nn.Linear(hidden_size, output_size)

        self.weight_path = "model/decoder_weights.pth"
        self.loaded_weights = False

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr)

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
        '''
            Initialize weights according to the Xavier uniform distribution
        '''
        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward(self, input, hidden, cell, encoder_outputs):
        '''
            Forward pass of the decoder
        '''
        attn_weights = torch.softmax(self.attn(torch.cat((hidden[-1].unsqueeze(1), encoder_outputs), dim=2)), dim=1)
        context_vector = torch.sum(attn_weights * encoder_outputs, dim=1, keepdim=True)
        embedded = self.embedding(input).unsqueeze(1)
        lstm_input = torch.cat((embedded, context_vector), dim=2)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        output = self.fc(output.squeeze(1))
        return output, hidden, cell, attn_weights.squeeze(2)
    
    def save_weights(self):
        '''
            Saves learnt weights to file
        '''
        torch.save(self.state_dict(), self.weight_path)
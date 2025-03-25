import numpy as np

class Tokenizer():
    def __init__(self, vocab):
        self.start_token = "<START>"
        self.end_token = "<END>"
        self.pad_token = "<PAD>"
    
        self.vocab = list(vocab) + [self.start_token, self.end_token, self.pad_token]
        self.end_token_index = self.vocab.index(self.end_token)
        
        self.token_to_id = {token: idx for idx, token in enumerate(self.vocab)}
        self.id_to_token = {idx: token for idx, token in enumerate(self.vocab)}

    def tokenize_subtitles(self, subtitles):
        '''Translates subtitles to tokens'''
        return [self.token_to_id.get(word, self.token_to_id[self.end_token]) for word in subtitles.split(" ")]

    def detokenize_subtitles(self, token_list):
        '''Translates tokens back to text'''
        return " ".join([self.id_to_token[token] for token in token_list])

    def pad(self, text):
        '''Pads with start and end tokens'''
        return f'{self.start_token} {text} {self.end_token}'
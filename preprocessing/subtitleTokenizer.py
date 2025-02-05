import numpy as np

class Tokenizer():
    def __init__(self, vocab):
        self.vocab = vocab
    
    def tokenize_subtitles(self, subtitles):
        '''
            Translates subtitles to tokens
        '''
        return [self.vocab.index(word) for word in subtitles.split(" ") if word in self.vocab]
    
    def detokenize_subtitles(self, token_list):
        '''
            Translates tokens to text
        '''
        return " ".join([self.vocab[token] for token in token_list])
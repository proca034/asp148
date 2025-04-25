import numpy as np

class Tokenizer():
    def __init__(self, vocab):
        self.start_token = "<start>"
        self.end_token = "<end>"
        self.pad_token = "<pad>"
        self.unkown_token = "<unk>"
        
        self.vocab = list(vocab) + [self.start_token, self.end_token, self.pad_token, self.unkown_token]
        self.end_token_index = self.vocab.index(self.end_token)
        self.unkown_token_index = self.vocab.index(self.unkown_token)
        self.pad_token_index = self.vocab.index(self.pad_token)

        self.token_to_id = {token: idx for idx, token in enumerate(self.vocab)}
        self.id_to_token = {idx: token for idx, token in enumerate(self.vocab)}

    def tokenize_subtitles(self, subtitles):
        '''Translates subtitles to tokens'''
        # print([word for word in subtitles.lower().split(" ")])
        # return [self.token_to_id.get(word) for word in subtitles.lower().split(" ")]
        return [self.token_to_id.get(word) if word in self.vocab else self.token_to_id[self.unkown_token] for word in subtitles.lower().split(" ")]

    def detokenize_subtitles(self, token_list):
        '''Translates tokens back to text'''
        token_list = list(map(lambda x : self.id_to_token.get(int(x)), token_list))
        # token_list = list(map(self.id_to_token.get, token_list))
        return " ".join([token for token in token_list])# if token not in [self.start_token, self.end_token]])

    def pad(self, text):
        '''Pads with start and end tokens'''
        return f'{self.start_token} {text} {self.end_token}'
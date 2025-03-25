import re
import string
import unidecode
import contractions
import spacy
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from word2number import w2n
from num2words import num2words
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

class TextNormaliser:
    def __init__(self):
        # TODO: change so lower, lemmetize, stop_words are set at initialisation
        # TODO: will save computation as will not need to be set every time
        self.nlp = spacy.load("en_core_web_sm")
        self.lemmatizer = WordNetLemmatizer()
        self.punctuation_table = str.maketrans('', '', string.punctuation)
        self.stop_words = set(stopwords.words('english'))# - {'is', 'are', 'was', 'were', 'be', 'being', 'been', 'am'}

    def get_wordnet_pos(self, word):
        # POS tagging with nltk
        tag = pos_tag([word])[0][1][0].upper()
        tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
        return tag_dict.get(tag, wordnet.NOUN)
    
    def lowercase(self, text):
        return text.lower()

    def remove_stop_words(self, text):
        return " ".join([w for w in text.split(" ") if not w.lower() in self.stop_words])
    
    def lemmetize(self, text):
        return self.lemmatizer.lemmatize(text)
    
    def remove_contractions(self, text):
        return contractions.fix(text)

    def normalize_text(self, text, lower=False, stop_words=False, lemmetize=False):
        '''
            Normalises text inputs
        '''
        text = self.remove_contractions(text) # remove contractions

        text = text.translate(self.punctuation_table) # drops punctuation
        text = re.sub(r'\b\d+\b', lambda match: num2words(int(match.group())), text) # converts numbers to words
        text = text.strip() # strips leading whitespace

        if lower:
            text = self.lowercase(text)
        if lemmetize:
            text = self.lemmetize(text)
        if stop_words:
            text = self.remove_stop_words(text)           

        return text
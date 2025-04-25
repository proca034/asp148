import re
import string
import unidecode
import contractions
# import spacy
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from word2number import w2n
from num2words import num2words
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

class TextNormaliser:
    def __init__(self):
        # self.nlp = spacy.load("en_core_web_sm")
        self.lemmetiser = WordNetLemmatizer()
        self.punctuation_table = str.maketrans('', '', string.punctuation)
        self.stop_words = set(stopwords.words('english'))
    
    def lowercase(self, text):
        return text.lower()

    def remove_stop_words(self, text):
        return " ".join([w for w in text.split(" ") if not w.lower() in self.stop_words])
    
    def lemmetise(self, text):
        return self.lemmetiser.lemmatize(text)

    def normalise_text(self, text, lower=False, stop_words=False, lemmetise=False):
        text = contractions.fix(text)
        text = text.translate(self.punctuation_table)
        text = re.sub(r'\b\d+\b', lambda match: num2words(int(match.group())), text)
        text = text.strip()
        text = self.lowercase(text)
        
        if lemmetise:
            text = self.lemmetise(text)
        if stop_words:
            text = self.remove_stop_words(text)           

        return text
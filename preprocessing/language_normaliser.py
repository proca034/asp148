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
        self.nlp = spacy.load("en_core_web_sm")
        self.lemmatizer = WordNetLemmatizer()
        self.punctuation_table = str.maketrans('', '', string.punctuation)
        self.stop_words = set(stopwords.words('english')) - {'is', 'are', 'was', 'were', 'be', 'being', 'been', 'am'}

    def get_wordnet_pos(self, word):
        # POS tagging with nltk
        tag = pos_tag([word])[0][1][0].upper()
        tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
        return tag_dict.get(tag, wordnet.NOUN)

    def normalize_text(self, text):
        '''
            Normalises text inputs
        '''
        normalized_sentences = []

        text = re.sub(' +', ' ', text)
        text = unidecode.unidecode(text)
        text = text.lower()
        text = contractions.fix(text)

        for sentence in sent_tokenize(text):
            sentence = sentence.translate(self.punctuation_table) # Removes punctuation
            sentence = re.sub(r'\b\d+\b', lambda match: num2words(int(match.group())), sentence) # Converts standalone numbers to words, skipping years and special cases
            sentence = sentence.strip() # Removes leading and trailing whitespace

            words = word_tokenize(sentence)

            filtered = [self.lemmatizer.lemmatize(word) for word in words] # Lemmatizes words
            processed_sentence = ' '.join(filtered)
            normalized_sentences.append(processed_sentence)

        return " ".join(normalized_sentences)
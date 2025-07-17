import nltk
from nltk.tokenize import word_tokenize
nltk.download('punkt')

def tokenize_query(text: str):
    return word_tokenize(text.lower())

"""Shared NLP preprocessing and linguistic analysis helpers."""
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer

_RESOURCES = [
    ('tokenizers/punkt', 'punkt'),
    ('tokenizers/punkt_tab', 'punkt_tab'),
    ('corpora/stopwords', 'stopwords'),
    ('corpora/wordnet', 'wordnet'),
    ('corpora/omw-1.4', 'omw-1.4'),
    ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
    ('chunkers/maxent_ne_chunker_tab', 'maxent_ne_chunker_tab'),
    ('corpora/words', 'words'),
]

def ensure_nltk_resources():
    for path, package in _RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

def preprocess_text(text, use_lemma=True):
    ensure_nltk_resources()
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words and len(w) > 1]
    if use_lemma:
        lemma = WordNetLemmatizer()
        tokens = [lemma.lemmatize(w) for w in tokens]
    else:
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)

def linguistic_analysis(text):
    ensure_nltk_resources()
    tokens = word_tokenize(str(text))
    pos = nltk.pos_tag(tokens)
    tree = nltk.ne_chunk(pos, binary=False)
    entities = []
    for node in tree:
        if hasattr(node, 'label'):
            name = ' '.join(w for w, _ in node.leaves())
            entities.append({'entity': name, 'type': node.label()})
    return pos, entities

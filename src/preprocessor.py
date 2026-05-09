"""
IMDB Sentiment Analysis - Preprocessing Module
All preprocessors in one file
"""

import re
import string
import joblib
import nltk
from collections import Counter

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, ne_chunk
from nltk.tree import Tree
from nltk.corpus import wordnet
from nltk import RegexpParser
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('maxent_ne_chunker', quiet=True)
nltk.download('maxent_ne_chunker_tab', quiet=True)
nltk.download('words', quiet=True)


class ClassicalPreprocessor:
    """Standard preprocessing for Classical ML"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stopwords = set(stopwords.words('english'))
        for neg_word in ["not", "no", "never", "n't", "nobody", "nothing", "neither", "nor"]:
            self.stopwords.discard(neg_word)
        self.vectorizer = None
    
    def basic_clean(self, text: str) -> str:
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    
    def preprocess(self, text: str) -> str:
        text = self.basic_clean(text).lower()
        sentences = sent_tokenize(text)
        processed = []
        for sent in sentences:
            tokens = word_tokenize(sent)
            tokens = [t for t in tokens if t not in string.punctuation]
            tokens = [t for t in tokens if t not in self.stopwords]
            tokens = [self.lemmatizer.lemmatize(t, pos='v') for t in tokens]
            processed.append(" ".join(tokens))
        return " ".join(processed)
    
    def fit_transform_vectorizer(self, texts, max_features=10000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range,
            min_df=2, max_df=0.95, sublinear_tf=True
        )
        return self.vectorizer.fit_transform(texts)
    
    def transform(self, texts):
        return self.vectorizer.transform(texts)
    
    def save_vectorizer(self, path='models/tfidf_vectorizer.pkl'):
        joblib.dump(self.vectorizer, path)
    
    def load_vectorizer(self, path='models/tfidf_vectorizer.pkl'):
        self.vectorizer = joblib.load(path)
    
    def save_full(self, path='models/classical_preprocessor.pkl'):
        joblib.dump(self, path)
    
    @staticmethod
    def load_full(path='models/classical_preprocessor.pkl'):
        return joblib.load(path)


class POSPreprocessor:
    """POS-aware preprocessing for accurate lemmatization"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stopwords = set(stopwords.words('english'))
        for neg_word in ["not", "no", "never", "n't", "nobody", "nothing", "neither", "nor"]:
            self.stopwords.discard(neg_word)
    
    def get_wordnet_pos(self, treebank_tag: str) -> str:
        if treebank_tag.startswith('J'): return wordnet.ADJ
        elif treebank_tag.startswith('V'): return wordnet.VERB
        elif treebank_tag.startswith('N'): return wordnet.NOUN
        elif treebank_tag.startswith('R'): return wordnet.ADV
        else: return wordnet.NOUN
    
    def preprocess(self, text: str) -> str:
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in string.punctuation]
        tokens = [t for t in tokens if t not in self.stopwords]
        pos_tags = pos_tag(tokens)
        processed = [self.lemmatizer.lemmatize(w, self.get_wordnet_pos(t)) for w, t in pos_tags]
        return " ".join(processed)
    
    def fit_transform_vectorizer(self, texts, max_features=10000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range,
            min_df=2, max_df=0.95, sublinear_tf=True
        )
        return self.vectorizer.fit_transform(texts)
    
    def transform(self, texts):
        return self.vectorizer.transform(texts)
    
    def save_full(self, path='models/pos_preprocessor.pkl'):
        joblib.dump(self, path)
    
    @staticmethod
    def load_full(path='models/pos_preprocessor.pkl'):
        return joblib.load(path)


class NERExtractor:
    """Named Entity Recognition for movie reviews"""
    
    def extract_entities(self, text: str) -> dict:
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        tree = ne_chunk(pos_tags)
        entities = {'PERSON': [], 'ORGANIZATION': [], 'GPE': []}
        for subtree in tree:
            if isinstance(subtree, Tree):
                entity_type = subtree.label()
                entity_text = " ".join([word for word, _ in subtree.leaves()])
                if entity_type in entities:
                    entities[entity_type].append(entity_text)
        return entities
    
    def get_ner_features(self, text: str) -> dict:
        entities = self.extract_entities(text)
        return {
            'person_count': len(entities['PERSON']),
            'org_count': len(entities['ORGANIZATION']),
            'gpe_count': len(entities['GPE']),
            'total_entities': sum(len(v) for v in entities.values())
        }
    
    def save_full(self, path='models/ner_extractor.pkl'):
        joblib.dump(self, path)
    
    @staticmethod
    def load_full(path='models/ner_extractor.pkl'):
        return joblib.load(path)


class ParseTreeAnalyzer:
    """Parse tree analysis for sentiment structure"""
    
    def __init__(self):
        self.grammar = r"""
            NP: {<DT|JJ|NN.*>+}
            VP: {<VB.*><NP|PP|CLAUSE>+$}
            PP: {<IN><NP>}
            CLAUSE: {<NP><VP>}
        """
        self.chunker = RegexpParser(self.grammar)
    
    def analyze_sentiment_structure(self, text: str) -> dict:
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        analysis = {
            'has_negation': False,
            'negation_words': [],
            'adjectives': [],
            'verbs': [],
            'noun_phrases': []
        }
        for word, tag in pos_tags:
            wl = word.lower()
            if wl in ['not', 'no', 'never', "n't", 'neither', 'nor']:
                analysis['has_negation'] = True
                analysis['negation_words'].append(wl)
            elif tag.startswith('JJ'):
                analysis['adjectives'].append(wl)
            elif tag.startswith('VB'):
                analysis['verbs'].append(wl)
            elif tag.startswith('NN'):
                analysis['noun_phrases'].append(wl)
        return analysis
    
    def get_parse_features(self, text: str) -> dict:
        analysis = self.analyze_sentiment_structure(text)
        total_words = len(text.split())
        return {
            'has_negation': int(analysis['has_negation']),
            'negation_count': len(analysis['negation_words']),
            'adj_count': len(analysis['adjectives']),
            'verb_count': len(analysis['verbs']),
            'noun_count': len(analysis['noun_phrases']),
            'adj_ratio': len(analysis['adjectives']) / max(total_words, 1),
            'neg_adj_combo': int(analysis['has_negation'] and len(analysis['adjectives']) > 0)
        }
    
    def save_full(self, path='models/parse_tree_analyzer.pkl'):
        joblib.dump(self, path)
    
    @staticmethod
    def load_full(path='models/parse_tree_analyzer.pkl'):
        return joblib.load(path)


if __name__ == "__main__":
    # Test all
    sample = "I was running and saw beautiful movies. Tom Hanks was not bad."
    
    print("Testing all preprocessors...")
    print(f"Classical: {ClassicalPreprocessor().preprocess(sample)}")
    print(f"POS:       {POSPreprocessor().preprocess(sample)}")
    print(f"NER:       {NERExtractor().extract_entities(sample)}")
    print(f"Parse:     {ParseTreeAnalyzer().analyze_sentiment_structure(sample)}")
"""
Prediction Module
Single function for sentiment prediction.
"""

import joblib
import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


class SentimentPredictor:
    """
    Production-ready sentiment predictor.
    Loads model and makes predictions.
    """
    
    def __init__(self, model_path: str = 'models/best_model.pkl',
                 vectorizer_path: str = 'models/tfidf_vectorizer.pkl'):
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        
        self.lemmatizer = WordNetLemmatizer()
        self.stopwords = set(stopwords.words('english'))
        for w in ["not","no","never","n't","nobody","nothing","neither","nor"]:
            self.stopwords.discard(w)
    
    def _preprocess(self, text: str) -> str:
        """Preprocess single text."""
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        sentences = sent_tokenize(text)
        processed = []
        for sent in sentences:
            tokens = word_tokenize(sent)
            tokens = [t for t in tokens if t not in '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~']
            tokens = [t for t in tokens if t not in self.stopwords]
            tokens = [self.lemmatizer.lemmatize(t, pos='v') for t in tokens]
            processed.append(" ".join(tokens))
        return " ".join(processed)
    
    def predict(self, text: str) -> dict:
        """
        Predict sentiment of a text.
        Returns: {'sentiment': str, 'confidence': float, 'label': int}
        """
        processed = self._preprocess(text)
        X = self.vectorizer.transform([processed])
        
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0].max()
        
        return {
            'text': text[:200],
            'sentiment': 'Positive' if pred == 1 else 'Negative',
            'confidence': round(float(proba), 4),
            'label': int(pred)
        }


# Simple function interface
def predict_sentiment(text: str) -> dict:
    """Quick prediction function."""
    predictor = SentimentPredictor()
    return predictor.predict(text)


if __name__ == "__main__":
    # Test
    texts = [
        "This movie was absolutely amazing!",
        "I hated every minute of this terrible film.",
        "It was okay, not great but not bad either."
    ]
    
    for text in texts:
        result = predict_sentiment(text)
        print(f"\n📝 {result['text'][:50]}...")
        print(f"   Sentiment: {result['sentiment']} ({result['confidence']*100:.1f}%)")
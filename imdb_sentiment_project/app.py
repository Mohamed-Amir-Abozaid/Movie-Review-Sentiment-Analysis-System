from flask import Flask, request, jsonify
import joblib
import re, string
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

# ── Load Model ──
model = joblib.load('models/best_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

# ── Preprocessor ──
class ClassicalPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stopwords = set(stopwords.words('english'))
        for w in ["not","no","never","n't","nobody","nothing","neither","nor"]:
            self.stopwords.discard(w)
    def preprocess(self, text):
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        sentences = sent_tokenize(text)
        processed = []
        for sent in sentences:
            tokens = word_tokenize(sent)
            tokens = [t for t in tokens if t not in string.punctuation]
            tokens = [t for t in tokens if t not in self.stopwords]
            tokens = [self.lemmatizer.lemmatize(t, pos='v') for t in tokens]
            processed.append(" ".join(tokens))
        return " ".join(processed)

prep = ClassicalPreprocessor()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    # Preprocess
    processed = prep.preprocess(text)
    X = vectorizer.transform([processed])
    
    # Predict
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0].max()
    
    return jsonify({
        'text': text[:200],
        'sentiment': 'Positive' if pred == 1 else 'Negative',
        'confidence': float(round(proba, 4)),
        'label': int(pred)
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
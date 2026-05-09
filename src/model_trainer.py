"""
Model Training Module
Trains and evaluates Classical ML models.
"""

import pandas as pd
import numpy as np
import joblib
import time
from typing import Dict, List, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocessor import ClassicalPreprocessor, POSPreprocessor


class ModelTrainer:
    """
    Trainer for sentiment analysis models.
    Supports multiple algorithms and preprocessing methods.
    """
    
    def __init__(self, preprocessor_type: str = 'classical'):
        self.preprocessor_type = preprocessor_type
        self.preprocessor = self._get_preprocessor()
        self.results = {}
    
    def _get_preprocessor(self):
        if self.preprocessor_type == 'classical':
            return ClassicalPreprocessor()
        elif self.preprocessor_type == 'pos':
            return POSPreprocessor()
        else:
            raise ValueError(f"Unknown preprocessor: {self.preprocessor_type}")
    
    def prepare_data(self, train_df: pd.DataFrame, valid_df: pd.DataFrame):
        """Preprocess and vectorize data."""
        print("🔄 Preprocessing...")
        train_processed = [self.preprocessor.preprocess(t) for t in train_df['text']]
        valid_processed = [self.preprocessor.preprocess(t) for t in valid_df['text']]
        
        print("🔄 Vectorizing...")
        X_train = self.preprocessor.fit_transform_vectorizer(train_processed)
        X_valid = self.preprocessor.transform(valid_processed)
        
        y_train = train_df['label'].values
        y_valid = valid_df['label'].values
        
        return X_train, X_valid, y_train, y_valid
    
    def train_models(self, X_train, y_train, X_valid, y_valid) -> Dict:
        """Train multiple models and compare."""
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
            'SVM (Linear)': SVC(kernel='linear', C=1.0, probability=True, random_state=42),
            'Naive Bayes': MultinomialNB(),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        }
        
        for name, model in models.items():
            print(f"\n🔄 Training {name}...")
            start = time.time()
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_valid)
            
            train_time = time.time() - start
            
            self.results[name] = {
                'model': model,
                'accuracy': accuracy_score(y_valid, y_pred),
                'precision': precision_score(y_valid, y_pred),
                'recall': recall_score(y_valid, y_pred),
                'f1': f1_score(y_valid, y_pred),
                'train_time': train_time,
                'predictions': y_pred
            }
            
            print(f"   ✅ Acc: {self.results[name]['accuracy']:.4f} | F1: {self.results[name]['f1']:.4f} | Time: {train_time:.2f}s")
        
        return self.results
    
    def get_best_model(self) -> Tuple[str, object]:
        """Return best model based on F1 score."""
        best_name = max(self.results, key=lambda x: self.results[x]['f1'])
        return best_name, self.results[best_name]['model']
    
    def save_best(self, path: str = 'models/best_model.pkl'):
        """Save best model and vectorizer."""
        best_name, best_model = self.get_best_model()
        joblib.dump(best_model, path)
        self.preprocessor.save()
        print(f"\n✅ Best model saved: {best_name}")


if __name__ == "__main__":
    # Example usage
    train_df = pd.read_csv('../data/Train.csv')
    valid_df = pd.read_csv('../data/Valid.csv')
    
    trainer = ModelTrainer(preprocessor_type='classical')
    X_train, X_valid, y_train, y_valid = trainer.prepare_data(train_df, valid_df)
    trainer.train_models(X_train, y_train, X_valid, y_valid)
    trainer.save_best()
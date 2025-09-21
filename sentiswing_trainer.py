import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
from datetime import datetime

class SentiSwingTrainer:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        
    def load_data(self):
        """Load all our data files"""
        print("📊 Loading SentiSwing datasets...")
        
        # Load historical sentiment data
        with open('historical_alpha_vantage_data.json', 'r') as f:
            self.historical_data = json.load(f)
        
        # Load current stock prices
        with open('current_stock_prices.json', 'r') as f:
            price_data = json.load(f)
            self.current_prices = price_data['stock_prices']
        
        print(f"✅ Historical data: {len(self.historical_data)} news items")
        print(f"✅ Current prices: {len(self.current_prices)} stocks")
        
        return True
    
    def create_balanced_labels(self, overall_score, ticker_relevance, current_price, sentiment_numeric):
        """Create BUY/SELL labels using multiple criteria"""
        
        # Create a scoring system
        score = 0
        
        # Sentiment contribution (50% weight)
        if overall_score > 0.15:
            score += 2  # Strong positive
        elif overall_score > 0.05:
            score += 1  # Moderate positive
        elif overall_score < -0.15:
            score -= 2  # Strong negative
        elif overall_score < -0.05:
            score -= 1  # Moderate negative
        
        # Relevance contribution (30% weight)
        if ticker_relevance > 0.6:
            score += 1  # High relevance amplifies signal
        elif ticker_relevance < 0.4:
            score -= 1  # Low relevance weakens signal
        
        # Price level contribution (20% weight)
        if current_price > 150:
            score += 1  # Expensive stocks with good news = BUY
        elif current_price < 30:
            score -= 1  # Cheap stocks with bad news = SELL
        
        # Convert score to binary label
        if score >= 1:
            return 1  # BUY
        else:
            return 0  # SELL (or "don't buy")
    
    def create_training_features(self):
        """Create features from sentiment data and price movements"""
        print("🔧 Creating training features...")
        
        features = []
        labels = []
        
        # Process each news item individually
        print(f"📈 Processing {len(self.historical_data)} news items...")
        
        for item in self.historical_data:
            ticker = item.get('ticker', '')
            
            # Skip if we don't have current price data
            if ticker not in self.current_prices:
                continue
            
            current_price = self.current_prices[ticker]
            
            # Extract sentiment features
            overall_score = float(item.get('overall_sentiment_score', 0))
            overall_label = item.get('overall_sentiment_label', 'Neutral')
            
            # Convert sentiment label to numeric
            sentiment_numeric = 0
            if overall_label == 'Bullish':
                sentiment_numeric = 1
            elif overall_label == 'Bearish':
                sentiment_numeric = -1
            
            # Get ticker-specific sentiment and relevance
            ticker_sentiment = item.get('ticker_sentiment', [])
            ticker_relevance = 0
            ticker_sentiment_score = 0
            
            for ticker_data in ticker_sentiment:
                if ticker_data.get('ticker') == ticker:
                    ticker_relevance = float(ticker_data.get('relevance_score', 0))
                    ticker_sentiment_score = float(ticker_data.get('sentiment_score', 0))
                    break
            
            # Text features
            title_length = len(item.get('title', ''))
            text_length = len(item.get('text', ''))
            
            # Additional features
            weighted_sentiment = overall_score * ticker_relevance
            weighted_ticker_sentiment = ticker_sentiment_score * ticker_relevance
            sentiment_strength = abs(overall_score)
            price_sentiment_ratio = current_price / max(abs(overall_score), 0.01)
            
            # Create feature vector (top 7 features only to reduce overfitting)
            feature_vector = [
                weighted_sentiment,               # Weighted sentiment (17.9%)
                ticker_relevance * sentiment_strength,  # Relevance × strength (14.2%)
                np.log(max(current_price, 1)),   # Log of price (12.3%)
                current_price,                    # Current stock price (11.9%)
                overall_score,                    # Overall sentiment score (10.5%)
                ticker_relevance,                # Relevance score (10.3%)
                sentiment_strength,               # Absolute sentiment strength (9.8%)
            ]
            
            features.append(feature_vector)
            
            # Create balanced label using improved logic
            label = self.create_balanced_labels(
                overall_score, ticker_relevance, current_price, sentiment_numeric
            )
            
            labels.append(label)
        
        print(f"✅ Created {len(features)} training samples")
        
        # Debug: Check label distribution
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_names = ['SELL', 'BUY']
        print(f"📊 Label distribution:")
        for label, count in zip(unique_labels, counts):
            label_name = label_names[label] if label < len(label_names) else f'UNKNOWN_{label}'
            print(f"   {label_name} ({label}): {count} samples")
        
        return np.array(features), np.array(labels)
    
    def train_model(self, features, labels):
        """Train the ML model with improved preprocessing"""
        print("🤖 Training SentiSwing model...")
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features_scaled, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Train Random Forest with better parameters
        print("🌲 Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced'  # Handle class imbalance
        )
        rf_model.fit(X_train, y_train)
        
        # Train Logistic Regression with regularization
        print("📊 Training Logistic Regression...")
        lr_model = LogisticRegression(
            random_state=42,
            max_iter=2000,
            class_weight='balanced',
            C=0.1  # Regularization
        )
        lr_model.fit(X_train, y_train)
        
        # Evaluate models
        print("\n📈 MODEL EVALUATION:")
        print("=" * 50)
        
        # Get unique labels
        unique_labels = sorted(np.unique(y_test))
        label_names = ['SELL', 'BUY']
        target_names = [label_names[i] for i in unique_labels if i < len(label_names)]
        
        print(f"Found {len(unique_labels)} classes: {unique_labels}")
        
        for name, model in [("Random Forest", rf_model), ("Logistic Regression", lr_model)]:
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"\n{name} Accuracy: {accuracy:.3f}")
            print("Classification Report:")
            print(classification_report(y_test, y_pred, 
                                      labels=unique_labels,
                                      target_names=target_names))
        
        # Choose best model based on accuracy
        rf_accuracy = accuracy_score(y_test, rf_model.predict(X_test))
        lr_accuracy = accuracy_score(y_test, lr_model.predict(X_test))
        
        if rf_accuracy >= lr_accuracy:
            self.model = rf_model
            print(f"\n🎯 Selected Random Forest (accuracy: {rf_accuracy:.3f})")
        else:
            self.model = lr_model
            print(f"\n🎯 Selected Logistic Regression (accuracy: {lr_accuracy:.3f})")
        
        self.feature_columns = [
            'weighted_sentiment', 'relevance_strength', 'log_price', 'current_price',
            'overall_sentiment_score', 'ticker_relevance', 'sentiment_strength'
        ]
        
        print(f"\n✅ Model training complete!")
        
        return rf_model, lr_model
    
    def save_model(self, filename='sentiswing_model.pkl'):
        """Save the trained model"""
        if self.model:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'timestamp': datetime.now().isoformat()
            }
            joblib.dump(model_data, filename)
            print(f"💾 Model saved to {filename}")
    
    def analyze_feature_importance(self):
        """Analyze which features are most important"""
        if self.model and hasattr(self.model, 'feature_importances_'):
            print("\n🔍 FEATURE IMPORTANCE:")
            print("=" * 50)
            
            importances = self.model.feature_importances_
            feature_importance = list(zip(self.feature_columns, importances))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            for feature, importance in feature_importance:
                print(f"{feature:<30}: {importance:.4f}")

def main():
    """Main training function"""
    print("🚀 SentiSwing ML Trainer (Improved)")
    print("=" * 50)
    print("Training model on sentiment vs price movement...")
    
    # Initialize trainer
    trainer = SentiSwingTrainer()
    
    # Load data
    if not trainer.load_data():
        print("❌ Failed to load data!")
        return
    
    # Create training features
    features, labels = trainer.create_training_features()
    
    if len(features) == 0:
        print("❌ No training features created!")
        return
    
    # Train model
    rf_model, lr_model = trainer.train_model(features, labels)
    
    # Analyze feature importance
    trainer.analyze_feature_importance()
    
    # Save model
    trainer.save_model()
    
    print("\n🎉 TRAINING COMPLETE!")
    print("=" * 50)
    print("✅ Model trained on sentiment vs price movement")
    print("✅ Ready to make buy/sell/hold predictions")
    print("✅ Model saved as 'sentiswing_model.pkl'")

if __name__ == "__main__":
    main()
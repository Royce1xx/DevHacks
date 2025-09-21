#!/usr/bin/env python3
"""
SentiSwing Live Predictor - Interactive Version
Makes BUY/SELL recommendations using recent news sentiment
"""

import json
import joblib
import numpy as np
import re

class SentiSwingPredictor:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.recent_news = []
        self.current_prices = {}
        
    def load_model(self, model_path='sentiswing_model.pkl'):
        """Load the trained model"""
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.feature_columns = model_data['feature_columns']
            print(f"✅ Model loaded from {model_path}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def load_data(self):
        """Load recent news and current stock prices"""
        try:
            # Load recent news data
            with open('alpha_vantage_data.json', 'r') as f:
                self.recent_news = json.load(f)
            print(f"✅ Loaded {len(self.recent_news)} recent news items")
            
            # Load current stock prices
            with open('current_stock_prices.json', 'r') as f:
                price_data = json.load(f)
                self.current_prices = price_data['stock_prices']
            print(f"✅ Loaded prices for {len(self.current_prices)} stocks")
            
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def aggregate_sentiment_by_ticker(self, ticker):
        """Aggregate sentiment data for a specific ticker"""
        ticker_data = []
        
        for news_item in self.recent_news:
            # Check if ticker appears in the news
            title = news_item.get('title', '')
            text = news_item.get('text', '')
            combined_text = f"{title} {text}".upper()
            
            # Skip invalid tickers
            invalid_tickers = ['MARKET', 'UNKNOWN', 'CRYPTO', 'FOREX', 'BITCOIN', 'BTC', 'ETH']
            if ticker.upper() in invalid_tickers:
                continue
                
            if ticker.upper() in combined_text:
                # Extract sentiment data
                overall_score = float(news_item.get('overall_sentiment_score', 0))
                ticker_sentiment = news_item.get('ticker_sentiment', [])
                
                # Find ticker-specific sentiment
                ticker_sentiment_score = 0
                ticker_relevance = 0
                
                for ts in ticker_sentiment:
                    if ts.get('ticker', '').upper() == ticker.upper():
                        ticker_sentiment_score = float(ts.get('ticker_sentiment_score', 0))
                        ticker_relevance = float(ts.get('relevance_score', 0))
                        break
                
                # If no ticker-specific data, use overall
                if ticker_relevance == 0:
                    ticker_relevance = 0.5  # Default relevance
                    ticker_sentiment_score = overall_score
                
                ticker_data.append({
                    'overall_score': overall_score,
                    'ticker_sentiment_score': ticker_sentiment_score,
                    'ticker_relevance': ticker_relevance,
                    'title': title,
                    'text': text[:100] + '...' if len(text) > 100 else text
                })
        
        return ticker_data
    
    def create_features(self, ticker_data, current_price):
        """Create feature vector for prediction"""
        if not ticker_data:
            return None
        
        # Calculate aggregated metrics
        overall_scores = [item['overall_score'] for item in ticker_data]
        ticker_scores = [item['ticker_sentiment_score'] for item in ticker_data]
        relevance_scores = [item['ticker_relevance'] for item in ticker_data]
        
        # Weighted averages
        total_relevance = sum(relevance_scores)
        if total_relevance == 0:
            return None
            
        weighted_sentiment = sum(s * r for s, r in zip(overall_scores, relevance_scores)) / total_relevance
        weighted_ticker_sentiment = sum(s * r for s, r in zip(ticker_scores, relevance_scores)) / total_relevance
        
        # Additional metrics
        avg_relevance = np.mean(relevance_scores)
        sentiment_strength = abs(weighted_sentiment)
        
        # Create feature vector (same as training)
        feature_vector = [
            weighted_sentiment,                           # Weighted sentiment
            avg_relevance * sentiment_strength,          # Relevance × strength
            np.log(max(current_price, 1)),              # Log of price
            current_price,                               # Current stock price
            weighted_sentiment,                          # Overall sentiment score
            avg_relevance,                              # Ticker relevance
            sentiment_strength                           # Sentiment strength
        ]
        
        return feature_vector
    
    def predict(self, ticker):
        """Make BUY/SELL prediction for a ticker"""
        ticker = ticker.upper().strip()
        
        # Check if we have price data
        if ticker not in self.current_prices:
            return {
                'ticker': ticker,
                'prediction': 'UNKNOWN',
                'confidence': 0,
                'reason': f'No price data available for {ticker}',
                'news_count': 0,
                'current_price': 0
            }
        
        current_price = self.current_prices[ticker]
        
        # Get sentiment data for ticker
        ticker_data = self.aggregate_sentiment_by_ticker(ticker)
        
        if not ticker_data:
            return {
                'ticker': ticker,
                'prediction': 'UNKNOWN',
                'confidence': 0,
                'reason': f'No recent news found for {ticker}',
                'news_count': 0,
                'current_price': current_price
            }
        
        # Create features
        features = self.create_features(ticker_data, current_price)
        if features is None:
            return {
                'ticker': ticker,
                'prediction': 'UNKNOWN',
                'confidence': 0,
                'reason': f'Could not create features for {ticker}',
                'news_count': len(ticker_data),
                'current_price': current_price
            }
        
        # Make prediction
        features_array = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features_array)[0]
        probabilities = self.model.predict_proba(features_array)[0]
        
        # Map prediction to label
        prediction_label = 'BUY' if prediction == 1 else 'SELL'
        confidence = max(probabilities) * 100
        
        # Calculate sentiment summary
        avg_sentiment = np.mean([item['overall_score'] for item in ticker_data])
        avg_relevance = np.mean([item['ticker_relevance'] for item in ticker_data])
        
        return {
            'ticker': ticker,
            'prediction': prediction_label,
            'confidence': round(confidence, 1),
            'current_price': current_price,
            'news_count': len(ticker_data),
            'avg_sentiment': round(avg_sentiment, 3),
            'avg_relevance': round(avg_relevance, 3),
            'reason': f'Based on {len(ticker_data)} news items with {avg_sentiment:.3f} avg sentiment'
        }

def main():
    """Interactive predictor"""
    print("🚀 SentiSwing Live Predictor")
    print("=" * 50)
    
    predictor = SentiSwingPredictor()
    
    # Load model and data
    if not predictor.load_model():
        print("❌ Failed to load model. Make sure sentiswing_model.pkl exists.")
        return
    
    if not predictor.load_data():
        print("❌ Failed to load data files.")
        return
    
    print(f"\n📊 Ready to make predictions!")
    
    # Get ticker from user
    ticker = input("\n🎯 Enter stock ticker: ").strip().upper()
    
    if not ticker:
        print("❌ No ticker entered!")
        return
    
    print(f"\n🎯 Making prediction for {ticker}...")
    
    # Make prediction
    result = predictor.predict(ticker)
    
    print(f"\n🎯 PREDICTION FOR {result['ticker']}")
    print("=" * 40)
    print(f"📊 Recommendation: {result['prediction']}")
    print(f"🎯 Confidence: {result['confidence']}%")
    print(f"💰 Current Price: ${result['current_price']}")
    print(f"📰 News Items: {result['news_count']}")
    print(f"😊 Avg Sentiment: {result['avg_sentiment']}")
    print(f"🔗 Avg Relevance: {result['avg_relevance']}")
    print(f"💡 Reason: {result['reason']}")
    
    if result['prediction'] == 'BUY':
        print("🟢 BUY SIGNAL - Consider purchasing!")
    elif result['prediction'] == 'SELL':
        print("🔴 SELL SIGNAL - Consider selling!")
    else:
        print("⚪ No clear signal - Insufficient data")

if __name__ == "__main__":
    main()
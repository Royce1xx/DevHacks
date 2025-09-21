#!/usr/bin/env python3
"""
SentiSwing Flask Backend API
Connects frontend to ML model for stock predictions
"""

from flask import Flask, render_template, request, jsonify
import json
import joblib
import numpy as np
import re
import openai
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)

class SentiSwingPredictor:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.recent_news = []
        self.current_prices = {}
        self.load_model()
        self.load_data()
        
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
                'current_price': 0,
                'avg_sentiment': 0,
                'avg_relevance': 0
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
                'current_price': current_price,
                'avg_sentiment': 0,
                'avg_relevance': 0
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
                'current_price': current_price,
                'avg_sentiment': 0,
                'avg_relevance': 0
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
    
    def get_ai_explanation(self, ticker, prediction_result):
        """Get AI explanation for the stock prediction"""
        try:
            # Set your OpenAI API key here
            openai.api_key = os.getenv('OPENAI_API_KEY')
            
            if not openai.api_key:
                return "AI explanation not available (API key not set)"
            
            prompt = f"""
            Explain why {ticker} is a {prediction_result['prediction']} recommendation based on:
            - {prediction_result['confidence']:.1f}% confidence
            - {prediction_result['news_count']} news items analyzed
            - {prediction_result['avg_sentiment']:.3f} average sentiment score
            - {prediction_result['avg_relevance']:.3f} average relevance score
            - Current price: ${prediction_result['current_price']:.2f}
            
            Keep it concise (2-3 sentences) and professional for a financial platform.
            """
            
            client = openai.OpenAI(api_key=openai.api_key)
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a financial analyst explaining stock recommendations. Be concise and professional."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=150,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"AI explanation unavailable: {str(e)}"
    
    def get_stock_description(self, ticker):
        """Get AI-generated stock description"""
        try:
            # Set your OpenAI API key here
            openai.api_key = os.getenv('OPENAI_API_KEY')
            
            if not openai.api_key:
                return "Stock description not available (API key not set)"
            
            prompt = f"""
            Provide a brief, professional description of {ticker} stock for a financial platform. Include:
            - What the company does (1-2 sentences)
            - Key business focus or industry
            - Notable characteristics or market position
            
            Keep it concise (3-4 sentences) and professional for investors.
            """
            
            client = openai.OpenAI(api_key=openai.api_key)
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a financial analyst providing stock descriptions. Be concise and professional."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=200,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Stock description unavailable: {str(e)}"
    
    def get_projected_return(self, ticker, prediction_result):
        """Get AI-generated projected return for 1 month"""
        try:
            # Set your OpenAI API key here
            openai.api_key = os.getenv('OPENAI_API_KEY')
            
            if not openai.api_key:
                return "Projected return not available (API key not set)"
            
            prompt = f"""
            Based on the following stock analysis for {ticker}, provide a realistic 1-month projected return:
            
            - Prediction: {prediction_result['prediction']}
            - Confidence: {prediction_result['confidence']:.1f}%
            - News sentiment: {prediction_result['avg_sentiment']:.3f}
            - Current price: ${prediction_result['current_price']:.2f}
            - News articles analyzed: {prediction_result['news_count']}
            
            Provide:
            1. Projected return percentage (realistic range)
            2. Brief reasoning based on sentiment and confidence
            3. Risk assessment (Low/Medium/High)
            
            Keep it professional and realistic for investors. Format as: "Projected Return: X% to Y% | Risk: Z | Reasoning: ..."
            """
            
            client = openai.OpenAI(api_key=openai.api_key)
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a financial analyst providing realistic return projections. Be conservative and professional."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=200,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Projected return unavailable: {str(e)}"

# Initialize predictor
predictor = SentiSwingPredictor()

@app.route('/')
def index():
    """Serve the main dashboard"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for stock predictions"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').strip().upper()
        
        if not ticker:
            return jsonify({'error': 'No ticker provided'}), 400
        
        result = predictor.predict(ticker)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/explain', methods=['POST'])
def explain():
    """API endpoint for AI explanations"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').strip().upper()
        
        if not ticker:
            return jsonify({'error': 'No ticker provided'}), 400
        
        # Get prediction first
        prediction_result = predictor.predict(ticker)
        
        # Get AI explanation
        explanation = predictor.get_ai_explanation(ticker, prediction_result)
        
        return jsonify({
            'ticker': ticker,
            'explanation': explanation
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/describe', methods=['POST'])
def describe():
    """API endpoint for stock descriptions"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').strip().upper()
        
        if not ticker:
            return jsonify({'error': 'No ticker provided'}), 400
        
        # Get AI description
        description = predictor.get_stock_description(ticker)
        
        return jsonify({
            'ticker': ticker,
            'description': description
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/project', methods=['POST'])
def project():
    """API endpoint for projected returns"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').strip().upper()
        
        if not ticker:
            return jsonify({'error': 'No ticker provided'}), 400
        
        # Get prediction first
        prediction_result = predictor.predict(ticker)
        
        # Get projected return
        projection = predictor.get_projected_return(ticker, prediction_result)
        
        return jsonify({
            'ticker': ticker,
            'projection': projection
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/watchlist', methods=['GET'])
def get_watchlist():
    """Get current watchlist"""
    try:
        # For now, return empty watchlist - frontend will handle localStorage
        return jsonify({'watchlist': []})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/watchlist/add', methods=['POST'])
def add_to_watchlist():
    """Add stock to watchlist"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').strip().upper()
        
        if not ticker:
            return jsonify({'error': 'No ticker provided'}), 400
        
        # Get prediction for the stock
        prediction_result = predictor.predict(ticker)
        
        return jsonify({
            'ticker': ticker,
            'added': True,
            'prediction': prediction_result
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/watchlist/remove', methods=['POST'])
def remove_from_watchlist():
    """Remove stock from watchlist"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').strip().upper()
        
        if not ticker:
            return jsonify({'error': 'No ticker provided'}), 400
        
        return jsonify({
            'ticker': ticker,
            'removed': True
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stocks')
def get_stocks():
    """Get list of available stocks"""
    try:
        with open('all_stocks.txt', 'r') as f:
            stocks = [line.strip() for line in f if line.strip()]
        return jsonify({'stocks': stocks})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/top-stocks')
def get_top_stocks():
    """Get top 10 BUY recommendations"""
    try:
        # Test with known good stocks first
        test_stocks = ['AAPL', 'TSLA', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'NFLX', 'AMD', 'INTC']
        
        stock_analyses = []
        
        print(f"🔍 Testing with {len(test_stocks)} known stocks...")
        
        for ticker in test_stocks:
            if ticker in predictor.current_prices:
                result = predictor.predict(ticker)
                print(f"🔍 {ticker}: {result['prediction']} - {result['confidence']}% confidence")
                
                # Include all BUY predictions
                if result['prediction'] == 'BUY':
                    stock_analyses.append({
                        'ticker': result['ticker'],
                        'prediction': result['prediction'],
                        'confidence': result['confidence'],
                        'current_price': result['current_price'],
                        'news_count': result['news_count'],
                        'avg_sentiment': result['avg_sentiment'],
                        'avg_relevance': result['avg_relevance']
                    })
                    print(f"✅ Found BUY: {ticker} - {result['confidence']}% confidence")
        
        # Sort by confidence (highest first) and take top 5
        stock_analyses.sort(key=lambda x: x['confidence'], reverse=True)
        top_stocks = stock_analyses[:5]
        
        print(f"📊 Returning {len(top_stocks)} top BUY stocks")
        for i, stock in enumerate(top_stocks):
            print(f"#{i+1}: {stock['ticker']} - {stock['confidence']}% confidence")
        
        return jsonify({'top_stocks': top_stocks})
        
    except Exception as e:
        print(f"❌ Error in get_top_stocks: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

# OpenAI Integration Setup

## How to Add AI Explanations

1. **Get OpenAI API Key:**
   - Go to https://platform.openai.com/api-keys
   - Create a new API key
   - Copy the key

2. **Set Environment Variable:**
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

3. **Or add to your shell profile:**
   ```bash
   echo 'export OPENAI_API_KEY="your-api-key-here"' >> ~/.zshrc
   source ~/.zshrc
   ```

4. **Restart the Flask app:**
   ```bash
   source venv/bin/activate && python app.py
   ```

## How It Works

- **Search for any stock** (e.g., AAPL, TSLA, NFLX)
- **Get ML prediction** with confidence score
- **Click "Get AI Explanation"** button
- **AI analyzes** the recommendation and explains why

## Demo Script for Hackathon

1. **"Let me search NFLX..."**
2. **"Our ML model says BUY with 98.9% confidence"**
3. **"Here's why our AI recommends this..."** (click button)
4. **"The AI explains the reasoning based on sentiment analysis"**

## Features Added

✅ **AI-powered explanations** for all recommendations
✅ **Professional financial language**
✅ **Real-time analysis** using GPT-3.5-turbo
✅ **Seamless integration** with existing ML model
✅ **Clean UI** with loading states

This adds significant technical depth to your hackathon project!

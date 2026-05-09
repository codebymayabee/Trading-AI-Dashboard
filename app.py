import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import plotly.graph_objects as go
from textblob import TextBlob

st.set_page_config(page_title="AI Trading Intelligence", layout="wide")

# --- HEADER ---
st.title("🤖 AI Trading Intelligence System")
st.markdown("---")

# --- INPUTS ---
ticker = st.sidebar.text_input("Stock/Crypto Ticker", "BTC-USD")
window = st.sidebar.slider("Moving Average Window", 5, 50, 20)

# --- DATA ENGINE ---
data = yf.download(ticker, period="1y", interval="1d")

# MAGIC FIX: This flattens the data so it's easy for the AI to read
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data = data.reset_index()

# Feature Engineering: Adding a Moving Average
data['MA'] = data['Close'].rolling(window=window).mean()

# --- ML ENGINE (Prediction) ---
data_clean = data.dropna()
X = np.array(data_clean.index).reshape(-1, 1)
y = data_clean['Close']

model = LinearRegression()
model.fit(X, y)
prediction = model.predict([[len(data) + 1]])

# --- UI LAYOUT ---
col1, col2, col3 = st.columns(3)

# 1. Define the variables with these EXACT names
cur_val = float(data['Close'].iloc[-1])
pred_val = float(prediction[0])
ma_val = float(data['MA'].iloc[-1]) if not pd.isna(data['MA'].iloc[-1]) else 0

# 2. Use those EXACT names inside the metrics
col1.metric("Current Price", f"${cur_val:.2f}")
col2.metric("AI Predicted (Tomorrow)", f"${pred_val:.2f}")
col3.metric("Trend (MA)", f"${ma_val:.2f}")
# --- THE CHART ---
fig = go.Figure()
fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="Market Price", line=dict(color='gold')))
fig.add_trace(go.Scatter(x=data['Date'], y=data['MA'], name=f"{window}-Day MA", line=dict(dash='dot')))
st.plotly_chart(fig, use_container_width=True)

# --- SENTIMENT ANALYSIS ---
st.subheader("📊 Market Sentiment Insight")
# In a real interview, explain you'd use a News API. For this demo:
user_news = st.text_area("Paste a recent news headline to analyze sentiment:", 
                         f"Market analysts expect {ticker} to surge following new institutional adoption.")

if st.button("Analyze News Mood"):
    analysis = TextBlob(user_news)
    sentiment = analysis.sentiment.polarity
    if sentiment > 0:
        st.success(f"Positive Mood ({sentiment:.2f}): The AI thinks the news is bullish!")
    elif sentiment < 0:
        st.error(f"Negative Mood ({sentiment:.2f}): The AI thinks the news is bearish!")
    else:
        st.warning("Neutral Mood: No clear market direction found in text.")